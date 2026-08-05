#!/usr/bin/env python3
"""Sample molecules from the unconditional MolDiff base model, with MacroGuide.

    python scripts/sample_moldiff.py --config configs/sample/moldiff_macroguide.yml

The guidance is set entirely in the config; the CLI carries only what varies
run to run (seed, device, count). Use --set to sweep a single key without
writing a new config:

    --set guidance.n_large_rings=2 guidance.h1_death.d_max=5.5
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'))

import numpy as np
import torch
from easydict import EasyDict
from rdkit import Chem

from macroguide import GuidanceConfig, MacroGuide, load_run_config
from macroguide.cli import (apply_overrides, is_macrocycle, parse_trajectory_quota,
                            require_checkpoint, resolve_seed)
from macroguide.metrics import Cost, EvalContext, evaluate, format_report
from macroguide.runs import RunDir

from MolDiff.models.model import MolDiff
from MolDiff.utils.misc import get_logger, seed_all
from MolDiff.utils.reconstruct import MolReconsError, reconstruct_from_generated_with_edges
from MolDiff.utils.sample import seperate_outputs
from MolDiff.utils.transforms import FeaturizeMol, make_data_placeholder


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--config', type=str, required=True)
    p.add_argument('--outdir', type=str, default=None,
                   help='output root (default: <repo>/outputs, shared with MolSnapper)')
    p.add_argument('--tag', type=str, default='',
                   help='extra suffix on the run directory name, for sweeps')
    p.add_argument('--device', type=str, default='cuda:0')
    p.add_argument('--seed', type=int, default=None,
                   help='random seed; omit for a fresh (stochastic) run each time. '
                        'The resolved seed is recorded in run.json to reproduce it.')
    p.add_argument('--num_mols', type=int, default=None,
                   help='override sample.num_mols')
    p.add_argument('--batch_size', type=int, default=None,
                   help='override sample.batch_size')
    p.add_argument('--n_atoms', type=int, default=None,
                   help='override guidance.size.n_atoms')
    p.add_argument('--set', nargs='*', default=[], metavar='KEY=VALUE',
                   help='override any dotted config key')
    p.add_argument('--save_macrocycles_only', action='store_true',
                   help='keep only macrocycles: discard non-macrocycles and keep '
                        'generating until num_mols macrocycles are found (a post-hoc '
                        'filter, not guidance)')
    p.add_argument('--save_trajectory', type=str, default='none', metavar='none|all|N',
                   help="how many denoising trajectories to save as .pt under "
                        "trajectories/: 'none' (default), 'all', or an integer count")
    p.add_argument('--save_trajectory_macrocycles_only', action='store_true',
                   help='only save trajectories for macrocycles (off by default)')
    return p.parse_args()


def main():
    args = parse_args()

    config = load_run_config(args.config)
    config = apply_overrides(config, args.set)
    if args.num_mols is not None:
        config.sample.num_mols = args.num_mols
    if args.batch_size is not None:
        config.sample.batch_size = args.batch_size
    if args.n_atoms is not None:
        config.setdefault('guidance', EasyDict()).setdefault('size', EasyDict())
        config.guidance.size.n_atoms = args.n_atoms

    guidance_config = GuidanceConfig.from_dict(config.get('guidance'))
    guide = MacroGuide(guidance_config) if guidance_config.is_active else None

    # Resolve before RunDir.create so the concrete seed lands in run.json's cli
    args.seed = resolve_seed(args.seed)
    seed_all(args.seed)

    # --- run directory ---
    config_name = os.path.splitext(os.path.basename(args.config))[0]
    run = RunDir.create('unconditional', config_name,
                        root=args.outdir, tag=args.tag, config=config,
                        guidance=guidance_config, cli_args=vars(args),
                        overrides=args.set)
    log_dir = run.path
    logger = get_logger('sample', log_dir)
    logger.info('run %s', run.metadata['run_id'])
    logger.info('seed %d', args.seed)
    logger.info(guidance_config.describe())

    # --- model ---
    ckpt = torch.load(require_checkpoint(config.model.checkpoint),
                      map_location=args.device, weights_only=False)
    train_config = ckpt['config']
    featurizer = FeaturizeMol(
        train_config.chem.atomic_numbers, train_config.chem.mol_bond_types,
        use_mask_node=train_config.transform.use_mask_node,
        use_mask_edge=train_config.transform.use_mask_edge)

    model = MolDiff(config=train_config.model,
                    num_node_types=featurizer.num_node_types,
                    num_edge_types=featurizer.num_edge_types).to(args.device)
    model.load_state_dict(ckpt['model'])
    model.eval()

    # --- sampling ---
    size_cfg = guidance_config.size
    add_edge = config.sample.get('add_edge', None)

    traj_quota = parse_trajectory_quota(args.save_trajectory)
    traj_dir = run.subdir('trajectories') if traj_quota else None
    n_traj_saved = 0

    pool = EasyDict({'finished': [], 'failed': [], 'discarded': []})
    macrocycle_flags = []
    sdf_dir = run.subdir('sdf')
    no_mol = -1

    # `num_mols` counts attempts, not successes, matching upstream
    # (`len(finished) + len(failed)`). Under `--save_macrocycles_only` it counts
    # successes instead.
    def produced():
        return (len(pool.finished) if args.save_macrocycles_only
                else len(pool.finished) + len(pool.failed))

    while produced() < config.sample.num_mols:
        n_graphs = config.sample.batch_size
        batch = make_data_placeholder(n_graphs=n_graphs, device=args.device,
                                      n_atoms=size_cfg.n_atoms)
        outputs = model.sample(
            n_graphs=n_graphs,
            batch_node=batch['batch_node'],
            halfedge_index=batch['halfedge_index'],
            batch_halfedge=batch['batch_halfedge'],
            guidance=guide,
        )
        outputs = {k: [v.cpu().numpy() for v in vs] for k, vs in outputs.items()}

        batch_node = batch['batch_node'].cpu().numpy()
        halfedge_index = batch['halfedge_index'].cpu().numpy()
        batch_halfedge = batch['batch_halfedge'].cpu().numpy()
        try:
            output_list = seperate_outputs(outputs, n_graphs, batch_node,
                                           halfedge_index, batch_halfedge)
        except Exception:
            logger.warning('Could not separate batch outputs; skipping batch.')
            continue

        for output_mol in output_list:
            no_mol += 1
            mol_info = featurizer.decode_output(
                pred_node=output_mol['pred'][0],
                pred_pos=output_mol['pred'][1],
                pred_halfedge=output_mol['pred'][2],
                halfedge_index=output_mol['halfedge_index'],
            )
            mol_info['no_mol'] = no_mol
            try:
                rdmol = reconstruct_from_generated_with_edges(mol_info, add_edge=add_edge)
            except MolReconsError:
                pool.failed.append(mol_info)
                continue

            smiles = Chem.MolToSmiles(rdmol)
            if '.' in smiles:          # disconnected fragments
                # MolDiff's calculate_validity tells "disconnected" from "did
                # not reconstruct" by whether this key is present. Without it
                # the two collapse and connectivity cannot be recovered.
                mol_info['smiles'] = smiles
                pool.failed.append(mol_info)
                continue

            is_macro = is_macrocycle(rdmol)
            if args.save_macrocycles_only and not is_macro:
                # Recorded, not dropped: these are valid connected molecules
                # that are not macrocycles, and discarding them silently would
                # make the run report ~100% valid
                mol_info['rdmol'] = rdmol
                mol_info['smiles'] = smiles
                pool.discarded.append(mol_info)
                continue

            mol_info['rdmol'] = rdmol
            mol_info['smiles'] = smiles
            pool.finished.append(mol_info)
            macrocycle_flags.append(is_macro)

            Chem.MolToMolFile(rdmol, os.path.join(sdf_dir, '%d.sdf' % no_mol))
            with open(run.file('SMILES.txt'), 'a') as fh:
                fh.write(smiles + '\n')
            with open(run.file('macrocycle_flags.txt'), 'a') as fh:
                fh.write(f'{no_mol}\t{is_macro}\n')

            if (n_traj_saved < traj_quota
                    and (is_macro or not args.save_trajectory_macrocycles_only)):
                traj = output_mol['traj']  # [node, pos, halfedge], time on axis 0
                torch.save({
                    'node_traj': traj[0],
                    'pos_traj': traj[1],
                    'halfedge_traj': traj[2],
                    'halfedge_index': output_mol['halfedge_index'],
                    'smiles': smiles,
                    'no_mol': no_mol,
                    'is_macrocycle': is_macro,
                }, os.path.join(traj_dir, '%d_traj.pt' % no_mol))
                n_traj_saved += 1

        traj_note = f' | traj {n_traj_saved}' if traj_quota else ''
        logger.info('finished %d | failed %d | macrocycles %d/%d%s (n_atoms=%s)',
                    len(pool.finished), len(pool.failed),
                    sum(macrocycle_flags), len(macrocycle_flags),
                    traj_note, size_cfg.n_atoms)
        # Refresh every batch so a dying run still reports what it managed
        run.record_results(n_molecules=len(pool.finished),
                           n_failed=len(pool.failed),
                           n_macrocycles=int(sum(macrocycle_flags)))

    torch.save(pool, run.file('samples_all.pt'))

    # Instant tier only, so this adds nothing to sampling time. Full metrics
    # come from scripts/evaluate.py. `discarded` (valid non-macrocycles dropped
    # by --save_macrocycles_only) is included, or the rates would describe only
    # the kept subset and report ~100% macrocycles.
    report = evaluate([m.get('rdmol') for m in pool.finished] +
                      [m.get('rdmol') for m in pool.discarded] +
                      [None] * len(pool.failed),
                      selection='basic', max_cost=Cost.INSTANT,
                      context=EvalContext(logger=logger))
    run.finalise(**report['populations'], **report['headline'])
    logger.info('\n%s', format_report(report, title=run.metadata['run_id']))
    logger.info('wrote %s', run.path)


if __name__ == '__main__':
    main()
