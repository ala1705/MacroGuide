#!/usr/bin/env python3
"""Sample pocket-conditioned molecules from MolSnapper, with MacroGuide.

By default this generates in a single pocket, conditioned on a set of
reference points read from a file (the 1h00 example in data/):

    python scripts/sample_molsnapper.py --config configs/sample/molsnapper_macroguide.yml

Set ``sample.pocket.mode: directory`` (e.g. via a crossdocked run config) to sweep
a directory of pockets instead, computing pharmacophores per reference ligand:

    python scripts/sample_molsnapper.py --config configs/sample/molsnapper_crossdocked_macroguide.yml

Guidance is identical to the unconditional case: the same MacroGuide object
serves both base models. Only the denoiser and the pocket conditioning differ.
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'))

import torch
from easydict import EasyDict
from rdkit import Chem, RDLogger

from macroguide import GuidanceConfig, MacroGuide, load_run_config
from macroguide.cli import (apply_overrides, is_macrocycle, parse_trajectory_quota,
                            require_checkpoint, resolve_seed)
from macroguide.pockets import (
    load_single_pocket, pocket_from_loader_item, prepare_pharma_batch,
)
from macroguide.runs import RunDir

from MolSnapper.models.model import MolDiff
from MolSnapper.utils.dataset_pharama import get_test_dataloader
from MolSnapper.utils.misc import get_logger, seed_all
from MolSnapper.utils.reconstruct import MolReconsError, reconstruct_from_generated_with_edges
from MolSnapper.utils.sample import seperate_outputs
from MolSnapper.utils.transforms import FeaturizeMol, make_data_placeholder

RDLogger.DisableLog('rdApp.*')


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--config', type=str, required=True)
    p.add_argument('--outdir', type=str, default=None,
                   help='output root (default: <repo>/outputs, shared with MolDiff)')
    p.add_argument('--tag', type=str, default='',
                   help='extra suffix on the run directory name, for sweeps')
    p.add_argument('--device', type=str, default='cuda:0')
    p.add_argument('--seed', type=int, default=None,
                   help='random seed; omit for a fresh (stochastic) run each time. '
                        'The resolved seed is recorded in run.json to reproduce it.')
    p.add_argument('--num_mols', type=int, default=None)
    p.add_argument('--batch_size', type=int, default=None)
    p.add_argument('--n_atoms', type=int, default=None,
                   help='override guidance.size.n_atoms; omit to use each pocket''s ligand size')
    # Pocket-source overrides (otherwise taken from config.sample.pocket)
    p.add_argument('--pocket_dir', type=str, default=None,
                   help='directory of pockets (directory mode); overrides config')
    p.add_argument('--pocket_path', type=str, default=None,
                   help='processed-pocket .pkl (single mode); overrides config')
    p.add_argument('--ref_path', type=str, default=None,
                   help='reference-points .sdf (single mode); overrides config')
    p.add_argument('--set', nargs='*', default=[], metavar='KEY=VALUE')
    p.add_argument('--save_macrocycles_only', action='store_true',
                   help='keep only macrocycles: discard non-macrocycles and keep '
                        'generating until num_mols macrocycles are found per pocket '
                        '(a post-hoc filter, not guidance)')
    p.add_argument('--save_trajectory', type=str, default='none', metavar='none|all|N',
                   help="how many denoising trajectories to save per pocket as .pt "
                        "under trajectories/<uuid>/: 'none' (default), 'all', or an int")
    p.add_argument('--save_trajectory_macrocycles_only', action='store_true',
                   help='only save trajectories for macrocycles (off by default)')
    return p.parse_args()


def _clean_uuid(pocket_path):
    """A tidy pocket id from a processed-pocket filename, e.g. '1h00'."""
    stem = os.path.splitext(os.path.basename(pocket_path))[0]
    return stem[len('processed_pocket_'):] if stem.startswith('processed_pocket_') else stem


def iter_pocket_references(config, args, atomic_numbers, size_cfg, logger):
    """Yield one PocketReference per pocket, for either conditioning mode.

    ``single`` (default): one pocket from a pkl + reference SDF.
    ``directory``: sweep a pocket directory via get_test_dataloader.
    """
    pocket_cfg = config.sample.get('pocket', EasyDict())
    mode = pocket_cfg.get('mode', 'single')

    if mode == 'single':
        pocket_path = args.pocket_path or pocket_cfg.get('pocket_path')
        ref_path = args.ref_path or pocket_cfg.get('ref_path')
        if not pocket_path or not ref_path:
            raise SystemExit('single-pocket mode needs sample.pocket.pocket_path and '
                             'sample.pocket.ref_path (or --pocket_path/--ref_path)')
        logger.info('pocket source: single (%s + %s)', pocket_path, ref_path)
        yield load_single_pocket(
            pocket_path, ref_path, atomic_numbers,
            use_pharma=pocket_cfg.get('use_pharma', False),
            uuid=pocket_cfg.get('uuid') or _clean_uuid(pocket_path),
            protein_path=pocket_cfg.get('protein_path'),
            n_atoms=size_cfg.n_atoms)
        return

    if mode == 'directory':
        pocket_dir = args.pocket_dir or pocket_cfg.get('pocket_dir')
        if not pocket_dir:
            raise SystemExit('directory mode needs sample.pocket.pocket_dir (or --pocket_dir)')
        num_pharma_atoms = pocket_cfg.get('num_pharma_atoms', 12)
        logger.info('pocket source: directory (%s, num_pharma_atoms=%d)',
                    pocket_dir, num_pharma_atoms)
        loader = get_test_dataloader(pocket_dir, num_pharma_atoms, torch.device('cpu'))
        uuid_filter = None
        filt = os.path.join(pocket_dir, 'filetered_uuid.json')
        if os.path.exists(filt):
            with open(filt) as fh:
                # Normalise to str on both sides: comparing str uuids against
                # a set of ints matches nothing, and skips every pocket.
                uuid_filter = {str(u) for u in json.load(fh)}
        for data in loader:
            if uuid_filter is not None and str(data['uuid'][0]) not in uuid_filter:
                continue
            yield pocket_from_loader_item(data)
        return

    raise SystemExit(f"unknown sample.pocket.mode {mode!r} (expected 'single' or 'directory')")


def main():
    args = parse_args()

    config = load_run_config(args.config)
    config = apply_overrides(config, args.set)
    if args.num_mols is not None:
        config.sample.num_mols = args.num_mols
    if args.batch_size is not None:
        config.sample.batch_size = args.batch_size
    if args.n_atoms is not None:
        config.guidance.size.n_atoms = args.n_atoms

    guidance_config = GuidanceConfig.from_dict(config.get('guidance'))
    guide = MacroGuide(guidance_config) if guidance_config.is_active else None
    size_cfg = guidance_config.size
    clash_rate = config.sample.get('clash_rate', 0.1)
    add_edge = config.sample.get('add_edge', None)
    traj_quota = parse_trajectory_quota(args.save_trajectory)  # per pocket

    # Resolve before RunDir.create so the concrete seed lands in run.json's cli
    args.seed = resolve_seed(args.seed)
    seed_all(args.seed)

    config_name = os.path.splitext(os.path.basename(args.config))[0]
    run = RunDir.create('conditional', config_name,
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

    # --- pockets ---
    totals = {'pockets': 0, 'molecules': 0, 'discarded': 0, 'failed': 0, 'macrocycles': 0}
    for ref in iter_pocket_references(config, args, train_config.chem.atomic_numbers,
                                      size_cfg, logger):
        uuid = ref.uuid

        centre = ref.pharma_coords.mean(0)
        if ref.pharma_coords.shape[0] == 1:            # jitter a single point
            centre = centre + torch.randn_like(centre)
        pharma_c = ref.pharma_coords - centre          # CPU, recentred (fed to prepare_pharma_batch)
        pocket_x = (ref.pocket_x - centre).to(args.device)

        n_atoms = size_cfg.n_atoms if size_cfg.n_atoms is not None else ref.n_atoms
        if n_atoms is None:
            raise SystemExit('n_atoms unresolved: set guidance.size.n_atoms or use a '
                             'pocket source that carries a reference ligand size')
        if n_atoms < ref.pharma_coords.shape[0]:
            raise SystemExit(f'n_atoms ({n_atoms}) < number of reference points '
                             f'({ref.pharma_coords.shape[0]}) for pocket {uuid}')

        sdf_dir = run.subdir('sdf', str(uuid))
        traj_dir = run.subdir('trajectories', str(uuid)) if traj_quota else None
        n_traj_saved = 0

        pool = EasyDict({'finished': [], 'failed': [], 'discarded': []})
        macrocycle_flags = []
        no_mol = -1

        # `num_mols` counts attempts, not successes, matching upstream
        # (`len(finished) + len(failed)`). Under `--save_macrocycles_only` it
        # counts successes instead.
        def produced():
            return (len(pool.finished) if args.save_macrocycles_only
                    else len(pool.finished) + len(pool.failed))

        while produced() < config.sample.num_mols:
            n_graphs = config.sample.batch_size
            batch = make_data_placeholder(n_graphs=n_graphs, device=args.device,
                                          n_atoms=n_atoms)
            batch_node = batch['batch_node']
            ref_coords, ref_type_one_hot = prepare_pharma_batch(
                pharma_c, ref.family_labels, batch_node, args.device)
            ref_mask = (ref_coords.sum(dim=-1) != 0).to(args.device)

            outputs = model.sample_in_pocket(
                n_graphs=n_graphs,
                batch_node=batch_node,
                halfedge_index=batch['halfedge_index'],
                batch_halfedge=batch['batch_halfedge'],
                guidance=guide,
                ref_coords=ref_coords,
                ref_mask=ref_mask,
                ref_type=ref_type_one_hot,
                log_dir=log_dir,
                condition_clash=True,
                pocket_x=pocket_x,
                clash_rate=clash_rate,
            )
            outputs = {k: [v.cpu().numpy() for v in vs] for k, vs in outputs.items()}

            try:
                output_list = seperate_outputs(
                    outputs, n_graphs,
                    batch_node.cpu().numpy(),
                    batch['halfedge_index'].cpu().numpy(),
                    batch['batch_halfedge'].cpu().numpy())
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
                if '.' in smiles:
                    # Keep the SMILES on the failure: it is what distinguishes
                    # "disconnected" from "did not reconstruct" downstream.
                    mol_info['smiles'] = smiles
                    pool.failed.append(mol_info)
                    continue

                is_macro = is_macrocycle(rdmol)
                if args.save_macrocycles_only and not is_macro:
                    # Recorded, not dropped: valid connected molecules that
                    # are not macrocycles. See sample_moldiff.py.
                    mol_info['rdmol'] = rdmol
                    mol_info['smiles'] = smiles
                    pool.discarded.append(mol_info)
                    continue

                # Positions are generated in the recentred frame; shift back so
                # the ligand is in the original pocket coordinates.
                conf = rdmol.GetConformer()
                for idx in range(rdmol.GetNumAtoms()):
                    pos = conf.GetAtomPosition(idx)
                    conf.SetAtomPosition(
                        idx, (pos.x + float(centre[0]),
                              pos.y + float(centre[1]),
                              pos.z + float(centre[2])))

                mol_info['rdmol'] = rdmol
                mol_info['smiles'] = smiles
                pool.finished.append(mol_info)
                macrocycle_flags.append(is_macro)

                Chem.MolToMolFile(rdmol, os.path.join(sdf_dir, '%d.sdf' % no_mol))
                with open(run.file('SMILES.txt'), 'a') as fh:
                    fh.write(f'{uuid}\t{smiles}\n')
                with open(run.file('macrocycle_flags.txt'), 'a') as fh:
                    fh.write(f'{uuid}\t{no_mol}\t{is_macro}\n')

                if (n_traj_saved < traj_quota
                        and (is_macro or not args.save_trajectory_macrocycles_only)):
                    traj = output_mol['traj']  # [node, pos, halfedge], time on axis 0
                    # Trajectory positions stay in the pharmacophore-recentred
                    # frame; 'centre' shifts them back to pocket coords when read.
                    torch.save({
                        'node_traj': traj[0],
                        'pos_traj': traj[1],
                        'halfedge_traj': traj[2],
                        'halfedge_index': output_mol['halfedge_index'],
                        'centre': centre.cpu().numpy(),
                        'uuid': uuid,
                        'smiles': smiles,
                        'no_mol': no_mol,
                        'is_macrocycle': is_macro,
                    }, os.path.join(traj_dir, '%d_traj.pt' % no_mol))
                    n_traj_saved += 1

            traj_note = f' | traj {n_traj_saved}' if traj_quota else ''
            # `discarded` counts valid non-macrocycles dropped by
            # --save_macrocycles_only, and is 0 in the default mode
            disc_note = f' | discarded {len(pool.discarded)}' if pool.discarded else ''
            logger.info('[%s] finished %d | failed %d%s | macrocycles %d/%d%s (n_atoms=%d)',
                        uuid, len(pool.finished), len(pool.failed), disc_note,
                        sum(macrocycle_flags), len(macrocycle_flags),
                        traj_note, n_atoms)

        # The reference bundle is saved with the molecules so
        # `evaluate.py --per-pocket` can rebuild a pocket-specific EvalContext
        pool['reference'] = {
            'uuid': uuid,
            'pharma_coords': ref.pharma_coords.cpu().numpy(),   # original pocket frame
            'family_labels': ref.family_labels.cpu().numpy(),
            # Pharmacophore satisfaction is defined on elements, so the
            # elements travel with the run
            'label_space': ref.label_space,
            'atomic_nums': (None if ref.atomic_nums is None
                            else ref.atomic_nums.cpu().numpy()),
            'centre': centre.cpu().numpy(),
            'protein_path': ref.protein_path,
            'n_atoms': int(n_atoms),
        }
        torch.save(pool, run.file(f'samples_{uuid}.pt'))
        totals['pockets'] += 1
        totals['molecules'] += len(pool.finished)
        totals['discarded'] += len(pool.discarded)
        totals['failed'] += len(pool.failed)
        totals['macrocycles'] += int(sum(macrocycle_flags))
        run.record_results(n_pockets=totals['pockets'],
                           n_molecules=totals['molecules'],
                           n_failed=totals['failed'],
                           n_macrocycles=totals['macrocycles'])

    run.finalise(n_pockets=totals['pockets'],
                 n_molecules=totals['molecules'],
                 n_failed=totals['failed'],
                 n_macrocycles=totals['macrocycles'])
    logger.info('Done. %d pockets, %d molecules, %d macrocycles. Wrote %s',
                totals['pockets'], totals['molecules'], totals['macrocycles'], run.path)


if __name__ == '__main__':
    main()
