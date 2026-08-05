#!/usr/bin/env python3
"""Evaluate generated molecules from one or more run directories.

    # everything cheap, skip the slow one
    python scripts/evaluate.py outputs/unconditional_* --metrics all,-posebusters

    # just the headline rates
    python scripts/evaluate.py outputs/my_run --metrics basic

    # the full set including PoseBusters
    python scripts/evaluate.py outputs/my_run --metrics all

    # pocket runs: point at the protein to get the protein-ligand checks
    python scripts/evaluate.py outputs/conditional_* --protein data/1h00/pocket.pdb

    # everything up to a cost ceiling, whatever that includes
    python scripts/evaluate.py outputs/my_run --max-cost cheap

Metrics are selected by name or group, with `-name` to subtract. Run
--list-metrics to see what is available and what population each is defined
over.

Results are written to metrics.json inside each run directory and appended to
the run's run.json.
"""

import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'))

import torch
import yaml
from rdkit import Chem, RDLogger

from macroguide.metrics import (
    REGISTRY, Cost, EvalContext, VERSION_NOTE, evaluate, format_report,
)
from macroguide.runs import load_run

RDLogger.DisableLog('rdApp.*')


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('run_dirs', nargs='*', help='run directories (globs allowed)')
    p.add_argument('--metrics', type=str, default='all,-posebusters',
                   help="selection, e.g. 'all', 'basic,chem', 'all,-posebusters'")
    p.add_argument('--max-cost', choices=['instant', 'cheap', 'moderate', 'expensive'],
                   default=None, help='skip anything more expensive than this')
    p.add_argument('--size-threshold', type=int, default=12,
                   help='minimum ring size counted as a macrocycle')
    p.add_argument('--min-shared-atoms', type=int, default=0,
                   help='atoms two large rings must share to count as bicyclic '
                        '(0 = any two large rings, 1 = spiro/fused, 2 = shares an edge)')
    p.add_argument('--protein', type=str, default=None,
                   help='protein PDB for pocket runs; enables protein-ligand checks')
    p.add_argument('--reference-root', type=str, default=None,
                   help='override the GEOM-drug root used for novelty/diversity')
    p.add_argument('--per-pocket', action='store_true',
                   help='conditional runs: report each pocket separately and a pooled '
                        'total, reading the per-pocket samples_<uuid>.pt (with their '
                        'persisted reference points / protein for pocket-aware metrics)')
    p.add_argument('--list-metrics', action='store_true')
    p.add_argument('--quiet', action='store_true', help='write files, print nothing')
    return p.parse_args()


def list_metrics():
    print(f"{'metric':30s} {'group':13s} {'population':13s} {'cost':10s} description")
    print('-' * 108)
    for spec in sorted(REGISTRY.values(), key=lambda s: (s.cost, s.group, s.name)):
        marker = ' [pocket]' if spec.requires_pocket else ''
        print(f'{spec.name:30s} {spec.group:13s} {spec.population.value:13s} '
              f'{spec.cost.name.lower():10s} {spec.description}{marker}')
    groups = sorted({s.group for s in REGISTRY.values()})
    print(f"\ngroups: {', '.join(groups)}")
    print("select with --metrics, e.g. 'all,-posebusters' or 'basic,rings'")
    print(f"\nNOTE: {VERSION_NOTE}")


def load_failures(run_dir):
    """Molecules the sampler could not turn into a usable structure.

    Only successes are written as SDFs, so reading ``sdf/`` alone reports
    validity, connectivity and successfulness as a flat 1.000. The failures are
    in the sampler's ``samples_*.pt`` pool.

    A failure with a ``smiles`` key parsed but came out in pieces, and is
    returned as its rdmol; one without never parsed, and comes back ``None``.
    """
    failures = []
    for pt in sorted(glob.glob(os.path.join(run_dir, 'samples_*.pt'))):
        try:
            pool = torch.load(pt, weights_only=False)
        except Exception:
            continue
        for info in pool.get('failed', []):
            mol = info.get('rdmol') if hasattr(info, 'get') else None
            if mol is None and hasattr(info, 'get') and info.get('smiles'):
                mol = Chem.MolFromSmiles(info['smiles'], sanitize=False)
            failures.append(mol)
    return failures


def load_molecules(run_dir):
    """Load generated molecules from a run directory.

    The SDFs are the successes; ``load_failures`` recovers the rest, so the
    headline rates get the right denominator.
    """
    sdf_root = os.path.join(run_dir, 'sdf')
    if not os.path.isdir(sdf_root):
        return [], []

    mols, sources = [], []
    # Unconditional runs put SDFs directly in sdf/; conditional runs nest them
    # one level deeper, per pocket.
    paths = sorted(glob.glob(os.path.join(sdf_root, '*.sdf')))
    nested = sorted(glob.glob(os.path.join(sdf_root, '*', '*.sdf')))
    for path in paths + nested:
        source = os.path.basename(os.path.dirname(path))
        mols.append(Chem.MolFromMolFile(path, sanitize=False))
        sources.append(source if source != 'sdf' else None)

    failures = load_failures(run_dir)
    mols.extend(failures)
    sources.extend([None] * len(failures))
    return mols, sources


def load_pockets(run_dir):
    """Return ``{uuid: (mols_incl_failures, reference_or_None)}`` for a conditional run.

    Reads the per-pocket ``samples_<uuid>.pt``, which hold the generated rdmols,
    the failed count and the persisted reference bundle. If those files are
    missing, groups the SDFs by pocket subdir instead, which gives no reference
    points.
    """
    pockets = {}
    for pt in sorted(glob.glob(os.path.join(run_dir, 'samples_*.pt'))):
        try:
            pool = torch.load(pt, weights_only=False)
        except Exception:
            continue
        reference = pool.get('reference') if hasattr(pool, 'get') else None
        if reference is None:
            continue  # e.g. an unconditional samples_all.pt, not per-pocket
        uuid = str(reference.get('uuid') or os.path.basename(pt)[len('samples_'):-len('.pt')])
        mols = [m.get('rdmol') for m in pool['finished']] + [None] * len(pool['failed'])
        pockets[uuid] = (mols, reference)
    if pockets:
        return pockets

    # No .pt files: group the written SDFs by their pocket subdir
    mols, sources = load_molecules(run_dir)
    grouped = {}
    for mol, source in zip(mols, sources):
        grouped.setdefault(source or '_pooled', []).append(mol)
    return {uuid: (ms, None) for uuid, ms in grouped.items()}


def reference_elements(reference, run_dir):
    """Atomic numbers of the reference points.

    Older runs carry only node-type labels; for those, re-read the reference SDF
    named in the run's config.yml. Returns None when neither is available, and
    the metric then skips. Directory-flow runs carry Donor/Acceptor families
    and have no elements at all.
    """
    elements = reference.get('atomic_nums')
    if elements is not None:
        return elements
    if reference.get('label_space') == 'family':
        return None

    try:
        with open(os.path.join(run_dir, 'config.yml')) as fh:
            config = yaml.safe_load(fh)
        ref_path = config['sample']['pocket']['ref_path']
        if not os.path.isabs(ref_path):
            ref_path = os.path.join(os.path.dirname(os.path.dirname(
                os.path.abspath(__file__))), ref_path)
        mol = Chem.SDMolSupplier(ref_path)[0]
        return [a.GetAtomicNum() for a in mol.GetAtoms()]
    except Exception:
        return None


def pocket_context(base_kwargs, reference, run_dir=None):
    """An EvalContext for one pocket, wiring in its persisted reference points/protein."""
    ctx = EvalContext(**base_kwargs)
    if reference is not None:
        coords, labels = reference.get('pharma_coords'), reference.get('family_labels')
        if coords is not None and labels is not None:
            ctx.pharmacophore_reference = {
                'coords': torch.as_tensor(coords, dtype=torch.float32),
                'labels': torch.as_tensor(labels),
                'label_space': reference.get('label_space'),
                'atomic_nums': reference_elements(reference, run_dir),
            }
        # A per-pocket protein takes precedence over a global --protein
        ctx.protein_path = reference.get('protein_path') or base_kwargs.get('protein_path')
    return ctx


# Computed per pocket, then averaged for the total
_POCKET_METRIC_KEYS = ('pharmacophore_satisfied', 'pharmacophore_mean_matched')


def aggregate_pocket_metrics(total, per_pocket):
    """Fold pocket-dependent metrics into the total as a pocket-weighted mean.

    Pharmacophore satisfaction has no meaning over mixed references, so the
    per-pocket values are averaged, weighted by evaluated population size.
    """
    for key in _POCKET_METRIC_KEYS:
        num = den = 0.0
        for rep in per_pocket.values():
            if key not in rep.get('metrics', {}):
                continue
            used = rep.get('populations_used', {}).get('pharmacophore_satisfaction', {})
            n = used.get('n', 1)
            num += rep['metrics'][key] * n
            den += n
        if den:
            total.setdefault('metrics', {})[key] = num / den
            total.setdefault('populations_used', {})['pharmacophore_satisfaction'] = {
                'population': 'macrocyclic', 'n': int(den), 'note': 'mean over pockets'}


def format_pocket_table(per_pocket):
    """A compact per-pocket table: counts, macrocycle rate, pharmacophore satisfaction."""
    lines = ['Per pocket', '----------',
             f"  {'pocket':22s} {'gen':>5} {'valid':>6} {'succ':>6} "
             f"{'macro':>6} {'macro%':>7} {'pharma%':>8}"]
    for uuid in sorted(per_pocket):
        rep = per_pocket[uuid]
        c, h, m = rep['populations'], rep['headline'], rep.get('metrics', {})
        pharma = m.get('pharmacophore_satisfied')
        pharma_s = f"{pharma:.3f}" if isinstance(pharma, (int, float)) else '-'
        lines.append(f"  {uuid:22s} {c['n_generated']:5d} {c['n_valid']:6d} "
                     f"{c['n_successful']:6d} {c['n_macrocyclic']:6d} "
                     f"{h['macrocycle_rate']:7.3f} {pharma_s:>8}")
    return '\n'.join(lines)


def _fold_into_run_json(run_dir, report):
    """Mirror the headline numbers into run.json so list_runs etc. see them."""
    meta = load_run(run_dir)
    if meta is not None:
        meta.pop('path', None)
        meta['evaluation'] = {**report['populations'], **report['headline']}
        with open(os.path.join(run_dir, 'run.json'), 'w') as fh:
            json.dump(meta, fh, indent=2)


def evaluate_pooled(run_dir, base_kwargs, args, max_cost):
    """Default path: one report over all molecules (pockets pooled if conditional)."""
    mols, sources = load_molecules(run_dir)
    if not mols:
        print(f'skipping {run_dir}: no molecules found under sdf/', file=sys.stderr)
        return 1

    context = EvalContext(**base_kwargs)
    report = evaluate(mols, selection=args.metrics, context=context,
                      sources=sources, max_cost=max_cost)
    report['run_dir'] = run_dir
    report['selection'] = args.metrics

    with open(os.path.join(run_dir, 'metrics.json'), 'w') as fh:
        json.dump(report, fh, indent=2)
    _fold_into_run_json(run_dir, report)
    if context.posebusters_frame is not None:
        context.posebusters_frame.to_csv(os.path.join(run_dir, 'posebusters_results.csv'))
    if not args.quiet:
        print(format_report(report, title=os.path.basename(run_dir)))
        print()
    # A metric that crashed is a failed run, not a quiet omission
    return 1 if report.get('failed') else 0


def evaluate_per_pocket(run_dir, base_kwargs, args, max_cost):
    """Report each pocket separately (pocket-aware context) plus a pooled total."""
    pockets = load_pockets(run_dir)
    if not pockets:
        print(f'skipping {run_dir}: no per-pocket samples/SDFs found', file=sys.stderr)
        return 1

    per_pocket, all_mols = {}, []
    for uuid, (mols, reference) in pockets.items():
        ctx = pocket_context(base_kwargs, reference, run_dir)
        per_pocket[uuid] = evaluate(mols, selection=args.metrics, context=ctx,
                                    max_cost=max_cost)
        all_mols.extend(mols)

    # Pocket-independent metrics recomputed over everything
    total_ctx = EvalContext(**base_kwargs)
    total = evaluate(all_mols, selection=args.metrics, context=total_ctx, max_cost=max_cost)
    aggregate_pocket_metrics(total, per_pocket)
    total['run_dir'] = run_dir
    total['selection'] = args.metrics

    with open(os.path.join(run_dir, 'metrics_per_pocket.json'), 'w') as fh:
        json.dump({'run_dir': run_dir, 'selection': args.metrics,
                   'n_pockets': len(pockets), 'per_pocket': per_pocket,
                   'total': total}, fh, indent=2)
    with open(os.path.join(run_dir, 'metrics.json'), 'w') as fh:
        json.dump(total, fh, indent=2)
    _fold_into_run_json(run_dir, total)
    if total_ctx.posebusters_frame is not None:
        total_ctx.posebusters_frame.to_csv(os.path.join(run_dir, 'posebusters_results.csv'))

    if not args.quiet:
        print(format_pocket_table(per_pocket))
        print()
        print(format_report(
            total, title=f'{os.path.basename(run_dir)} - TOTAL ({len(pockets)} pockets)'))
        print()
    return 1 if total.get('failed') else 0


def main():
    args = parse_args()

    if args.list_metrics:
        list_metrics()
        return 0
    if not args.run_dirs:
        print('error: no run directories given (or use --list-metrics)', file=sys.stderr)
        return 2

    run_dirs = []
    for pattern in args.run_dirs:
        run_dirs.extend(sorted(glob.glob(pattern)) or [pattern])

    max_cost = Cost[args.max_cost.upper()] if args.max_cost else None
    base_kwargs = dict(
        size_threshold=args.size_threshold,
        min_shared_atoms=args.min_shared_atoms,
        reference_root=args.reference_root,
        protein_path=args.protein,
    )
    failures = 0

    for run_dir in run_dirs:
        if not os.path.isdir(run_dir):
            print(f'skipping {run_dir}: not a directory', file=sys.stderr)
            failures += 1
            continue
        handler = evaluate_per_pocket if args.per_pocket else evaluate_pooled
        failures += handler(run_dir, base_kwargs, args, max_cost)

    return 1 if failures else 0


if __name__ == '__main__':
    sys.exit(main())
