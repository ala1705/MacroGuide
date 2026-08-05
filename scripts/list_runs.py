#!/usr/bin/env python3
"""List sampling runs in the shared outputs directory.

    python scripts/list_runs.py                       # everything, newest first
    python scripts/list_runs.py --mode conditional    # pocket-conditioned only
    python scripts/list_runs.py --status running      # find crashed/live jobs
    python scripts/list_runs.py --config moldiff_macroguide
    python scripts/list_runs.py --paths               # bare paths, for piping
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'))

from macroguide.runs import default_outputs_dir, iter_runs


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--outdir', type=str, default=None,
                   help='output root (default: <repo>/outputs)')
    p.add_argument('--mode', choices=['unconditional', 'conditional'], default=None)
    p.add_argument('--status', choices=['running', 'complete', 'failed'], default=None)
    p.add_argument('--config', type=str, default=None,
                   help='substring match on the config name')
    p.add_argument('--limit', type=int, default=40)
    p.add_argument('--paths', action='store_true',
                   help='print only directory paths, one per line')
    return p.parse_args()


def main():
    args = parse_args()
    root = args.outdir or default_outputs_dir()

    runs = []
    for meta in iter_runs(root, mode=args.mode):
        if args.status and meta.get('status') != args.status:
            continue
        if args.config and args.config not in meta.get('config_name', ''):
            continue
        runs.append(meta)
        if len(runs) >= args.limit:
            break

    if not runs:
        print(f'No matching runs under {root}', file=sys.stderr)
        return 1

    if args.paths:
        for meta in runs:
            print(meta['path'])
        return 0

    header = f'{"run":58s} {"status":9s} {"mols":>6s} {"macro":>6s} {"rings":>5s}  guidance'
    print(header)
    print('-' * len(header))
    for meta in runs:
        results = meta.get('results') or {}
        guidance = meta.get('guidance') or {}
        terms = [n for n in ('h1_birth', 'h1_death', 'h0_death')
                 if (guidance.get(n) or {}).get('enabled')]
        summary = '+'.join(t.replace('h1_', 'H1-').replace('h0_', 'H0-') for t in terms)
        print(f'{meta["run_id"][:58]:58s} '
              f'{meta.get("status", "?"):9s} '
              f'{results.get("n_molecules", "-"):>6} '
              f'{results.get("n_macrocycles", "-"):>6} '
              f'{guidance.get("n_large_rings", "-"):>5}  '
              f'{summary or "none"}')

    print(f'\n{len(runs)} run(s) under {root}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
