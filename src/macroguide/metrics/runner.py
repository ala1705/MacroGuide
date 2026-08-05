"""Running a selection of metrics over a set of generated molecules.

The flow is always the same:

    1. classify every generated molecule into the nested populations
    2. report the headline rates
    3. run whichever metrics were selected, each on its declared population
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .populations import Population, PopulationSet, build_populations
from .registry import Cost, MetricSpec, resolve_selection

# Importing these registers their metrics
from . import basic as _basic          # noqa: F401
from . import pose_busters as _pose_busters  # noqa: F401
from . import pharmacophore as _pharma  # noqa: F401
from . import similarity as _similarity  # noqa: F401

__all__ = ["EvalContext", "evaluate", "format_report"]


@dataclass
class EvalContext:
    """Everything the metrics might need, gathered in one place."""

    size_threshold: int = 12
    min_shared_atoms: int = 0          # bicyclic definition; 0 = any two large rings
    reference_root: Optional[str] = None   # override for data/geom_drug
    protein_path: Optional[str] = None     # triggers protein-aware PoseBusters
    pharmacophore_reference: Optional[dict] = None
    pharmacophore_distance: float = 1.0
    pharmacophore_fraction: float = 0.8
    logger: Any = None

    # caches / outputs
    posebusters_frame: Any = None
    _similarity: Any = field(default=None, repr=False)

    @property
    def has_pocket(self) -> bool:
        return self.protein_path is not None or self.pharmacophore_reference is not None


def evaluate(
    mols,
    selection: Optional[str] = None,
    context: Optional[EvalContext] = None,
    sources: Optional[List[str]] = None,
    max_cost: Optional[Cost] = None,
) -> Dict[str, Any]:
    """Classify molecules and run the selected metrics.

    ``mols`` is the raw generated list and may contain ``None`` or
    unsanitisable entries. Do not pre-filter it; the rates count them.
    """
    context = context or EvalContext()

    populations = build_populations(
        mols, size_threshold=context.size_threshold, sources=sources
    )

    report: Dict[str, Any] = {
        "populations": populations.counts(),
        "headline": populations.rates(),
        "metrics": {},
        "skipped": {},
        "failed": {},
        "timings": {},
    }

    specs = resolve_selection(
        selection, has_pocket=context.has_pocket, max_cost=max_cost
    )

    for spec in specs:
        subset = populations.mols(spec.population)
        if not subset:
            # An empty population is a result, not an error
            report["skipped"][spec.name] = (
                f"empty population '{spec.population.value}'"
            )
            continue

        if context.logger:
            context.logger.info(
                "%s: %d %s molecules (%s)",
                spec.name, len(subset), spec.population.value, spec.cost.name.lower(),
            )

        started = time.time()
        try:
            values = spec.fn(subset, context)
        except Exception as exc:
            # A crash is not a skip: reported separately so it reaches the exit code
            report["failed"][spec.name] = f"{type(exc).__name__}: {exc}"
            if context.logger:
                context.logger.warning("%s failed: %s", spec.name, exc)
            continue
        report["timings"][spec.name] = round(time.time() - started, 2)

        # Record what each number was computed over
        for key, value in (values or {}).items():
            report["metrics"][key] = value
        report.setdefault("populations_used", {})[spec.name] = {
            "population": spec.population.value,
            "n": len(subset),
        }

    return report


def format_report(report: Dict[str, Any], title: str = "") -> str:
    """Render a report as readable text, denominators included."""
    lines = []
    if title:
        lines += [title, "=" * len(title)]

    counts = report["populations"]
    head = report["headline"]
    n_gen = counts["n_generated"]
    n_success = counts["n_successful"]

    lines += [
        "",
        "Populations",
        "-----------",
        f"  generated    {n_gen:6d}",
        f"  valid        {counts['n_valid']:6d}   validity       {head['validity']:.3f}  (/generated)",
        f"  connected    {counts['n_connected']:6d}   connectivity   {head['connectivity']:.3f}  (/valid)",
        f"  successful   {n_success:6d}   successfulness {head['successfulness']:.3f}  (/generated)",
        f"  macrocyclic  {counts['n_macrocyclic']:6d}   macrocycle     {head['macrocycle_rate']:.3f}  (/successful)",
    ]

    used = report.get("populations_used") or {}
    if used:
        by_pop = {}
        for name, info in used.items():
            by_pop.setdefault((info["population"], info["n"]), []).append(name)
        lines += ["", "Metrics computed over"]
        for (pop, n), names in sorted(by_pop.items()):
            lines.append(f"  {pop} (n={n}): {', '.join(sorted(names))}")

    metrics = report.get("metrics") or {}
    if metrics:
        lines += ["", "Values", "------"]
        for key in sorted(metrics):
            value = metrics[key]
            if isinstance(value, float):
                lines.append(f"  {key:44s} {value:.4f}")
            elif isinstance(value, dict):
                inner = ", ".join(
                    f"{k}: {v:.3f}" if isinstance(v, float) else f"{k}: {v}"
                    for k, v in list(value.items())[:12]
                )
                lines.append(f"  {key:44s} {{{inner}}}")
            else:
                lines.append(f"  {key:44s} {value}")

    skipped = report.get("skipped") or {}
    if skipped:
        lines += ["", "Skipped", "-------"]
        for name, reason in sorted(skipped.items()):
            lines.append(f"  {name:28s} {reason}")

    failed = report.get("failed") or {}
    if failed:
        lines += ["", "FAILED", "------"]
        for name, reason in sorted(failed.items()):
            lines.append(f"  {name:28s} {reason}")

    return "\n".join(lines)
