"""Metric registration.

A metric declares the population it is defined on, its cost, and whether it
needs a protein pocket. The runner uses those to select and dispatch.

Cost tiers:

    INSTANT     bookkeeping on flags already computed during sampling
    CHEAP       RDKit descriptors and counting
    MODERATE    needs a reference dataset loaded from disk (similarity)
    EXPENSIVE   PoseBusters
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Callable, Dict, List, Optional

from .populations import Population

__all__ = ["Cost", "MetricSpec", "register", "REGISTRY", "resolve_selection"]


class Cost(IntEnum):
    INSTANT = 0
    CHEAP = 1
    MODERATE = 2
    EXPENSIVE = 3


@dataclass
class MetricSpec:
    name: str
    fn: Callable
    population: Population
    cost: Cost
    group: str
    description: str
    # Conditional (pocket) runs only, e.g. pharmacophore satisfaction
    requires_pocket: bool = False

    def __repr__(self) -> str:
        return f"<metric {self.name} on {self.population.value} ({self.cost.name.lower()})>"


REGISTRY: Dict[str, MetricSpec] = {}


def register(
    name: str,
    population: Population,
    cost: Cost,
    group: str,
    description: str,
    requires_pocket: bool = False,
):
    """Decorator registering a metric function.

    The wrapped function receives ``(mols, context)``, with ``mols`` already
    filtered to ``population``.
    """

    def decorator(fn: Callable) -> Callable:
        if name in REGISTRY:
            raise ValueError(f"metric {name!r} registered twice")
        REGISTRY[name] = MetricSpec(
            name=name,
            fn=fn,
            population=population,
            cost=cost,
            group=group,
            description=description,
            requires_pocket=requires_pocket,
        )
        return fn

    return decorator


def resolve_selection(
    selection: Optional[str],
    has_pocket: bool = False,
    max_cost: Optional[Cost] = None,
) -> List[MetricSpec]:
    """Turn a ``--metrics`` string into the list of metrics to run.

    Accepts group names, individual metric names, ``all``, and ``-name`` to
    subtract. Examples::

        "basic"                  just the always-on counts and rates
        "all"                    everything applicable
        "all,-posebusters"       everything except the expensive one
        "basic,chem,rings"       specific groups
        "all,-novelty"           everything but one metric

    Groups: atoms, chem, pocket, posebusters, rings, similarity

    Metrics: atom_type_distribution, bicyclic_fraction, diversity,
    macrocycle_lipinski, novelty, pharmacophore_satisfaction, posebusters,
    ring_size_distribution

    ``evaluate.py --list-metrics`` prints these from the registry, so use that
    if this list has gone stale.

    Metrics needing a pocket are dropped when there isn't one; this does not
    raise an error.
    """
    groups: Dict[str, List[MetricSpec]] = {}
    for spec in REGISTRY.values():
        groups.setdefault(spec.group, []).append(spec)

    selection = (selection or "all").strip()
    include: List[str] = []
    exclude: List[str] = []

    for token in [t.strip() for t in selection.split(",") if t.strip()]:
        negate = token.startswith("-")
        token = token.lstrip("-")
        target = exclude if negate else include

        if token in ("all", "basic"):
            # "basic" selects no registered metrics: the headline rates are
            # always computed by the runner regardless of selection, so an
            # empty metric list means "headline only".
            if token == "all":
                target.extend(REGISTRY)
        elif token in groups:
            target.extend(s.name for s in groups[token])
        elif token in REGISTRY:
            target.append(token)
        else:
            known = sorted(set(list(groups) + list(REGISTRY) + ["all"]))
            raise ValueError(
                f"unknown metric or group {token!r}. Known: {', '.join(known)}"
            )

    chosen = [REGISTRY[n] for n in dict.fromkeys(include) if n not in set(exclude)]

    if not has_pocket:
        chosen = [s for s in chosen if not s.requires_pocket]
    if max_cost is not None:
        chosen = [s for s in chosen if s.cost <= max_cost]

    # Cheapest first
    return sorted(chosen, key=lambda s: (s.cost, s.group, s.name))
