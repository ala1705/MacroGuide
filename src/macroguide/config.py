"""Configuration objects for MacroGuide topological guidance.

The guidance is described entirely by data: every experiment in the paper,
the main method and all ablations, is a config file.

A guidance run is three independent terms plus a ring count:

  h1_birth   the largest H1 features should be *born* at or below
             ``l_star``: the longest edge needed to close the ring is then
             within bonding distance.
  h1_death   those features should *die* inside ``[d_min, d_max]``, which
             pins the ring to a particular size.
  h0_death   no H0 feature should survive past ``l_star``; this keeps the
             molecule connected within bonding distance.

Each term can be switched off independently; the ablations are combinations
of those flags.
``n_large_rings`` selects how many H1 features (ranked by death time) are
guided: 1 gives a single macrocycle, 2 a bicyclic molecule, and so on.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Mapping, Optional

__all__ = [
    "H1BirthConfig",
    "H1DeathConfig",
    "H0DeathConfig",
    "GuidanceConfig",
    "SizeConfig",
]


# Vietoris-Rips filtration value (Angstrom) treated as bonding distance.
# 2.0 is a little above typical bond lengths (C-C 1.54, C-N 1.47, C-O 1.43),
# so bonded neighbours fall under it with room to spare. Shared by the
# H1-birth and H0-death terms.
DEFAULT_L_STAR = 2.0

# Death-time window for a "macrocycle-sized" ring. Used for every headline
# number in the paper.
DEFAULT_D_MIN = 4.45
DEFAULT_D_MAX = 5.05


@dataclass
class H1BirthConfig:
    """Penalise H1 features that are born after ``l_star``.

    The default ``power = 1`` gives ``relu(birth - l_star)``.
    """

    enabled: bool = True
    weight: float = 1.0
    l_star: float = DEFAULT_L_STAR
    power: float = 1.0


@dataclass
class H1DeathConfig:
    """Pin H1 death times into ``[d_min, d_max]``.

    This is the term that sets ring size. The default ``power = 2`` gives a
    squared hinge on either side of the window.
    """

    enabled: bool = True
    weight: float = 1.0
    d_min: float = DEFAULT_D_MIN
    d_max: float = DEFAULT_D_MAX
    power: float = 2.0


@dataclass
class H0DeathConfig:
    """Penalise H0 features that survive past ``l_star`` (fragmentation).

    ``clamp`` bounds the H0 gradient elementwise to ``[-clamp, clamp]``; set it
    to ``None`` to disable. ``scale`` then multiplies the clamped gradient. The
    clamp is on by default for both base models:

        base model   clamp   scale
        MolDiff      1.0     1.0
        MolSnapper   1.0     0.75

    The MolSnapper scale is set in ``configs/base/molsnapper.yml``.
    """

    enabled: bool = True
    weight: float = 1.0
    l_star: float = DEFAULT_L_STAR
    power: float = 2.0
    clamp: Optional[float] = 1.0
    scale: float = 1.0


@dataclass
class SizeConfig:
    """How many atoms to generate.

    ``n_atoms`` is the number of graph nodes handed to the diffusion model,
    and an upper bound on the heavy-atom count of the molecule you get back.
    ``decode_output`` drops any node whose final argmax lands on the mask
    class, and on the MolSnapper path reconstruction keeps only the largest
    connected fragment.
    """

    n_atoms: Optional[int] = None


@dataclass
class GuidanceConfig:
    """Complete description of a guided sampling run."""

    # ``macroguide`` runs the topological terms below; ``none`` gives the
    # unmodified base model
    model: str = "macroguide"

    # Overall multiplier on the guidance displacement
    strength: float = 1.0

    # Applied while ``step < from_step`` and ``step % every == 0``. Steps count
    # down, so the default of 1000 means "from the start of denoising".
    from_step: int = 1000
    every: int = 1

    # Number of large rings to guide: 1 = macrocycle, 2 = bicyclic, ...
    n_large_rings: int = 1

    h1_birth: H1BirthConfig = field(default_factory=H1BirthConfig)
    h1_death: H1DeathConfig = field(default_factory=H1DeathConfig)
    h0_death: H0DeathConfig = field(default_factory=H0DeathConfig)

    size: SizeConfig = field(default_factory=SizeConfig)

    def __post_init__(self) -> None:
        if self.n_large_rings < 1:
            raise ValueError(f"n_large_rings must be >= 1, got {self.n_large_rings}")
        if self.every < 1:
            raise ValueError(f"every must be >= 1, got {self.every}")
        if self.h1_death.d_min > self.h1_death.d_max:
            raise ValueError(
                f"h1_death.d_min ({self.h1_death.d_min}) exceeds "
                f"d_max ({self.h1_death.d_max})"
            )

    @property
    def is_active(self) -> bool:
        """Whether this config displaces anything."""
        if self.model == "none" or self.strength <= 0:
            return False
        return any(
            (self.h1_birth.enabled, self.h1_death.enabled, self.h0_death.enabled)
        )

    @classmethod
    def from_dict(cls, raw: Optional[Mapping[str, Any]]) -> "GuidanceConfig":
        """Build from a plain mapping (e.g. a parsed YAML ``guidance:`` block).

        Unknown keys raise an error, so a typo in a config file cannot
        silently run the default.
        """
        if raw is None:
            return cls(model="none")
        raw = dict(raw)

        sub = {}
        for key, sub_cls in (
            ("h1_birth", H1BirthConfig),
            ("h1_death", H1DeathConfig),
            ("h0_death", H0DeathConfig),
            ("size", SizeConfig),
        ):
            block = raw.pop(key, None) or {}
            block = dict(block)
            unknown = set(block) - {f for f in sub_cls.__dataclass_fields__}
            if unknown:
                raise ValueError(
                    f"unknown key(s) in guidance.{key}: {sorted(unknown)}"
                )
            sub[key] = sub_cls(**block)

        unknown = set(raw) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown key(s) in guidance: {sorted(unknown)}")

        return cls(**raw, **sub)

    def to_dict(self) -> dict:
        return asdict(self)

    def describe(self) -> str:
        """One-line summary, for logging into the run directory."""
        if not self.is_active:
            return "guidance: none"
        terms = [
            name
            for name, cfg in (
                ("h1_birth", self.h1_birth),
                ("h1_death", self.h1_death),
                ("h0_death", self.h0_death),
            )
            if cfg.enabled
        ]
        return (
            f"guidance: {self.model} rings={self.n_large_rings} "
            f"terms=[{'+'.join(terms) or 'none'}] "
            f"window=[{self.h1_death.d_min}, {self.h1_death.d_max}] "
            f"l*={self.h1_birth.l_star} strength={self.strength} "
            f"from={self.from_step} every={self.every}"
        )

    def run_tag(self) -> str:
        """Short filesystem-safe tag identifying this configuration."""
        if not self.is_active:
            return "noguide"
        off = [
            name
            for name, cfg in (
                ("h1b", self.h1_birth),
                ("h1d", self.h1_death),
                ("h0d", self.h0_death),
            )
            if not cfg.enabled
        ]
        tag = (
            f"rings{self.n_large_rings}"
            f"_d{self.h1_death.d_min}-{self.h1_death.d_max}"
            f"_s{self.strength}_from{self.from_step}_every{self.every}"
        )
        if off:
            tag += "_no-" + "-".join(off)
        return tag
