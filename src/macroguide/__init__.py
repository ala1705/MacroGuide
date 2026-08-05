"""MacroGuide: topological guidance for macrocycle generation.

The guidance sees only atom positions and the batch assignment, so the same
code works with both base models.

From a sampler::

    from macroguide import GuidanceConfig, MacroGuide

    guide = MacroGuide(GuidanceConfig.from_dict(config.guidance))
    ...
    if guide.active_at(step):
        with torch.enable_grad():
            pos_in = pos_pert.detach().requires_grad_(True)
            pos_prev = pos_prev + guide.delta(pos_in, batch_node)
"""

from .config import (
    GuidanceConfig,
    H0DeathConfig,
    H1BirthConfig,
    H1DeathConfig,
    SizeConfig,
)
from .configio import deep_merge, guidance_from_run_config, load_run_config
from .generate import load_model, sample_in_pocket, sample_molecules, successful
from .guidance import MacroGuide, build_guidance, split_by_molecule

__all__ = [
    "GuidanceConfig",
    "load_run_config",
    "guidance_from_run_config",
    "deep_merge",
    "H1BirthConfig",
    "H1DeathConfig",
    "H0DeathConfig",
    "SizeConfig",
    "MacroGuide",
    "build_guidance",
    "split_by_molecule",
    "load_model",
    "sample_molecules",
    "sample_in_pocket",
    "successful",
]

__version__ = "0.1.0"
