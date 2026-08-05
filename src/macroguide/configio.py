"""Loading and composing run configs.

A run config names a base model and a checkpoint, and pulls in a guidance
preset from ``configs/guidance/``. An ablation includes ``macroguide.yml`` and
overrides the single key it changes, instead of restating the whole guidance
block.

    base_model: MolDiff
    model:
      checkpoint: ckpt/MolDiff.pt
    include: ../guidance/macroguide.yml
    guidance:
      n_large_rings: 2          # merged over the included preset
"""

from __future__ import annotations

import os
from typing import Any, Mapping, MutableMapping

import yaml
from easydict import EasyDict

from .config import GuidanceConfig

__all__ = ["load_run_config", "deep_merge", "guidance_from_run_config"]


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict:
    """Recursively merge ``override`` into ``base``; ``override`` takes precedence."""
    merged = dict(base)
    for key, value in override.items():
        if (
            key in merged
            and isinstance(merged[key], Mapping)
            and isinstance(value, Mapping)
        ):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _load_yaml(path: str) -> dict:
    with open(path, "r") as fh:
        return yaml.safe_load(fh) or {}


def load_run_config(path: str, _seen=None) -> EasyDict:
    """Load a run config, resolving ``include:`` relative to the file itself.

    Includes may chain; a cycle raises an error rather than recursing forever.
    """
    path = os.path.abspath(path)
    _seen = _seen or []
    if path in _seen:
        chain = " includes ".join(_seen + [path])
        raise ValueError(f"circular include: {chain}")

    raw: MutableMapping[str, Any] = _load_yaml(path)
    include = raw.pop("include", None)

    if include:
        includes = [include] if isinstance(include, str) else list(include)
        base: dict = {}
        for rel in includes:
            inc_path = os.path.normpath(
                os.path.join(os.path.dirname(path), rel)
            )
            base = deep_merge(base, load_run_config(inc_path, _seen + [path]))
        raw = deep_merge(base, raw)

    return EasyDict(raw)


def guidance_from_run_config(config: Mapping[str, Any]) -> GuidanceConfig:
    """Pull the ``guidance:`` block out of a run config."""
    raw = config.get("guidance") if hasattr(config, "get") else None
    if raw is None:
        return GuidanceConfig(model="none")
    # EasyDict subclasses dict, but the dataclass constructors need plain dicts
    return GuidanceConfig.from_dict(_plain(raw))


def _plain(obj):
    if isinstance(obj, Mapping):
        return {k: _plain(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_plain(v) for v in obj]
    return obj
