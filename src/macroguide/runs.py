"""Run directories: naming, metadata, and discovery.

Every sampling run gets one directory under a shared ``outputs/`` root, named

    {mode}_{config_name}_{timestamp}[_{tag}]
    e.g. unconditional_moldiff_macroguide_20260723_153012

``mode`` is ``unconditional`` (MolDiff) or ``conditional`` (MolSnapper, pocket
conditioned).

The layout keeps the file names the original repos used (``log.txt``,
``SMILES.txt``, ``sdf/``, ``samples_all.pt``) so existing analysis scripts
keep working, and adds two things:

    run.json      machine-readable description of the run
    config.yml    the resolved config, after includes and --set overrides
"""

from __future__ import annotations

import json
import os
import platform
import socket
import subprocess
import time
from datetime import datetime
from typing import Any, Iterator, Mapping, Optional

import yaml

__all__ = [
    "repo_root",
    "default_outputs_dir",
    "RunDir",
    "iter_runs",
    "load_run",
]

TIMESTAMP_FORMAT = "%Y%m%d_%H%M%S"
METADATA_NAME = "run.json"
RESOLVED_CONFIG_NAME = "config.yml"


def repo_root() -> str:
    """Directory containing ``src/``, i.e. the checkout root."""
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def default_outputs_dir() -> str:
    """Shared output root, next to ``ckpt/``. Both base models write here."""
    return os.path.join(repo_root(), "outputs")


def _git_revision() -> Optional[str]:
    try:
        out = subprocess.run(
            ["git", "-C", repo_root(), "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=5,
        )
        return out.stdout.strip() or None
    except Exception:
        return None


def _package_versions() -> dict:
    versions = {"python": platform.python_version()}
    for name in ("torch", "numpy", "torch_geometric", "rdkit", "macroguide"):
        try:
            module = __import__(name)
            versions[name] = getattr(module, "__version__", "unknown")
        except Exception:
            versions[name] = None
    return versions


def _plain(obj):
    """Recursively convert EasyDict/mappings to plain containers for dumping."""
    if isinstance(obj, Mapping):
        return {k: _plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_plain(v) for v in obj]
    return obj


class RunDir:
    """A single sampling run's output directory.

    Create it at the start of a run, then call ``finalise`` at the end so
    the metadata records how it went.  A run that dies partway keeps
    ``status: running``, which is how you spot crashed jobs later.
    """

    def __init__(self, path: str, metadata: dict):
        self.path = path
        self.metadata = metadata
        self._start = time.time()

    # -- creation ---------------------------------------------------------

    @classmethod
    def create(
        cls,
        mode: str,
        config_name: str,
        *,
        root: Optional[str] = None,
        tag: str = "",
        config: Optional[Mapping[str, Any]] = None,
        guidance=None,
        cli_args: Optional[Mapping[str, Any]] = None,
        overrides: Optional[list] = None,
    ) -> "RunDir":
        if mode not in ("unconditional", "conditional"):
            raise ValueError(
                f"mode must be 'unconditional' or 'conditional', got {mode!r}"
            )
        root = root or default_outputs_dir()
        stamp = datetime.now().strftime(TIMESTAMP_FORMAT)

        name = f"{mode}_{config_name}_{stamp}"
        if tag:
            name = f"{name}_{tag}"

        # Collisions only happen when two runs start in the same second with
        # the same config; a numeric suffix is enough to separate them.
        path = os.path.join(root, name)
        suffix = 1
        while os.path.exists(path):
            path = os.path.join(root, f"{name}_{suffix}")
            suffix += 1
        os.makedirs(path)

        metadata = {
            "run_id": os.path.basename(path),
            "mode": mode,
            "config_name": config_name,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "status": "running",
            "cli": _plain(dict(cli_args or {})),
            "overrides": list(overrides or []),
            "env": {
                "hostname": socket.gethostname(),
                "git_revision": _git_revision(),
                **_package_versions(),
            },
        }
        if guidance is not None:
            metadata["guidance"] = guidance.to_dict()
            metadata["guidance_summary"] = guidance.describe()
        if config is not None:
            plain = _plain(config)
            metadata["checkpoint"] = (plain.get("model") or {}).get("checkpoint")
            metadata["base_model"] = plain.get("base_model")
            with open(os.path.join(path, RESOLVED_CONFIG_NAME), "w") as fh:
                yaml.safe_dump(plain, fh, sort_keys=False, default_flow_style=False)

        run = cls(path, metadata)
        run._write()
        return run

    # -- paths ------------------------------------------------------------

    def subdir(self, *parts: str) -> str:
        """Path to a subdirectory, created on demand."""
        path = os.path.join(self.path, *parts)
        os.makedirs(path, exist_ok=True)
        return path

    def file(self, *parts: str) -> str:
        return os.path.join(self.path, *parts)

    # -- metadata ---------------------------------------------------------

    def _write(self) -> None:
        with open(self.file(METADATA_NAME), "w") as fh:
            json.dump(self.metadata, fh, indent=2)

    def update(self, **fields) -> None:
        """Merge fields into the metadata and flush to disk."""
        self.metadata.update(fields)
        self._write()

    def record_results(self, **results) -> None:
        """Merge into the ``results`` block, e.g. molecule counts."""
        self.metadata.setdefault("results", {}).update(results)
        self._write()

    def finalise(self, status: str = "complete", **results) -> None:
        self.metadata["status"] = status
        self.metadata.setdefault("results", {}).update(results)
        self.metadata["results"]["duration_s"] = round(time.time() - self._start, 1)
        self._write()

    def __repr__(self) -> str:
        return f"RunDir({self.metadata['run_id']!r})"


# -- discovery ------------------------------------------------------------


def load_run(path: str) -> Optional[dict]:
    """Read one run's metadata, or ``None`` if it has none."""
    meta_path = os.path.join(path, METADATA_NAME)
    if not os.path.exists(meta_path):
        return None
    try:
        with open(meta_path) as fh:
            metadata = json.load(fh)
    except (OSError, json.JSONDecodeError):
        return None
    metadata["path"] = path
    return metadata


def iter_runs(root: Optional[str] = None, mode: Optional[str] = None) -> Iterator[dict]:
    """Yield metadata for every run under ``root``, newest first.

    Directories without a ``run.json`` are skipped.
    """
    root = root or default_outputs_dir()
    if not os.path.isdir(root):
        return
    for name in sorted(os.listdir(root), reverse=True):
        metadata = load_run(os.path.join(root, name))
        if metadata is None:
            continue
        if mode is not None and metadata.get("mode") != mode:
            continue
        yield metadata
