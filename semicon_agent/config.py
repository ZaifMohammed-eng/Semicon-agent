"""Configuration: packaged defaults deep-merged with a user YAML file."""
from __future__ import annotations

import copy
from importlib import resources
from pathlib import Path
from typing import Any

import yaml


class Cfg(dict):
    """Dict with attribute access, recursively."""

    def __getattr__(self, name: str) -> Any:
        try:
            value = self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc
        return value

    def __setattr__(self, name: str, value: Any) -> None:
        self[name] = value

    @classmethod
    def wrap(cls, obj: Any) -> Any:
        if isinstance(obj, dict):
            return cls({k: cls.wrap(v) for k, v in obj.items()})
        if isinstance(obj, list):
            return [cls.wrap(v) for v in obj]
        return obj


def _deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def default_dict() -> dict:
    text = resources.files("semicon_agent").joinpath("data/defaults.yaml").read_text()
    return yaml.safe_load(text)


def load_config(path: str | Path | None = None, overrides: dict | None = None) -> Cfg:
    data = default_dict()
    if path:
        user = yaml.safe_load(Path(path).read_text()) or {}
        data = _deep_merge(data, user)
    if overrides:
        data = _deep_merge(data, overrides)
    cfg = Cfg.wrap(data)
    _expand_paths(cfg)
    _validate(cfg)
    return cfg


def _expand_paths(cfg: Cfg) -> None:
    import os
    ex = os.path.expanduser
    for k in ("pw", "ph", "dynmat", "pp", "lmp"):
        cfg.executables[k] = ex(cfg.executables[k])
    cfg.qe.pseudo_dir = ex(cfg.qe.pseudo_dir)
    cfg.workdir = ex(cfg.workdir)
    for k in ("docs_dir", "references_dir"):
        if cfg.get(k):
            cfg[k] = ex(cfg[k])


def _validate(cfg: Cfg) -> None:
    if cfg.compute.backend not in ("local", "slurm"):
        raise ValueError("compute.backend must be 'local' or 'slurm'")
    if cfg.qe.relax not in ("none", "relax", "vc-relax"):
        raise ValueError("qe.relax must be none | relax | vc-relax")
    if cfg.qe.gap_correction not in ("none", "scissor"):
        raise ValueError("qe.gap_correction must be none | scissor")
    if cfg.md.potential.style not in ("buckingham", "custom", "mace"):
        raise ValueError("md.potential.style must be buckingham | custom | mace")
    for f in cfg.design_space.fractions:
        if not 0.0 <= f < 1.0:
            raise ValueError(f"dopant fraction {f} outside [0, 1)")
    unknown = set(cfg.specs.required) - {"k", "band_gap", "diffusivity", "e_hull", "cbo"}
    if unknown:
        raise ValueError(f"unknown required specs: {sorted(unknown)}")
