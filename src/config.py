"""YAML config loader."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Union

import yaml

PathLike = Union[str, Path]


def load_config(path: PathLike) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def project_root_from_config(cfg: Dict[str, Any], config_path: PathLike) -> Path:
    """Resolve project root: paths.root relative to config file's parent parent if needed."""
    config_path = Path(config_path).resolve()
    root = cfg.get("paths", {}).get("root", ".")
    candidate = (config_path.parent.parent / root).resolve()
    if (candidate / "configs").exists() or (candidate / "src").exists():
        return candidate
    return Path(root).resolve()
