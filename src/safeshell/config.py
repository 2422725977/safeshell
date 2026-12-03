"""YAML configuration loading and run-isolated Drive directory management."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class RunDirs:
    """Isolated artifact directories under `<drive_root>/<run_tag>/`."""

    root: Path
    data_dir: Path
    sft_dir: Path
    dpo_dir: Path
    eval_dir: Path
    gguf_dir: Path

    def ensure_exists(self) -> "RunDirs":
        """Create all run subdirectories if they do not already exist."""
        for path in (
            self.root,
            self.data_dir,
            self.sft_dir,
            self.dpo_dir,
            self.eval_dir,
            self.gguf_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)
        return self


def load_config(path: str | Path) -> dict[str, Any]:
    """Load and validate a SafeShell YAML configuration file."""
    cfg_path = Path(path)
    with cfg_path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    if not isinstance(cfg, dict):
        raise ValueError(f"Expected mapping in config {cfg_path}, got {type(cfg).__name__}")
    for required in ("run_tag", "model_name", "base_model", "drive_root"):
        if not cfg.get(required):
            raise ValueError(f"Missing required config key: {required}")
    return cfg


def get_run_dirs(cfg: dict[str, Any], base_override: str | Path | None = None) -> RunDirs:
    """Resolve isolated directories for a single `run_tag`."""
    drive_root = Path(base_override) if base_override is not None else Path(cfg["drive_root"])
    root = drive_root / str(cfg["run_tag"])
    return RunDirs(
        root=root,
        data_dir=root / "data",
        sft_dir=root / "sft",
        dpo_dir=root / "dpo",
        eval_dir=root / "eval",
        gguf_dir=root / "gguf",
    )
