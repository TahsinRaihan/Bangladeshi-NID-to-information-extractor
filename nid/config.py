"""Load runtime settings from configs/pipeline.yaml."""

from __future__ import annotations

from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "pipeline.yaml"


def load_config(path: str | Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Read pipeline.yaml and return it as a dict.

    Relative model paths are resolved against the repo root.
    """
    raise NotImplementedError("Execution Plan Step 26: load pipeline.yaml (pyyaml)")
