"""Make sure Pillow draws Bangla correctly. Every script that draws Bangla calls this FIRST.

Usage (at the very top of the script, before anything imports PIL.ImageFont):

    from data_gen.text_render import enable_bangla_shaping
    enable_bangla_shaping()
    from PIL import ImageFont  # only after the call above

Why the order matters: Pillow looks for the FriBiDi DLL once, when its font module first loads.
If the DLL folder is added after that, Bangla shaping stays OFF and conjuncts come out broken.

Windows: run `python scripts/setup_fribidi.py` once to get the DLL.
Linux: install libfribidi from the system packages; nothing else to do.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
FRIBIDI_DIR = REPO_ROOT / "third_party" / "fribidi"


def enable_bangla_shaping() -> None:
    """Turn on Pillow's text shaper (raqm). Raise with a clear fix if it can't be turned on."""
    if sys.platform == "win32" and FRIBIDI_DIR.is_dir():
        path = os.environ.get("PATH", "")
        if str(FRIBIDI_DIR) not in path.split(os.pathsep):
            os.environ["PATH"] = str(FRIBIDI_DIR) + os.pathsep + path

    from PIL import features

    if features.check("raqm"):
        return

    if sys.platform != "win32":
        fix = "Install libfribidi (e.g. apt install libfribidi0)."
    elif not (FRIBIDI_DIR / "fribidi-0.dll").exists():
        fix = "Run: python scripts/setup_fribidi.py"
    else:
        fix = ("fribidi-0.dll is present but was not loaded. Most likely PIL.ImageFont was imported "
               "before enable_bangla_shaping() was called. Call it first.")
    raise RuntimeError(f"Bangla text shaping (raqm) is OFF, so Bangla would be drawn wrongly. {fix}")
