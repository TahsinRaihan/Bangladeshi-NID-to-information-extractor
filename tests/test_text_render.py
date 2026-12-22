"""Bangla text shaping must be ON, or synthetic training images get broken Bangla.

Each check runs in a fresh Python process: shaping can only be turned on before
PIL.ImageFont is first imported, and pytest may have imported it already.
"""

import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
FRIBIDI_DLL = REPO_ROOT / "third_party" / "fribidi" / "fribidi-0.dll"
BANGLA_FONTS = [REPO_ROOT / "data_gen" / "fonts" / "NotoSansBengali-Regular.ttf", Path("C:/Windows/Fonts/Nirmala.ttc")]

needs_fribidi = pytest.mark.skipif(
    sys.platform == "win32" and not FRIBIDI_DLL.exists(),
    reason="run scripts/setup_fribidi.py first",
)


def run_fresh(code: str) -> str:
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True, timeout=60
    )
    assert result.returncode == 0, result.stderr
    return result.stdout.strip()


def first_bangla_font() -> Path:
    for font in BANGLA_FONTS:
        if font.exists():
            return font
    pytest.skip("no Bangla font available")


@needs_fribidi
def test_shaping_turns_on():
    out = run_fresh(
        "from data_gen.text_render import enable_bangla_shaping; enable_bangla_shaping();"
        "from PIL import features; print(features.check('raqm'))"
    )
    assert out == "True"


@needs_fribidi
def test_conjunct_is_shaped():
    # Shaped, ক + ্ + ষ becomes one narrow glyph (ক্ষ). Unshaped, it is three glyphs side by side.
    font = first_bangla_font().as_posix()
    out = run_fresh(
        "from data_gen.text_render import enable_bangla_shaping; enable_bangla_shaping();"
        "from PIL import ImageFont as F;"
        f"shaped = F.truetype('{font}', 40, layout_engine=F.Layout.RAQM).getlength('ক্ষ');"
        f"basic = F.truetype('{font}', 40, layout_engine=F.Layout.BASIC).getlength('ক্ষ');"
        "print(shaped < basic * 0.8)"
    )
    assert out == "True"


@needs_fribidi
def test_missing_chars_finds_boxes():
    font = first_bangla_font().as_posix()
    out = run_fresh(
        "from data_gen.render_test_page import missing_chars; from PIL import ImageFont as F;"
        f"f = F.truetype('{font}', 40, layout_engine=F.Layout.RAQM);"
        "print(missing_chars(f, 'কখগ\\ue001'))"
    )
    assert out == "['\\ue001']"
