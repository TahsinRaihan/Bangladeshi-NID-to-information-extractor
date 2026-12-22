"""Download fribidi-0.dll so Pillow can shape Bangla text on Windows.

Why: Pillow's Windows build already contains raqm (the text shaper) but only switches it on
when it can load FriBiDi. Without it, Bangla conjuncts and vowel signs are drawn wrongly.

What it does:
- Downloads the conda-forge FriBiDi package (pinned version, checked by sha256).
- Puts only fribidi-0.dll into third_party/fribidi/ (gitignored). Nothing is installed in Windows.
- data_gen/text_render.py adds that folder to the DLL search path at runtime.

Run once, inside env-paddle:  python scripts/setup_fribidi.py
Not needed on Linux (use the system libfribidi instead).
FriBiDi license: LGPL-2.1-or-later (loaded as a separate DLL, used for data generation only).
"""

from __future__ import annotations

import hashlib
import io
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path

import zstandard

VERSION = "1.0.18"
URL = f"https://conda.anaconda.org/conda-forge/win-64/fribidi-{VERSION}-hfd05255_0.conda"
SHA256 = "beb4dad871f0e1fcfb088698ec08898bca9f4b0b385053aafafe4eee352654b5"
DLL_IN_PACKAGE = "Library/bin/fribidi-0.dll"

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "third_party" / "fribidi"


def download() -> bytes:
    with urllib.request.urlopen(URL, timeout=60) as response:
        data = response.read()
    digest = hashlib.sha256(data).hexdigest()
    if digest != SHA256:
        raise RuntimeError(f"sha256 mismatch: got {digest}, expected {SHA256}")
    return data


def extract_dll(conda_file: bytes) -> bytes:
    # A .conda file is a zip holding a zstd-compressed tar of the package files
    with zipfile.ZipFile(io.BytesIO(conda_file)) as outer:
        inner_name = next(n for n in outer.namelist() if n.startswith("pkg-") and n.endswith(".tar.zst"))
        compressed = outer.read(inner_name)
    tar_bytes = zstandard.ZstdDecompressor().stream_reader(io.BytesIO(compressed)).read()
    with tarfile.open(fileobj=io.BytesIO(tar_bytes)) as tar:
        member = tar.extractfile(DLL_IN_PACKAGE)
        if member is None:
            raise RuntimeError(f"{DLL_IN_PACKAGE} not found in the package")
        return member.read()


def main() -> None:
    if sys.platform != "win32":
        print("Not Windows: install libfribidi from the system package manager instead.")
        return
    target = OUT_DIR / "fribidi-0.dll"
    if target.exists():
        print(f"Already present: {target}")
        return
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    target.write_bytes(extract_dll(download()))
    print(f"Saved {target} (FriBiDi {VERSION})")


if __name__ == "__main__":
    main()
