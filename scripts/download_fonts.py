"""Download the open-license fonts used for synthetic data into data_gen/fonts/ (gitignored).

Every file is pinned (fixed commit or fixed checksum) and checked by sha256, so the GPU PC gets
exactly the same fonts. Each font's license text goes into data_gen/fonts/licenses/.
Licenses and status of every font (also the ones NOT downloaded here): data_gen/fonts/README.md.

Run once, inside env-paddle:  python scripts/download_fonts.py
"""

from __future__ import annotations

import hashlib
import sys
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
FONTS_DIR = REPO_ROOT / "data_gen" / "fonts"
LICENSES_DIR = FONTS_DIR / "licenses"

GOOGLE = "https://raw.githubusercontent.com/google/fonts/ba5b6e57f9ba58c967fbe54dafb5eaa12fcc77c9/ofl"
KALPURUSH = "https://raw.githubusercontent.com/potasiyam/Kalpurush/212bef1414db954b9259f099c0fdbad5cd95a80e"
MUKTI_REPO = "https://raw.githubusercontent.com/mitradranirban/fonts-mukti/5c7ec1e35fcbd0022810f09d7da4941e39201a9a"
MUKTI_DL = "https://freebangfont.nongnu.org/dl"  # not versioned: pinned by checksum only

# (file name saved as, url, sha256)
FONTS = [
    ("Kalpurush.ttf", f"{KALPURUSH}/release/Kalpurush0.258ship.ttf",
     "83613a03e53aad8337f2be9fb974409a23c1d99b3b4b494567ba9d156c492b01"),
    ("HindSiliguri-Regular.ttf", f"{GOOGLE}/hindsiliguri/HindSiliguri-Regular.ttf",
     "45071a7da902a74877f432722f525d00502d61aef71fca4cab3da8a23156c33d"),
    ("HindSiliguri-Medium.ttf", f"{GOOGLE}/hindsiliguri/HindSiliguri-Medium.ttf",
     "f2759c530d647720a4d4e99faef3c2d150e1452193a9c83fb81c8d29805c13ea"),
    ("HindSiliguri-SemiBold.ttf", f"{GOOGLE}/hindsiliguri/HindSiliguri-SemiBold.ttf",
     "92a9a68240883467830b87b2568242a59e68d4535e9e15f087650e12c4aaca83"),
    ("HindSiliguri-Bold.ttf", f"{GOOGLE}/hindsiliguri/HindSiliguri-Bold.ttf",
     "d135765781d1a4aebc7dd4a2af221427ec8689060121d8a48b19bca3eeb3977e"),
    # Variable fonts: one file holds every weight (Pillow: font.set_variation_by_axes)
    ("NotoSansBengali-Variable.ttf", f"{GOOGLE}/notosansbengali/NotoSansBengali%5Bwdth,wght%5D.ttf",
     "dcd42978094e584a849c84a51450eeac40c8826057d566ea6d4b9627a403a05a"),
    ("NotoSerifBengali-Variable.ttf", f"{GOOGLE}/notoserifbengali/NotoSerifBengali%5Bwdth,wght%5D.ttf",
     "083180a7b47cf3b101ed55a8724aa1b38869daa9baf23b7cf198f9d225365aba"),
    ("Mukti-Regular.otf", f"{MUKTI_DL}/mukti.otf",
     "61a48d7f6cfc22788b6a25cb174efe3a0dde2267d5f7f62257862789999caca2"),
    ("Mukti-Bold.otf", f"{MUKTI_DL}/muktibold.otf",
     "37590b4eb862d769222ce8913965882b34d602a025594eca3596d18b4d8b293b"),
    # English (Latin) font with the same letter widths as Arial
    ("Arimo-Variable.ttf", f"{GOOGLE}/arimo/Arimo%5Bwght%5D.ttf",
     "e43898b143ec826ac8cb4034816458a7047fbe0836558de2a1f8c6223ae3e0ca"),
]

LICENSES = [
    ("Kalpurush-OFL.txt", f"{KALPURUSH}/LICENSE",
     "1b0a2dcbd041d2b85141ef4e57fac8f02f8b6b82757149546806bc39558e397e"),
    ("HindSiliguri-OFL.txt", f"{GOOGLE}/hindsiliguri/OFL.txt",
     "4b255eb44f613a8e426e195f0d0b7e10fcba1af7eb6047d9a7f4f3c449940e19"),
    ("NotoSansBengali-OFL.txt", f"{GOOGLE}/notosansbengali/OFL.txt",
     "754f0e221aa7d5a915489f3bf1f20fe53ddc35ab2834a4d91656d78f9622de70"),
    ("NotoSerifBengali-OFL.txt", f"{GOOGLE}/notoserifbengali/OFL.txt",
     "754f0e221aa7d5a915489f3bf1f20fe53ddc35ab2834a4d91656d78f9622de70"),
    ("Mukti-GPL3-font-exception.txt", f"{MUKTI_REPO}/LICENCE",
     "e197b622b786220bf9ab4ab009f512addaeff979cab07575c32278ba191bd345"),
    ("Arimo-OFL.txt", f"{GOOGLE}/arimo/OFL.txt",
     "11cce536cd2f3864d767003af5dcd739e2e15818cf2279b6175edeadd3960992"),
]


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch(name: str, url: str, sha256: str, out_dir: Path) -> str:
    dest = out_dir / name
    if dest.exists() and sha256_of(dest) == sha256:
        return "ok (already there)"
    with urllib.request.urlopen(url, timeout=60) as response:
        data = response.read()
    digest = hashlib.sha256(data).hexdigest()
    if digest != sha256:
        raise RuntimeError(f"{name}: checksum mismatch (got {digest}). The source changed; check it by hand.")
    out_dir.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    return "downloaded"


def main() -> int:
    for name, url, sha in FONTS:
        print(f"{name}: {fetch(name, url, sha, FONTS_DIR)}")
    for name, url, sha in LICENSES:
        print(f"licenses/{name}: {fetch(name, url, sha, LICENSES_DIR)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
