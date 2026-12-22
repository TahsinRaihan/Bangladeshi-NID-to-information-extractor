"""Build data_gen/ben_dict.txt from the FINAL training labels (Bangla plan Step 9).

Never write the dictionary by hand.
- One character per line, sorted, no duplicates, no blank lines.
- NO space line (use_space_char: true adds the space).
- UTF-8 without BOM, LF endings.
- Same file for training, eval, export and inference. If it changes, retrain.

Unicode-order labels and visual-order labels need different dictionaries (visual order has
no ো ৌ, but has ৗ). Build each from its own label files:
    python -m data_gen.build_dict data/ocr/synth/synth_pilot.txt
    python -m data_gen.build_dict data/ocr/synth/synth_pilot_visual.txt --out data_gen/ben_dict_visual.txt

Stops with an error if a label has a character that can't be on a card (not in LABEL_CHARS),
so junk never gets into the dictionary. --allow-unknown skips that guard.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from nid.bangla_text import LABEL_CHARS, SPLIT_SIGNS  # noqa: E402

# Characters visual-order labels may have on top of LABEL_CHARS (the 2nd half of split ো ৌ).
VISUAL_EXTRA = frozenset("".join(SPLIT_SIGNS.values()))
ALLOWED = LABEL_CHARS | VISUAL_EXTRA


def build_dictionary(label_files: list[Path]) -> list[str]:
    chars: set[str] = set()
    for path in label_files:
        with open(path, encoding="utf-8") as f:
            for n, line in enumerate(f, 1):
                parts = line.rstrip("\n").split("\t")
                if len(parts) != 2:
                    raise ValueError(f"{path}:{n}: needs exactly one TAB")
                chars.update(parts[1])
    chars.discard(" ")
    return sorted(chars)


def unexpected_chars(chars: list[str]) -> list[str]:
    return [c for c in chars if c not in ALLOWED]


def write_dictionary(chars: list[str], out: Path) -> None:
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(chars) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("labels", nargs="+", type=Path, help="label files (path<TAB>text)")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "data_gen" / "ben_dict.txt")
    parser.add_argument("--allow-unknown", action="store_true", help="allow characters not in LABEL_CHARS")
    args = parser.parse_args()

    chars = build_dictionary(args.labels)
    bad = unexpected_chars(chars)
    if bad and not args.allow_unknown:
        sys.exit("Labels have characters that can't be on a card: "
                 + " ".join(f"{c!r} (U+{ord(c):04X})" for c in bad)
                 + "\nFix the labels, or pass --allow-unknown if they are really wanted.")
    write_dictionary(chars, args.out)
    print(f"Wrote {len(chars)} characters to {args.out}")


if __name__ == "__main__":
    main()
