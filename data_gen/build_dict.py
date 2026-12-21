"""Build data_gen/ben_dict.txt from the FINAL training labels (Bangla plan Step 9).

Never write the dictionary by hand.
- One character per line, sorted, no duplicates, no blank lines.
- NO space line (use_space_char: true adds the space).
- UTF-8 without BOM, LF endings.
- Same file for training, eval, export and inference. If it changes, retrain.
"""

from __future__ import annotations

import argparse
from pathlib import Path


def build_dictionary(label_files: list[Path]) -> list[str]:
    chars: set[str] = set()
    for path in label_files:
        with open(path, encoding="utf-8") as f:
            for line in f:
                _, label = line.rstrip("\n").split("\t", 1)
                chars.update(label)
    chars.discard(" ")
    return sorted(chars)


def write_dictionary(chars: list[str], out: Path) -> None:
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(chars) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("labels", nargs="+", type=Path, help="label files (path<TAB>text)")
    parser.add_argument("--out", type=Path, default=Path("data_gen/ben_dict.txt"))
    args = parser.parse_args()
    write_dictionary(build_dictionary(args.labels), args.out)


if __name__ == "__main__":
    main()
