"""Character and conjunct coverage check (Bangla plan Step 10).

Pass rule (for the full training set, ~400,000 lines):
  - every Bangla label character (the 71 in BANGLA_LABEL_CHARS) appears >= 2,000 times
  - every other label character (English digits, : - / , . ( ) ') appears >= 500 times
  - every conjunct that is common in the corpus (>= 20 times in data/corpora) appears >= 200 times
    (one-off conjuncts from foreign names on Wikipedia are not required)
--scaled: for a smaller set (like the 50,000-line pilot), the three thresholds are scaled
down in proportion to the number of lines (FULL_SET_LINES lines = full thresholds).
If it fails, generate more coverage/hard lines and run again.

Count the Unicode-order label files only (visual order splits ো ৌ, which changes the counts).

Usage (inside env-paddle):
    python -m data_gen.check_coverage data/ocr/synth/synth_train.txt
    python -m data_gen.check_coverage data/ocr/synth/synth_pilot.txt --scaled
Exit code 0 = pass, 1 = fail.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from nid.bangla_text import BANGLA_LABEL_CHARS, OTHER_LABEL_CHARS, conjuncts  # noqa: E402

MIN_CHAR_COUNT = 2000
MIN_OTHER_COUNT = 500
MIN_CONJUNCT_COUNT = 200
CORPUS_MIN = 20           # a conjunct must appear this often in the corpus to be required
FULL_SET_LINES = 400_000  # the thresholds above are for a set this big
CORPUS_FILES = ("names_bn.txt", "addresses_bn.txt", "places_bn.txt", "streets_bn.txt", "general_bn.txt")


def read_labels(label_files: list[Path]) -> list[str]:
    labels = []
    for path in label_files:
        with open(path, encoding="utf-8") as f:
            labels += [line.rstrip("\n").split("\t", 1)[1] for line in f if "\t" in line]
    return labels


def count_chars(labels: list[str]) -> Counter:
    return Counter(ch for label in labels for ch in label if ch != " ")


def count_conjuncts(labels: list[str]) -> Counter:
    """A conjunct = consonant (+ ়) followed by one or more '্ + consonant (+ ়)'."""
    return Counter(c for label in labels for c in conjuncts(label))


def common_corpus_conjuncts(corpus_dir: Path, min_count: int = CORPUS_MIN) -> set[str]:
    counts: Counter = Counter()
    for name in CORPUS_FILES:
        path = corpus_dir / name
        if path.exists():
            with open(path, encoding="utf-8") as f:
                counts.update(c for line in f for c in conjuncts(line))
    return {c for c, n in counts.items() if n >= min_count}


def thresholds(n_lines: int, scaled: bool) -> tuple[int, int, int]:
    """(char, other char, conjunct) minimum counts."""
    f = min(1.0, n_lines / FULL_SET_LINES) if scaled else 1.0
    return (max(1, round(MIN_CHAR_COUNT * f)), max(1, round(MIN_OTHER_COUNT * f)),
            max(1, round(MIN_CONJUNCT_COUNT * f)))


def coverage_failures(labels: list[str], required_conjuncts: set[str],
                      scaled: bool = False) -> dict[str, list[tuple[str, int]]]:
    """Everything below its threshold, lowest count first, per group."""
    min_char, min_other, min_conj = thresholds(len(labels), scaled)
    chars, conj = count_chars(labels), count_conjuncts(labels)

    def low(items, counts, minimum):
        return sorted(((x, counts[x]) for x in items if counts[x] < minimum), key=lambda t: (t[1], t[0]))

    return {
        f"Bangla characters (min {min_char})": low(BANGLA_LABEL_CHARS, chars, min_char),
        f"other characters (min {min_other})": low(OTHER_LABEL_CHARS, chars, min_other),
        f"conjuncts (min {min_conj})": low(required_conjuncts, conj, min_conj),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("labels", nargs="+", type=Path, help="Unicode-order label files")
    parser.add_argument("--corpus", type=Path, default=REPO_ROOT / "data" / "corpora")
    parser.add_argument("--scaled", action="store_true", help="scale thresholds to the number of lines")
    parser.add_argument("--show", type=int, default=40, help="how many low items to print per group")
    args = parser.parse_args()

    if any(p.stem.endswith("_visual") for p in args.labels):
        sys.exit("Use the Unicode-order label files, not *_visual.txt")
    labels = read_labels(args.labels)
    required = common_corpus_conjuncts(args.corpus)
    if not required:
        sys.exit(f"No corpus found in {args.corpus} (run build_corpora first)")
    print(f"{len(labels):,} labels; {len(required)} required conjuncts"
          + (f"; thresholds scaled to {len(labels):,} / {FULL_SET_LINES:,} lines" if args.scaled else ""))

    failures = coverage_failures(labels, required, args.scaled)
    for group, low in failures.items():
        print(f"{group}: {'OK' if not low else f'{len(low)} too rare'}")
        if low:
            print("  " + ", ".join(f"{x} {n}" for x, n in low[:args.show])
                  + (" ..." if len(low) > args.show else ""))
    failed = any(failures.values())
    print("FAIL" if failed else "PASS")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
