"""Pick a small "smoke" set from the existing pilot lines (Bangla plan Stage 0).

The smoke training must memorize these lines (acc >= 95%). It only proves that data loading,
dictionary, config and checkpoints work. No new images are made: we pick lines that exist.

Picks the SAME lines from the Unicode-order and the visual-order label files, spread over the
text kinds in the .meta.tsv (names, addresses, short fields, ...), with a fixed seed.

  python -m data_gen.make_smoke_set            # 200 lines -> data/ocr/synth/smoke.txt + smoke_visual.txt
"""

from __future__ import annotations

import argparse
import random
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SYNTH_DIR = REPO_ROOT / "data" / "ocr" / "synth"
SEED = 20261223


def read_lines(path: Path) -> list[str]:
    return path.read_text(encoding="utf-8").splitlines()


def pick_indices(kinds: list[str], count: int, seed: int = SEED) -> list[int]:
    """Pick `count` line numbers, round-robin over kinds so every kind is in the set. Sorted."""
    by_kind: dict[str, list[int]] = defaultdict(list)
    for i, kind in enumerate(kinds):
        by_kind[kind].append(i)
    rng = random.Random(seed)
    for idx in by_kind.values():
        rng.shuffle(idx)
    picked: list[int] = []
    queues = [by_kind[k] for k in sorted(by_kind)]
    while len(picked) < count and any(queues):
        for q in queues:
            if q and len(picked) < count:
                picked.append(q.pop())
    return sorted(picked)


def make_smoke_set(synth_dir: Path, source: str = "synth_pilot", count: int = 200,
                   out_name: str = "smoke") -> tuple[Path, Path]:
    labels = read_lines(synth_dir / f"{source}.txt")
    visual = read_lines(synth_dir / f"{source}_visual.txt")
    meta = read_lines(synth_dir / f"{source}.meta.tsv")[1:]  # skip header
    if not (len(labels) == len(visual) == len(meta)):
        raise ValueError(f"line counts differ: {len(labels)} / {len(visual)} / {len(meta)}")
    if count > len(labels):
        raise ValueError(f"asked for {count} lines, only {len(labels)} exist")

    kinds = []
    for i, (lab, vis, row) in enumerate(zip(labels, visual, meta)):
        path = lab.split("\t", 1)[0]
        if vis.split("\t", 1)[0] != path or row.split("\t", 1)[0] != path:
            raise ValueError(f"line {i + 1}: image paths differ between the three files")
        kinds.append(row.split("\t")[1])

    idx = pick_indices(kinds, count)
    data_dir = synth_dir.parent  # label paths are relative to data/ocr/
    for i in idx:
        if not (data_dir / labels[i].split("\t", 1)[0]).is_file():
            raise FileNotFoundError(data_dir / labels[i].split("\t", 1)[0])

    out_u = synth_dir / f"{out_name}.txt"
    out_v = synth_dir / f"{out_name}_visual.txt"
    out_u.write_text("".join(labels[i] + "\n" for i in idx), encoding="utf-8", newline="\n")
    out_v.write_text("".join(visual[i] + "\n" for i in idx), encoding="utf-8", newline="\n")
    return out_u, out_v


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--synth-dir", type=Path, default=SYNTH_DIR)
    parser.add_argument("--source", default="synth_pilot")
    parser.add_argument("--count", type=int, default=200)
    args = parser.parse_args()
    for out in make_smoke_set(args.synth_dir, args.source, args.count):
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
