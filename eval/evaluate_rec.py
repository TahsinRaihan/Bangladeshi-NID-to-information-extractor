"""Bangla recognizer evaluation on line crops (Bangla_OCR_Training_Plan.md Steps 13-17).

Our own scoring, independent of Paddle's training "acc":
  1. run the model on a label file (e.g. data/ocr/real/real_val.txt)
  2. prediction -> from_visual_order() (if used) -> normalize(); truth -> normalize()
  3. report CER, exact match, per text type (names / address / dates)
  4. separate score on lines containing ি ে ৈ ো ৌ
  5. top-30 character confusion table (feeds Stage 4)

Predictions come either from a file or from running an ONNX model through nid/ocr.py (needs the
Step 11 recognizer code). A prediction file is "path<TAB>text" per line, or PaddleOCR's
tools/infer_rec.py output ("path<TAB>text<TAB>score"); its paths may be the ones infer_rec was
given (e.g. ./data/ocr/synth/val_only/val_000001.jpg): they are matched to the label file by path
under --data-dir, else by file name. Lines with no prediction count as empty text (and are reported).
Label files must be in Unicode order (the normal *_val.txt, not *_visual.txt).

Targets (Bangla plan Part 5, REAL val) are checked per kind; give --meta so each line has its
field name (name_bn, father_bn, mother_bn, spouse_bn, address_bn, birth_place, issue_date).
Synthetic kinds "name" / "address" get the same targets, for reference only.

  python -m eval.evaluate_rec --labels data/ocr/real/real_val.txt --pred preds.txt [--visual-order]
  python -m eval.evaluate_rec --labels data/ocr/real/real_val.txt --model models/bn_rec_v1.onnx \\
      --dict models/bn_rec_v1/ben_dict.txt [--visual-order]
"""

from __future__ import annotations

import argparse
import re
from collections import Counter
from datetime import datetime
from pathlib import Path

from rapidfuzz.distance import Levenshtein

from nid.bangla_text import from_visual_order, normalize

VOWEL_SIGNS = "\u09bf\u09c7\u09c8\u09cb\u09cc"  # ি ে ৈ ো ৌ (drawn before / around the letter)
GAP = "∅"  # "nothing" in the confusion table (a missing or extra character)
_DATE = re.compile(r"[\d০-৯]{1,4}[/\-.][\d০-৯]{1,2}[/\-.][\d০-৯]{2,4}")
_ADDRESS_HINTS = ("ঠিকানা", "বাসা", "হোল্ডিং", "গ্রাম", "রাস্তা", "ডাকঘর", ",")

# Bangla_OCR_Training_Plan.md Part 5 targets on real val: kind -> {"cer": max %, "exact": min %}
_NAME_TARGET = {"cer": 2.0, "exact": 90.0}
REC_TARGETS: dict[str, dict[str, float]] = {
    **{k: _NAME_TARGET for k in ("name_bn", "father_bn", "mother_bn", "spouse_bn", "name")},
    "address_bn": {"cer": 5.0}, "address": {"cer": 5.0},
    "birth_place": {"exact": 95.0},
    "issue_date": {"exact": 98.0},
}


# ---------------------------------------------------------------- scoring


def confusion_table(pairs: list[tuple[str, str]], top: int = 30) -> list[tuple[str, str, int]]:
    """Most common (truth_char, predicted_char, count) substitutions/deletions/insertions.

    pairs: (truth, prediction). A deletion is (char, GAP), an insertion (GAP, char).
    """
    counts: Counter[tuple[str, str]] = Counter()
    for truth, pred in pairs:
        for op in Levenshtein.editops(truth, pred):
            if op.tag == "replace":
                counts[(truth[op.src_pos], pred[op.dest_pos])] += 1
            elif op.tag == "delete":
                counts[(truth[op.src_pos], GAP)] += 1
            else:
                counts[(GAP, pred[op.dest_pos])] += 1
    return [(t, p, n) for (t, p), n in counts.most_common(top)]


def guess_kind(text: str) -> str:
    """name | address | date, from the text itself (used when there is no .meta.tsv)."""
    if _DATE.search(text):
        return "date"
    if any(h in text for h in _ADDRESS_HINTS):
        return "address"
    return "name"


def score(pairs: list[tuple[str, str]]) -> dict:
    n = len(pairs)
    chars = sum(len(t) for t, _ in pairs)
    return {
        "n": n,
        "exact": 100.0 * sum(t == p for t, p in pairs) / n if n else None,
        "cer": 100.0 * sum(Levenshtein.distance(p, t) for t, p in pairs) / chars if chars else None,
    }


def check_target(kind: str, s: dict) -> str | None:
    """'pass' / 'FAIL' against REC_TARGETS, None if the kind has no target or no lines."""
    t = REC_TARGETS.get(kind)
    if not t or not s["n"]:
        return None
    ok = all(s["cer"] <= v if k == "cer" else s["exact"] >= v for k, v in t.items())
    return "pass" if ok else "FAIL"


def target_text(kind: str) -> str:
    t = REC_TARGETS.get(kind, {})
    return ", ".join(f"CER ≤ {v:g}" if k == "cer" else f"exact ≥ {v:g}" for k, v in t.items()) or "–"


def evaluate_pairs(pairs: list[tuple[str, str]], kinds: list[str] | None = None, top: int = 30) -> dict:
    """pairs: (truth, prediction), both already normalized."""
    kinds = kinds or [guess_kind(t) for t, _ in pairs]
    by_kind = {k: score([p for p, kk in zip(pairs, kinds) if kk == k]) for k in sorted(set(kinds))}
    vowel = [p for p in pairs if any(v in p[0] for v in VOWEL_SIGNS)]
    return {"all": score(pairs), "by_kind": by_kind, "vowel_sign_lines": score(vowel),
            "targets": {k: check_target(k, s) for k, s in by_kind.items()},
            "confusions": confusion_table(pairs, top),
            "worst": sorted((p for p in pairs if p[0] != p[1]),
                            key=lambda p: -Levenshtein.distance(p[1], p[0]) / max(1, len(p[0])))[:30]}


# ---------------------------------------------------------------- reading


def read_label_file(path: str | Path) -> dict[str, str]:
    """'path<TAB>text' lines -> {path: text}."""
    out = {}
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        if "\t" not in line:
            raise ValueError(f"{path}:{n}: no TAB between path and text")
        img, text = line.split("\t", 1)
        out[img] = text
    return out


def read_pred_file(path: str | Path) -> dict[str, str]:
    """'path<TAB>text' or infer_rec's 'path<TAB>text<TAB>score' -> {path: text}."""
    out = {}
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split("\t")
        if len(parts) < 2:
            raise ValueError(f"{path}:{n}: no TAB between path and text")
        if len(parts) >= 3:
            try:
                float(parts[-1])
                parts = parts[:-1]  # drop infer_rec's score
            except ValueError:
                pass
        out[parts[0]] = "\t".join(parts[1:])
    return out


def align_paths(labels: dict[str, str], preds: dict[str, str], data_dir: str | Path) -> dict[str, str]:
    """Re-key predictions with the label file's paths (relative to data_dir, else unique file name)."""
    if all(p in labels for p in preds):
        return preds
    root = Path(data_dir).resolve()
    names = Counter(Path(p).name for p in labels)
    by_name = {Path(p).name: p for p in labels}
    out = {}
    for p, text in preds.items():
        q = Path(p.replace("\\", "/"))
        try:
            rel = q.resolve().relative_to(root).as_posix()
        except ValueError:
            rel = None
        if p in labels:
            out[p] = text
        elif rel in labels:
            out[rel] = text
        elif names.get(q.name) == 1:
            out[by_name[q.name]] = text
    return out


def read_kinds(meta_path: str | Path) -> dict[str, str]:
    """generate_ocr_strips .meta.tsv -> {path: kind}."""
    rows = Path(meta_path).read_text(encoding="utf-8").splitlines()
    header = rows[0].split("\t")
    i_path, i_kind = header.index("path"), header.index("kind")
    return {r.split("\t")[i_path]: r.split("\t")[i_kind] for r in rows[1:] if r.strip()}


def make_pairs(labels: dict[str, str], preds: dict[str, str], visual_order: bool) -> tuple[list, list[str]]:
    """Normalize both sides; a missing prediction counts as empty text. Returns (pairs, paths)."""
    pairs, paths = [], []
    for img, truth in labels.items():
        pred = preds.get(img, "")
        if visual_order:
            pred = from_visual_order(pred)
        pairs.append((normalize(truth), normalize(pred)))
        paths.append(img)
    return pairs, paths


def predict_with_model(labels: dict[str, str], data_dir: Path, model: str, dict_path: str,
                       visual_order: bool, batch: int = 32) -> dict[str, str]:
    """Run the ONNX recognizer (nid/ocr.py, Step 11). Its output is already in Unicode order."""
    import cv2

    from nid.ocr import BanglaRecognizer

    rec = BanglaRecognizer(model, dict_path, visual_order_labels=visual_order)
    paths = list(labels)
    out = {}
    for i in range(0, len(paths), batch):
        chunk = paths[i:i + batch]
        crops = [cv2.imread(str(data_dir / p)) for p in chunk]
        for p, r in zip(chunk, rec.recognize(crops)):
            out[p] = r.text
    return out


# ---------------------------------------------------------------- report


def _f(v: float | None) -> str:
    return "–" if v is None else f"{v:.2f}"


def write_report(m: dict, out_path: str | Path, title: str) -> None:
    lines = [f"# {title}", "", f"Generated {datetime.now():%Y-%m-%d %H:%M}. Values in %.", "",
             "Targets are for REAL val (Bangla plan Part 5); on synthetic lines they are for reference.", "",
             "| Lines | n | Exact | CER | Target | Result |", "|---|---|---|---|---|---|",
             f"| **all** | {m['all']['n']} | {_f(m['all']['exact'])} | {_f(m['all']['cer'])} | | |"]
    lines += [f"| {k} | {s['n']} | {_f(s['exact'])} | {_f(s['cer'])} | {target_text(k)} | "
              f"{m['targets'].get(k) or '–'} |" for k, s in m["by_kind"].items()]
    v = m["vowel_sign_lines"]
    lines += [f"| with ি ে ৈ ো ৌ | {v['n']} | {_f(v['exact'])} | {_f(v['cer'])} | | |", "",
              f"## Top {len(m['confusions'])} confusions (truth → read as)", "",
              f"{GAP} = nothing (a missing or an extra character).", "",
              "| Truth | Read as | Count |", "|---|---|---|"]
    lines += [f"| {t} (U+{ord(t):04X}) | {p}{'' if p == GAP else f' (U+{ord(p):04X})'} | {n} |"
              if t != GAP else f"| {t} | {p} (U+{ord(p):04X}) | {n} |" for t, p, n in m["confusions"]]
    lines += ["", "## Worst lines", "", "| Truth | Prediction |", "|---|---|"]
    lines += [f"| {t} | {p} |" for t, p in m["worst"]]
    lines += ["", "*Contains label text: keep reports made from REAL data on the office machine.*"]
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--labels", required=True, help="Unicode-order label file (path<TAB>text)")
    parser.add_argument("--pred", help="predictions file (path<TAB>text, or infer_rec output); or use --model")
    parser.add_argument("--model", help="ONNX recognizer (runs nid/ocr.py)")
    parser.add_argument("--dict", help="with --model: the dictionary exported WITH that model "
                                       "(models/bn_rec_v1/ben_dict.txt)")
    parser.add_argument("--data-dir", default="data/ocr", help="label paths are relative to this")
    parser.add_argument("--meta", help="optional .meta.tsv with the text kind per line")
    parser.add_argument("--visual-order", action="store_true", help="model was trained on visual-order labels")
    parser.add_argument("--top", type=int, default=30)
    parser.add_argument("--out", default="eval/reports/bn_rec_eval.md")
    args = parser.parse_args()
    if bool(args.pred) == bool(args.model):
        parser.error("give exactly one of --pred or --model")
    if args.model and not args.dict:
        parser.error("--model needs --dict (the dictionary exported with the model)")

    labels = read_label_file(args.labels)
    if args.pred:
        preds, visual = align_paths(labels, read_pred_file(args.pred), args.data_dir), args.visual_order
    else:  # the recognizer already turns visual order back into Unicode order
        preds, visual = predict_with_model(labels, Path(args.data_dir), args.model, args.dict, args.visual_order), False
    missing = sum(p not in preds for p in labels)
    if missing:
        print(f"WARNING: {missing} of {len(labels)} lines have no prediction (scored as empty text)")
    pairs, paths = make_pairs(labels, preds, visual)
    kinds = None
    if args.meta:
        meta = read_kinds(args.meta)
        kinds = [meta.get(p) or guess_kind(t) for p, (t, _) in zip(paths, pairs)]
    m = evaluate_pairs(pairs, kinds, args.top)
    write_report(m, args.out, f"Bangla recognizer: {Path(args.labels).name}")
    print(f"{m['all']['n']} lines, exact {_f(m['all']['exact'])}%, CER {_f(m['all']['cer'])}% -> {args.out}")
    for k, r in m["targets"].items():
        if r:
            print(f"  {k}: {r} ({target_text(k)})")


if __name__ == "__main__":
    main()
