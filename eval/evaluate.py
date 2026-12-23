"""End-to-end evaluation (Execution Plan Step 7). Build this FIRST, before any model.

Inputs: predicted JSON per card + true labels. Reports, per field and broken down by
card type, side and phone model:
  - exact match %
  - CER (Bangla text)
  - review rate (cards with at least one flagged field)
  - false-confidence rate (wrong AND not flagged)  <- most important
  - card detection rate (card + side found correctly)
  - latency p50 / p95
Writes a markdown report to eval/reports/.
Final numbers come from the FROZEN real test set only.

Input files are JSON Lines (one card per line), matched by "id":

  --pred   {"id": "c001", "latency_s": 0.84, "result": <pipeline output JSON, Execution Plan Step 26>}
  --truth  {"id": "c001", "card_type": "old", "phone_model": "Galaxy A12",
            "detected": {"front": "old_front", "back": "old_back"},
            "fields": {"nid_no": "...", "name_bn": "...", "dob": "04 Oct 1988", ...}}

Truth fields use the names in nid/fields.py and the text exactly as printed. Both sides are put
in one canonical form per field before comparing (dates -> ISO, Bangla digits -> ASCII for
numbers, Bangla text -> normalize()), so "04 Oct 1988" and "1988-10-04" count as equal.

A field counts as FLAGGED (the user will check it) if it has its own flags or has no value.
A rejected card counts every truth field as missing + flagged.

  python -m eval.evaluate --pred preds.jsonl --truth truth.jsonl --out eval/reports/val_v1.md
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path

import numpy as np
from rapidfuzz.distance import Levenshtein

from nid.bangla_text import bn_to_ascii_digits, normalize
from nid.fields import FIELDS, FIELDS_BY_NAME, Reader

# pipeline output key (Step 26 JSON) -> our field name. address is a dict ("raw").
OUTPUT_KEYS = {
    "nid_number": "nid_no", "name_bn": "name_bn", "name_en": "name_en",
    "father_name": "father_bn", "mother_name": "mother_bn", "spouse_name": "spouse_bn",
    "date_of_birth": "dob", "blood_group": "blood_group", "birth_place": "birth_place",
    "issue_date": "issue_date", "address": "address_bn",
}
TEXT_FIELDS = [f.name for f in FIELDS if f.reader not in (Reader.IGNORE, Reader.BARCODE)]

# Launch targets (Execution Plan Step 7): field -> (min exact %, on unflagged only?, max CER %, max false-conf %)
TARGETS: dict[str, dict[str, float]] = {
    "nid_no": {"exact_unflagged": 99.5, "false_conf": 0.2},
    "dob": {"exact_unflagged": 99.0, "false_conf": 0.5},
    "name_en": {"exact": 97.0},
    "name_bn": {"exact": 90.0, "cer": 2.0},
    "father_bn": {"exact": 90.0, "cer": 2.0},
    "mother_bn": {"exact": 90.0, "cer": 2.0},
    "address_bn": {"cer": 5.0},
    "blood_group": {"exact": 95.0},
    "issue_date": {"exact": 95.0},
    "birth_place": {"exact": 95.0},
}
CARD_TARGETS = {"detection": 99.0, "review_rate": 25.0, "latency_p95": 1.5}

_MONTHS = {m: i + 1 for i, m in enumerate(
    ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"))}


# ---------------------------------------------------------------- comparing


def cer(prediction: str, truth: str) -> float:
    """Character error rate = edit distance / len(truth)."""
    if not truth:
        return 0.0 if not prediction else 1.0
    return Levenshtein.distance(prediction, truth) / len(truth)


def _iso_date(text: str) -> str | None:
    """'04 Oct 1988', '1988-10-04', '04/10/1988', '০৪/১০/১৯৮৮' -> '1988-10-04'. None if not a date."""
    t = bn_to_ascii_digits(text).strip()
    try:
        if m := re.fullmatch(r"(\d{1,2})\s*([A-Za-z]{3})[a-z]*\.?\s*(\d{4})", t):
            return date(int(m[3]), _MONTHS[m[2].lower()], int(m[1])).isoformat()
        if m := re.fullmatch(r"(\d{4})-(\d{1,2})-(\d{1,2})", t):
            return date(int(m[1]), int(m[2]), int(m[3])).isoformat()
        if m := re.fullmatch(r"(\d{1,2})[/\-.](\d{1,2})[/\-.](\d{4})", t):
            return date(int(m[3]), int(m[2]), int(m[1])).isoformat()
    except (KeyError, ValueError):
        return None
    return None


def canonical(name: str, text: str | None) -> str | None:
    """One comparable form per field. None stays None (= no value)."""
    if text is None:
        return None
    t = " ".join(str(text).split())
    if name == "nid_no":
        return bn_to_ascii_digits(t).replace(" ", "")
    if name in ("dob", "issue_date"):
        return _iso_date(t) or t
    if name == "blood_group":
        return t.replace(" ", "").upper()
    if name == "name_en":
        return t.upper()
    return normalize(t)


# ---------------------------------------------------------------- reading predictions


@dataclass
class FieldOutcome:
    name: str
    truth: str
    pred: str | None
    flagged: bool
    edits: int
    exact: bool
    groups: dict[str, str] = field(default_factory=dict)  # card_type, phone_model, side


def pred_fields(result: dict) -> dict[str, tuple[str | None, bool]]:
    """Pipeline JSON -> {field: (value, flagged)}. Missing / null fields are absent."""
    out = {}
    for key, name in OUTPUT_KEYS.items():
        item = result.get(key)
        if not item:
            continue
        value = item.get("raw") if name == "address_bn" else item.get("value")
        flagged = bool(item.get("flags")) or value is None
        out[name] = (value, flagged)
    return out


def _read_jsonl(path: str | Path) -> dict[str, dict]:
    rows = {}
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            row = json.loads(line)
            if "id" not in row:
                raise ValueError(f"{path}:{n}: no 'id'")
            rows[row["id"]] = row
    return rows


# ---------------------------------------------------------------- scoring


def _pct(a: float, b: float) -> float | None:
    return 100.0 * a / b if b else None


def summarize(outcomes: list[FieldOutcome]) -> dict:
    n = len(outcomes)
    unflagged = [o for o in outcomes if not o.flagged]
    chars = sum(len(o.truth) for o in outcomes)
    return {
        "n": n,
        "exact": _pct(sum(o.exact for o in outcomes), n),
        "exact_unflagged": _pct(sum(o.exact for o in unflagged), len(unflagged)),
        "cer": _pct(sum(o.edits for o in outcomes), chars),
        "flagged": _pct(n - len(unflagged), n),
        "false_conf": _pct(sum(not o.exact for o in unflagged), n),
    }


def check_targets(name: str, s: dict) -> bool | None:
    """True/False against the launch target, None if this field has no target."""
    target = TARGETS.get(name)
    if not target or not s["n"]:
        return None
    ok = True
    for metric, limit in target.items():
        value = s[metric]
        if value is None:
            continue
        ok &= value <= limit if metric in ("cer", "false_conf") else value >= limit
    return ok


def evaluate(predictions: list[dict], truths: list[dict]) -> dict:
    preds = {p["id"]: p for p in predictions}
    outcomes: list[FieldOutcome] = []
    cards = {"n": 0, "missing_pred": 0, "rejected": 0, "review": 0, "detected": 0, "latency": []}
    rejected_reasons: dict[str, int] = defaultdict(int)

    for truth in truths:
        cards["n"] += 1
        pred = preds.get(truth["id"])
        result = (pred or {}).get("result") or {"status": "rejected", "reason": "NO_PREDICTION"}
        if pred is None:
            cards["missing_pred"] += 1
        elif pred.get("latency_s") is not None:
            cards["latency"].append(float(pred["latency_s"]))
        rejected = result.get("status") != "ok"
        if rejected:
            cards["rejected"] += 1
            rejected_reasons[str(result.get("reason") or result.get("reject_reason"))] += 1

        # card + side found correctly
        want = truth.get("detected")
        got = result.get("detected")
        if want and got is not None:
            cards["detected"] += all(got.get(side) == cls for side, cls in want.items())
        else:
            cards["detected"] += (not rejected) and result.get("card_type") == truth.get("card_type")

        got_fields = {} if rejected else pred_fields(result)
        card_flagged = False
        for name, true_text in truth.get("fields", {}).items():
            if name not in TEXT_FIELDS or true_text in (None, ""):
                continue
            value, flagged = got_fields.get(name, (None, True))
            t, p = canonical(name, true_text), canonical(name, value)
            edits = Levenshtein.distance(p or "", t)
            outcomes.append(FieldOutcome(name, t, p, flagged, edits, p == t, {
                "card_type": str(truth.get("card_type")), "phone_model": str(truth.get("phone_model")),
                "side": FIELDS_BY_NAME[name].side.value}))
            card_flagged |= flagged
        cards["review"] += card_flagged or bool(result.get("needs_review")) or rejected

    per_field = {name: summarize([o for o in outcomes if o.name == name]) for name in TEXT_FIELDS}
    per_field = {k: v for k, v in per_field.items() if v["n"]}
    breakdowns = {}
    for group in ("card_type", "side", "phone_model"):
        values = sorted({o.groups[group] for o in outcomes})
        breakdowns[group] = {v: summarize([o for o in outcomes if o.groups[group] == v]) for v in values}
    lat = np.array(cards["latency"]) if cards["latency"] else None
    return {
        "fields": per_field,
        "all_fields": summarize(outcomes),
        "targets": {k: check_targets(k, v) for k, v in per_field.items()},
        "breakdowns": breakdowns,
        "cards": {
            "n": cards["n"],
            "missing_predictions": cards["missing_pred"],
            "rejected": _pct(cards["rejected"], cards["n"]),
            "rejected_reasons": dict(rejected_reasons),
            "review_rate": _pct(cards["review"], cards["n"]),
            "detection": _pct(cards["detected"], cards["n"]),
            "latency_p50": float(np.percentile(lat, 50)) if lat is not None else None,
            "latency_p95": float(np.percentile(lat, 95)) if lat is not None else None,
        },
        "worst": sorted((o for o in outcomes if not o.exact),
                        key=lambda o: (o.flagged, -o.edits / max(1, len(o.truth))))[:50],
    }


# ---------------------------------------------------------------- report


def _f(v: float | None, digits: int = 2) -> str:
    return "–" if v is None else f"{v:.{digits}f}"


def _mark(ok: bool | None) -> str:
    return "" if ok is None else ("✅" if ok else "❌")


def write_report(metrics: dict, out_path: str, title: str = "Evaluation report") -> None:
    c = metrics["cards"]
    lines = [f"# {title}", "",
             f"Generated {datetime.now():%Y-%m-%d %H:%M}. Values in %. "
             "False-conf = wrong AND not flagged, share of all fields of that kind (most important).", "",
             "## Cards", "",
             "| Cards | Detected (card+side) | Rejected | Review rate | Latency p50 s | Latency p95 s | No prediction |",
             "|---|---|---|---|---|---|---|",
             f"| {c['n']} | {_f(c['detection'])} {_mark(None if c['detection'] is None else c['detection'] >= CARD_TARGETS['detection'])}"
             f" | {_f(c['rejected'])} | {_f(c['review_rate'])} "
             f"{_mark(None if c['review_rate'] is None else c['review_rate'] <= CARD_TARGETS['review_rate'])}"
             f" | {_f(c['latency_p50'], 3)} | {_f(c['latency_p95'], 3)} "
             f"{_mark(None if c['latency_p95'] is None else c['latency_p95'] <= CARD_TARGETS['latency_p95'])}"
             f" | {c['missing_predictions']} |", ""]
    if c["rejected_reasons"]:
        lines += ["Rejected by reason: " + ", ".join(f"{k} {v}" for k, v in sorted(c["rejected_reasons"].items())), ""]

    header = ["| Field | n | Exact | Exact (unflagged) | CER | Flagged | False-conf | Target | Met |",
              "|---|---|---|---|---|---|---|---|---|"]
    lines += ["## Fields", ""] + header
    for name, s in metrics["fields"].items():
        target = ", ".join(f"{k} {'≤' if k in ('cer', 'false_conf') else '≥'} {v}" for k, v in TARGETS.get(name, {}).items())
        lines.append(f"| `{name}` | {s['n']} | {_f(s['exact'])} | {_f(s['exact_unflagged'])} | {_f(s['cer'])} | "
                     f"{_f(s['flagged'])} | {_f(s['false_conf'])} | {target} | {_mark(metrics['targets'].get(name))} |")
    a = metrics["all_fields"]
    lines.append(f"| **all** | {a['n']} | {_f(a['exact'])} | {_f(a['exact_unflagged'])} | {_f(a['cer'])} | "
                 f"{_f(a['flagged'])} | {_f(a['false_conf'])} | | |")

    for group, rows in metrics["breakdowns"].items():
        lines += ["", f"## By {group.replace('_', ' ')}", "",
                  "| Value | n | Exact | CER | Flagged | False-conf |", "|---|---|---|---|---|---|"]
        lines += [f"| {v} | {s['n']} | {_f(s['exact'])} | {_f(s['cer'])} | {_f(s['flagged'])} | {_f(s['false_conf'])} |"
                  for v, s in rows.items()]

    worst = [o for o in metrics["worst"] if not o.flagged][:20]
    lines += ["", "## Worst UNFLAGGED mistakes (false confidence)", ""]
    if worst:
        lines += ["| Field | Truth | Prediction | Edits |", "|---|---|---|---|"]
        lines += [f"| `{o.name}` | {o.truth} | {o.pred} | {o.edits} |" for o in worst]
    else:
        lines.append("None.")
    lines += ["", "*Contains label text: keep reports made from REAL data on the office machine.*"]

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pred", required=True)
    parser.add_argument("--truth", required=True)
    parser.add_argument("--out", default="eval/reports/report.md")
    parser.add_argument("--title", default="Evaluation report")
    args = parser.parse_args()
    metrics = evaluate(list(_read_jsonl(args.pred).values()), list(_read_jsonl(args.truth).values()))
    write_report(metrics, args.out, args.title)
    c = metrics["cards"]
    print(f"{c['n']} cards, review rate {_f(c['review_rate'])}%, "
          f"false-conf (all fields) {_f(metrics['all_fields']['false_conf'])}% -> {args.out}")


if __name__ == "__main__":
    main()
