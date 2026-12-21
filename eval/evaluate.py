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
"""

from __future__ import annotations

import argparse


def cer(prediction: str, truth: str) -> float:
    """Character error rate = edit distance / len(truth)."""
    raise NotImplementedError("Execution Plan Step 7")


def evaluate(predictions: list[dict], truths: list[dict]) -> dict:
    raise NotImplementedError("Execution Plan Step 7")


def write_report(metrics: dict, out_path: str) -> None:
    raise NotImplementedError("Execution Plan Step 7")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pred", required=True)
    parser.add_argument("--truth", required=True)
    parser.add_argument("--out", default="eval/reports/report.md")
    parser.parse_args()
    raise NotImplementedError("Execution Plan Step 7")


if __name__ == "__main__":
    main()
