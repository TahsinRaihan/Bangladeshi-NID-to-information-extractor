"""configs/*.yaml must match nid/fields.py (the single source of truth)."""

from pathlib import Path

import yaml

from nid.fields import CARD_CLASSES, FIELDS

REPO_ROOT = Path(__file__).resolve().parent.parent


def _names(path: Path) -> dict[int, str]:
    with open(path, encoding="utf-8") as f:
        return {int(k): v for k, v in yaml.safe_load(f)["names"].items()}


def test_field_classes_match():
    assert _names(REPO_ROOT / "configs" / "fields.yaml") == {f.class_id: f.name for f in FIELDS}


def test_card_classes_match():
    assert _names(REPO_ROOT / "configs" / "card_pose.yaml") == {i: c.value for i, c in enumerate(CARD_CLASSES)}


def test_field_ids_are_contiguous():
    assert [f.class_id for f in FIELDS] == list(range(len(FIELDS)))
