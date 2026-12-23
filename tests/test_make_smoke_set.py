"""Tests for data_gen/make_smoke_set.py with a tiny made-up synth folder."""

import pytest

from data_gen.make_smoke_set import make_smoke_set, pick_indices


def _fake_synth(tmp_path, n=12):
    synth = tmp_path / "synth"
    (synth / "images").mkdir(parents=True)
    kinds = ["name", "address", "short"]
    lab, vis, meta = [], [], ["path\tkind\tfont\tsize\tlevel\teffects"]
    for i in range(n):
        p = f"synth/images/pilot_{i:06d}.jpg"
        (tmp_path / p).write_bytes(b"x")
        lab.append(f"{p}\tকি {i}")
        vis.append(f"{p}\tিক {i}")
        meta.append(f"{p}\t{kinds[i % 3]}\tFont\t30\tclean\t")
    for name, rows in [("synth_pilot.txt", lab), ("synth_pilot_visual.txt", vis), ("synth_pilot.meta.tsv", meta)]:
        (synth / name).write_text("\n".join(rows) + "\n", encoding="utf-8")
    return synth


def test_pick_covers_every_kind_and_is_repeatable():
    kinds = ["a"] * 50 + ["b"] * 3 + ["c"] * 2
    idx = pick_indices(kinds, 9)
    assert len(idx) == len(set(idx)) == 9
    assert {kinds[i] for i in idx} == {"a", "b", "c"}
    assert idx == pick_indices(kinds, 9)


def test_same_lines_in_both_files(tmp_path):
    synth = _fake_synth(tmp_path)
    out_u, out_v = make_smoke_set(synth, count=6)
    u = out_u.read_text(encoding="utf-8").splitlines()
    v = out_v.read_text(encoding="utf-8").splitlines()
    assert len(u) == len(v) == 6
    assert [x.split("\t")[0] for x in u] == [x.split("\t")[0] for x in v]
    assert all(x.split("\t")[1].startswith("কি") for x in u)
    assert all(x.split("\t")[1].startswith("িক") for x in v)


def test_missing_image_is_an_error(tmp_path):
    synth = _fake_synth(tmp_path)
    for img in (synth / "images").iterdir():
        img.unlink()
    with pytest.raises(FileNotFoundError):
        make_smoke_set(synth, count=3)


def test_mismatched_files_are_an_error(tmp_path):
    synth = _fake_synth(tmp_path)
    (synth / "synth_pilot_visual.txt").write_text("synth/images/other.jpg\tx\n", encoding="utf-8")
    with pytest.raises(ValueError, match="line counts"):
        make_smoke_set(synth, count=3)
