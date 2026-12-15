"""Tests for the seeded sample of unmarked crossings (scripts/crowd/where_sample.py)."""

import csv
import hashlib
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "crowd"))

import where_sample as ws  # noqa: E402


def rows(counts):
    out = []
    for country, n in counts.items():
        for i in range(n):
            out.append({"machine": "spike", "run": f"{country.lower()}_16bit", "video_key": f"v{i % 3}",
                        "person_id": str(i), "country": country, "jaywalking_label": "JAYWALKING"})
    return out


def test_cap_weights_and_small_countries_kept_whole():
    sample = ws.draw_sample(rows({"A": 100, "B": 12, "C": 30}), seed=1, cap=30)
    by = {c: [r for r in sample if r["country"] == c] for c in "ABC"}
    assert [len(by[c]) for c in "ABC"] == [30, 12, 30]
    assert by["A"][0]["weight"] == pytest.approx(100 / 30) and by["B"][0]["weight"] == 1.0
    assert len({r["crossing_id"] for r in sample}) == len(sample)


def test_deterministic_and_seed_dependent():
    data = rows({"A": 200, "B": 50})
    first = [r["crossing_id"] for r in ws.draw_sample(data, seed=20261210)]
    again = [r["crossing_id"] for r in ws.draw_sample(list(reversed(data)), seed=20261210)]
    other = [r["crossing_id"] for r in ws.draw_sample(data, seed=7)]
    assert first == again and first != other


def test_small_country_does_not_advance_the_generator():
    with_small = ws.draw_sample(rows({"A": 5, "B": 80}), seed=3)
    without = ws.draw_sample(rows({"B": 80}), seed=3)
    assert [r["crossing_id"] for r in with_small if r["country"] == "B"] == [r["crossing_id"] for r in without]


def test_pilot_outside_sample_and_pictured():
    data = rows({"A": 100})
    sample = ws.draw_sample(data, seed=1, cap=30)
    ids = {r["crossing_id"] for r in sample}
    pictured = {ws.crossing_id(r) for r in data[::2]}
    pilot = ws.draw_pilot(data, ids, pictured, seed=2, size=10)
    assert len(pilot) == 10
    assert all(r["crossing_id"] not in ids and r["crossing_id"] in pictured for r in pilot)


def test_frame_checks(tmp_path):
    path = tmp_path / "crossings.csv"
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows({"A": 1})[0]))
        writer.writeheader()
        writer.writerows(rows({"A": 4}))
    prefix = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    assert len(ws.unmarked_rows(path, prefix, 4)) == 4
    with pytest.raises(SystemExit):
        ws.unmarked_rows(path, "0" * 16, 4)
    with pytest.raises(SystemExit):
        ws.unmarked_rows(path, prefix, 5)


def test_local_pictures_in_frame_order(tmp_path):
    folder = tmp_path / "spike" / "x_16bit" / "evidence" / "seg1" / "person_7_transition_100_120"
    folder.mkdir(parents=True)
    for f in (110, 90, 100):
        (folder / f"frame_{f:06d}_context.jpg").write_bytes(b"")
    (folder / "frame_000100_road.jpg").write_bytes(b"")
    found = ws.local_pictures(tmp_path, ("spike",))
    assert [p.name[:12] for p in found["spike/x_16bit/seg1/7"]] == ["frame_000090", "frame_000100", "frame_000110"]


def test_jaad_split_halves():
    split = ws.jaad_split(346, seed=20261210)
    assert len(split) == 346 and sum(r["half"] == "development" for r in split) == 173
    assert split == ws.jaad_split(346, seed=20261210) and split != ws.jaad_split(346, seed=1)
