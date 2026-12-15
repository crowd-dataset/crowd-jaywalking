"""Tests for the where-people-cross request (spike/where_prompt.py) and the picture inventory (where_pictures.py).

The prompt tests need vlm-street-audit on the path (PYTHONPATH=<vlm-street-audit>/src) and are skipped without it.
"""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "spike"))
sys.path.insert(0, str(ROOT / "scripts" / "crowd"))

import where_pictures as wp  # noqa: E402

vlm = pytest.importorskip("vlm_street_audit.vlm")
import where_prompt as w  # noqa: E402


def test_road_items_are_the_audits():
    road = w.road_schema()["properties"]
    assert road["road_type"] == {"enum": vlm.ROAD_TYPES}
    assert road["zebra_crossing_visible"] == {"type": "boolean"}
    assert road["number_of_lanes"]["enum"] == vlm.ROAD_ITEMS["number_of_lanes"][1]
    assert list(road) == ["road_type", "zebra_crossing_visible", "traffic_signal_visible", "number_of_lanes",
                          "median", "pedestrian_fencing"]
    lines = w.scene_lines().splitlines()
    assert len(lines) == 3 and all(line in vlm._SCENE for line in lines)


def test_wordings_differ_only_in_order():
    schemas = {k: w.schema(k) for k in w.WORDINGS}
    assert schemas["plain"]["required"] == ["road", "person"]
    assert schemas["person_first"]["required"] == ["person", "road"]
    assert schemas["evidence_first"]["properties"]["person"]["required"][0] == "evidence"
    assert schemas["plain"]["properties"]["person"]["required"][-1] == "evidence"
    canon = {k: json.dumps(v["properties"], sort_keys=True) for k, v in schemas.items()}
    assert canon["plain"] == canon["person_first"]  # same items and categories, only the order differs
    for k in w.WORDINGS:
        person = schemas[k]["properties"]["person"]["properties"]
        assert person["junction"]["enum"] == ["at_junction", "between_junctions", "cannot_tell", "not_applicable"]
        assert person["lanes_crossed"]["enum"] == ["1", "2", "3", "4_or_more", "cannot_tell", "not_applicable"]
        assert person["crossed"]["enum"] == ["car_road", "side_road", "not_a_road", "cannot_tell"]


def test_prompt_text_names_every_category():
    for k in w.WORDINGS:
        text = w.prompt_text(k, 6)
        assert "these 6 images" in text and "{" not in text
        for option in w.CROSSED + w.JUNCTION + w.LANES_CROSSED:
            assert option in text
        assert "10 m" in text
    assert len({w.prompt_version(k) for k in w.WORDINGS}) == 3


def test_listing_and_locate(tmp_path):
    listing = tmp_path / "l.txt"
    listing.write_text("r1/evidence/v1/person_5_transition_1_9 6\nr1/evidence/v1/person_-1_transition_1_9 6\n")
    found = wp.read_listing(listing, "spike")
    assert found == {"spike/r1/v1/5": 6, "spike/r1/v1/-1": 6}
    sample = [{"crossing_id": c, "machine": "spike", "run": "r1", "country": "X", "wb_income_group": "g"}
              for c in ("spike/r1/v1/5", "spike/r1/v1/6", "spike/r1/v1/7")]
    rows = wp.locate(sample, {"spike/r1/v1/7": 5}, {"spike": found})
    assert [r["source"] for r in rows] == ["on_spike", "missing", "laptop"]
