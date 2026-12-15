"""Tests of the re-timing estimates: segment counts from labels, intervals, and the restored video ids."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "crowd"))

from retime_estimates import LEFT_OUT, PORTUGAL, new_counts, segment_counts, wilson  # noqa: E402


def test_segment_counts_as_the_summaries_count():
    labels = ["REJECTED", "JAYWALKING", "COMPLIANT", "COMPLIANT", "UNCERTAIN"]
    contexts = [None, {"marked_crosswalk": "NO"}, {"marked_crosswalk": "YES", "traffic_light": "NO"},
                {"marked_crosswalk": "NO", "permissive_pedestrian_signal": "YES", "authorised_crossing_sign": "YES"},
                {}]
    row = segment_counts(labels, contexts)
    assert row == {"detected": 5, "rejected": 1, "compliant": 2, "jaywalking": 1, "uncertain": 1, "zebra": 1,
                   "light": 1, "sign": 1}


def test_wilson():
    low, high = wilson(1, 299)
    assert low == pytest.approx(0.0006, abs=1e-4) and high == pytest.approx(0.0187, abs=1e-4)
    assert wilson(0, 0) == [None, None]


def test_left_out_list():
    assert len(LEFT_OUT) == 8 and len(PORTUGAL) == 3


def test_restore_ids():
    pd = pytest.importorskip("pandas")
    import box_lead
    from box_lead_v2 import restore_ids
    cuts = {"_abcdefghij": [(0.0, 30.0, 120.0, "_abcdefghij_0_30.csv")]}
    seg = pd.DataFrame([{"video_key": "crowd_abcdefghij_s000120_e000300", "video_id": "abcdefghij", "start": 120,
                         "r": 30.0, "is_part": False, "source_file": "", "s0": None, "name_rate": None,
                         "lead_frames": None, "lead_seconds": None, "lead_class": "0", "read_part_file": None,
                         "file_read": "_abcdefghij_120_30.csv"}])
    out = restore_ids(seg, cuts)
    assert out.at[0, "video_id"] == "_abcdefghij" and bool(out.at[0, "is_part"])
    assert out.at[0, "lead_frames"] == box_lead.lead_frames(120, 0.0, 30.0, 30.0)


def _write(path, header, rows):
    path.write_text("\n".join([",".join(header)] + [",".join(r) for r in rows]) + "\n", encoding="utf-8")


def test_not_judged_again_counts_as_uncertain(tmp_path):
    from types import SimpleNamespace
    _write(tmp_path / "candidates_new.csv", ["video_key", "person_id", "role", "new_label", "new_context"],
           [["k1", "1", "scope", "REJECTED", "null"], ["k1", "2", "scope", "JAYWALKING", "null"],
            ["k2", "5", "control", "REJECTED", "null"]])
    _write(tmp_path / "list.csv", ["video_key", "person_id", "role", "reason"], [["k1", "3", "scope", "no pictures"]])
    args = SimpleNamespace(output_dir=tmp_path, not_judged=tmp_path / "list.csv")
    assert new_counts(args)["k1"] == {"detected": 3, "rejected": 1, "compliant": 0, "jaywalking": 1, "uncertain": 1,
                                      "zebra": 0, "light": 0, "sign": 0}
    _write(tmp_path / "list.csv", ["video_key", "person_id", "role", "reason"], [["k1", "2", "scope", "no pictures"]])
    with pytest.raises(SystemExit):
        new_counts(args)
