"""The robustness variant with both timing faults left out, the movement bound under the final rules, and the
unrounded copy of the measurement checks."""

import csv
import json
import math
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "crowd"))

import movement_bounds as mb  # noqa: E402
import timing_robustness as tr  # noqa: E402

CROWD = Path(__file__).resolve().parents[1] / "scripts" / "crowd"


def _write(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as h:
        w = csv.DictWriter(h, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def test_expand_by_video():
    counted = {"crowd_abcdefghijk_s000000_e000100", "crowd_abcdefghijk_s000200_e000300",
               "crowd_zzzzzzzzzzz_s000000_e000100"}
    got = tr.expand_by_video({"crowd_abcdefghijk_s000000_e000100"}, counted)
    assert got == {"crowd_abcdefghijk_s000000_e000100", "crowd_abcdefghijk_s000200_e000300"}


def test_variant_rules_union_and_no_corrected_labels(tmp_path):
    a, b, c = (f"crowd_{x * 11}_s000000_e000100" for x in "abc")
    _write(tmp_path / "corr.csv", ["video_key", "person_id", "label", "answer", "context", "old_label", "source"],
           [{"video_key": k, "person_id": 1, "label": "COMPLIANT", "answer": "YES", "context": "",
             "old_label": "JAYWALKING", "source": "s"} for k in (a, b, c)])
    _write(tmp_path / "left.csv", ["video_key", "reason", "date"], [{"video_key": c, "reason": "old", "date": "d"}])
    rules = {"in_force": False, "summaries": str(tmp_path), "corrected_labels": str(tmp_path / "corr.csv"),
             "left_out_timing": str(tmp_path / "left.csv")}
    (tmp_path / "rules.json").write_text(json.dumps(rules), encoding="utf-8")
    path = tr.variant_rules(tmp_path / "rules.json", {a: tr.FAULT_A, b: tr.FAULT_B}, tmp_path / "v")
    out = json.loads(path.read_text(encoding="utf-8"))
    assert out["in_force"] is True
    kept = list(csv.DictReader(open(out["corrected_labels"], encoding="utf-8")))
    assert [r["video_key"] for r in kept] == [c]
    left = {r["video_key"]: r["reason"] for r in csv.DictReader(open(out["left_out_timing"], encoding="utf-8"))}
    assert left == {c: "old", a: tr.FAULT_A, b: tr.FAULT_B}


def test_share_range_added():
    # 3 of 10; remove up to 2, add up to 4
    lo, hi, _, _ = mb.share_range_added(3, 10, 2, 4)
    assert math.isclose(lo, 1 / 12) and math.isclose(hi, 7 / 12)
    # nothing removed or added: the share itself
    lo, hi, _, _ = mb.share_range_added(3, 10, 0, 0)
    assert lo == hi == 0.3
    # equals share_range when nothing is added
    assert mb.share_range_added(3, 10, 2, 0) == mb.share_range(3, 10, 2)


def test_median_and_mean_added():
    h = {"n": 4, "sum": 6.0, "counts": [1, 1, 1, 1]}
    lo, hi = mb.median_range_added(h, 0.0, 1.0, 0, 0)
    assert lo == hi == 2.0
    lo, hi = mb.median_range_added(h, 0.0, 1.0, 1, 2)
    assert lo < 2.0 < hi
    assert mb.mean_range_added(h, 0.0, 1.0, 1, 0) == mb.mean_range(h, 0.0, 1.0, 1)
    lo, hi = mb.mean_range_added(h, 0.0, 1.0, 1, 2)
    assert hi == math.inf and lo <= mb.mean_range(h, 0.0, 1.0, 1)[0]


def test_measurement_checks_rounds_only_through_keep():
    text = (CROWD / "measurement_checks.py").read_text(encoding="utf-8")
    bare = [m.start() for m in re.finditer(r"(?<![.\w])round\(", text)]
    assert len(bare) == 1 and "int(round(k))" in text  # the integer frame rates of fps_counts only
    assert "write_json(arguments.full_precision_dir" in text
