"""Every script in scripts/crowd reads the run summaries, the audit windows and the results pickle through
scripts/crowd/exclusions.py (load_summary, read_windows or drop_excluded, load_results), so that the exclusions and the
rules of the final data apply everywhere; and with the rules not in force the loaders return the data as written."""

import json
import os
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "crowd"))

import exclusions  # noqa: E402

# Scripts allowed to read the files themselves, with the reason. Everything else must use the module.
ALLOWED = {
    "exclusions.py": "the module itself",
    "final_data.py": "audit of the rules: builds their result from the data as written",
    "counted_runs.py": "reads only the names of a summary's runs (failed_by_run), no segment",
    "rebuild_missing_rows.py": "rebuilds missing rows of the per-person table: input of the module, not an analysis",
    "summarise_runs.py": "writes the run summaries",
    "sample_audit_windows.py": "drew the audit windows (kept as drawn)",
    "make_validation_sample.py": "drew the hand-check sample (kept as drawn)",
    "measurement_checks.py": "reads the stage-1 run report (summary.json of a run), not the run summaries",
    "movement_bounds.py": "needs the excluded segments' counts as written, to take them out of the histograms",
    "crowd_analysis.py": "the pipeline's own run analysis (details files of a run), not the counted data",
    "box_lead.py": "exploratory what-if on copies of the summaries",
    "box_file_whatif.py": "exploratory what-if on copies of the summaries",
    "box_file_changes.py": "exploratory comparison of box-file versions",
    "speed_duplicates.py": "exploratory record of altered playback speed and duplicates",
    "retime_estimates.py": "exploratory what-if of the timing correction on copies of the summaries",
    "frame_pairing_check.py": "exploratory check of frame pairing",
    "where_sample_frame.py": "counts what the rules take out of the where sample: needs the sample as drawn",
    "run_counts.py": "counts the run as written: planned, finished, failed and withdrawn segments",
    "law_second_copy.py": "compares the two copies of a segment in the run outputs as written (input of the rules)",
}

PATTERNS = {
    "pickle": re.compile(r"read_pickle\(|pickle\.loads?\("),
    "windows": re.compile(r"read_csv\([^)]*window"),
    "summary": re.compile(r"json\.loads?\(.*(summar|\[\"segments\"\])|\[\"segments\"\].*json\.loads?\("),
    "where sample": re.compile(r"read_csv\([^)]*(\.sample\b|16_where/sample)"),
}


def offenders() -> list[str]:
    out = []
    for path in sorted((ROOT / "scripts" / "crowd").glob("*.py")):
        if path.name in ALLOWED:
            continue
        lines = path.read_text(encoding="utf-8").splitlines()
        for i, line in enumerate(lines, 1):
            near = " ".join(lines[i - 1:i + 2])  # a summary read whose segments are taken on the next lines
            for kind, pattern in PATTERNS.items():
                hit = pattern.search(line) or (kind == "summary" and re.search(r"json\.loads?\(", line)
                                               and '["segments"]' in near)
                if kind == "where sample" and "where_sample(" in " ".join(lines[i - 1:i + 3]):
                    continue
                if hit and "read_windows(" not in line and "drop_excluded(" not in line:
                    out.append(f"{path.name}:{i} reads the {kind} file without scripts/crowd/exclusions.py")
    return out


def test_every_script_reads_through_the_module():
    found = offenders()
    assert not found, "\n".join(found)


def test_allowed_scripts_exist():
    missing = [n for n in ALLOWED if not (ROOT / "scripts" / "crowd" / n).is_file()]
    assert not missing, missing


def test_loaders_unchanged_with_rules_off(tmp_path, monkeypatch):
    monkeypatch.setenv(exclusions.ENV, "off")
    monkeypatch.setattr(exclusions, "_STATE", None)
    assert exclusions.rules_file() is None and exclusions.state() is None
    summary = {"segments": [{"video_key": "crowd_AAAAAAAAAAA_s000000_e000010", "jaywalking": 1}]}
    (tmp_path / "summary_x.json").write_text(json.dumps(summary))
    loaded = exclusions.load_summary(tmp_path / "summary_x.json")
    assert loaded["segments"] == summary["segments"] and "final_rules" not in loaded
    windows = pd.DataFrame({"video_key": ["k"], "start_second": [1], "seconds": [10]})
    windows.to_csv(tmp_path / "w.csv", index=False)
    pd.testing.assert_frame_equal(exclusions.read_windows(tmp_path / "w.csv"), windows)
    pd.to_pickle({"per_person": windows, "law": windows}, tmp_path / "r.pkl")
    pd.testing.assert_frame_equal(exclusions.load_results(tmp_path / "r.pkl")["per_person"], windows)
    sample = pd.DataFrame({"country": ["X"], "weight": [2.0]})
    assert exclusions.where_sample(sample) is sample


def test_flag_of_the_config_is_on_and_env_switches(monkeypatch):
    # the rules are in force since 2026-12-15; the environment variable still overrides the flag
    monkeypatch.delenv(exclusions.ENV, raising=False)
    assert json.loads(exclusions.RULES.read_text())["in_force"] is True
    assert exclusions.rules_file() == exclusions.RULES
    monkeypatch.setenv(exclusions.ENV, "off")
    assert exclusions.rules_file() is None
    monkeypatch.setenv(exclusions.ENV, "on")
    assert exclusions.rules_file() == exclusions.RULES
    monkeypatch.setenv(exclusions.ENV, os.fspath(ROOT / "x.json"))
    assert exclusions.rules_file() == (ROOT / "x.json").resolve()


def test_loaders_apply_a_state(tmp_path, monkeypatch):
    a, b = "crowd_AAAAAAAAAAA_s000000_e000010", "crowd_BBBBBBBBBBB_s000000_e000010"
    st = {"rules_file": "r.json", "rule2": {b: "reported"},
          "segments": {a: {"video_key": a, "jaywalking": 2, "country": "X"}},
          "relabel": {("m", "r", a, 1): ("JAYWALKING", {"marked_crosswalk": "NO"}),
                      ("m", "r", a, 2): ("REJECTED", None)},
          "drop_people": {("m", "r", a, 3)}, "drop_windows": {(a, 5)}}
    monkeypatch.setattr(exclusions, "state", lambda: st)
    (tmp_path / "summary_x.json").write_text(json.dumps({"segments": [
        {"video_key": a, "jaywalking": 1, "country": "X"}, {"video_key": b, "jaywalking": 1, "country": "X"}]}))
    loaded = exclusions.load_summary(tmp_path / "summary_x.json")
    assert loaded["segments"] == [st["segments"][a]] and b in loaded["withdrawn"]
    w = pd.DataFrame({"video_key": [a, a, b], "start_second": [5, 20, 5], "seconds": [10, 10, 10]})
    w.to_csv(tmp_path / "w.csv", index=False)
    assert list(exclusions.read_windows(tmp_path / "w.csv").start_second) == [20]
    pp = pd.DataFrame({"video_key": [a, a, a, a, b], "machine": "m", "run": "r", "person_id": [1, 2, 3, 4, 1],
                       "jaywalking_label": ["NOT_EVALUATED", "JAYWALKING", "COMPLIANT", "COMPLIANT", "JAYWALKING"],
                       "marked_crosswalk": None, "permissive_pedestrian_signal": None,
                       "authorised_crossing_sign": None})
    law = pd.DataFrame({"machine": "m", "run": "r", "video_id": [a, a, b], "person_id": [1, 2, 1]})
    pd.to_pickle({"per_person": pp, "law": law}, tmp_path / "r.pkl")
    monkeypatch.setattr("counted_runs.with_missing_rows", lambda table: table)
    data = exclusions.load_results(tmp_path / "r.pkl")
    out = data["per_person"].set_index("person_id")
    assert list(out[out.video_key == a].index) == [1, 2, 4]
    assert out.loc[1, "jaywalking_label"] == "JAYWALKING" and out.loc[1, "marked_crosswalk"] == "NO"
    assert out.loc[2, "jaywalking_label"] == "REJECTED"
    assert list(data["law"].person_id) == [1]
    sample = pd.DataFrame({"crossing_id": ["x1", "x2", "x3"], "country": "X", "machine": "m", "run": "r",
                           "video_key": [a, a, a], "person_id": [1, 2, 4], "N_c": 9, "n_c": 3, "weight": 3.0})
    s = exclusions.where_sample(sample)
    assert list(s.crossing_id) == ["x1", "x3"] and list(s.N_c) == [2, 2] and list(s.weight) == [1.0, 1.0]


def test_law_records_of_a_second_copy(tmp_path, monkeypatch):
    a = "crowd_AAAAAAAAAAA_s000000_e000010"
    links = tmp_path / "links.csv"
    links.write_text("video_key,person_id,counted_machine,run,record_machine,linked\n"
                     f"{a},1,m,r,other,True\n{a},2,m,r,other,False\n")
    assert exclusions.law_links({"law_second_copy": links}) == {("other", "r", a, 1): "m"}
    assert exclusions.law_links({}) == {}
    st = {"rules_file": "r.json", "rule2": {}, "segments": {}, "relabel": {}, "drop_people": set(),
          "drop_windows": set(), "law_links": exclusions.law_links({"law_second_copy": links})}
    monkeypatch.setattr(exclusions, "state", lambda: st)
    monkeypatch.setattr("counted_runs.with_missing_rows", lambda table: table)
    pp = pd.DataFrame({"video_key": [a], "machine": "m", "run": "r", "person_id": [1],
                       "jaywalking_label": "JAYWALKING"})
    law = pd.DataFrame({"machine": ["other", "other", "m"], "run": "r", "video_id": a, "person_id": [1, 2, 3]})
    pd.to_pickle({"per_person": pp, "law": law}, tmp_path / "r.pkl")
    assert list(exclusions.load_results(tmp_path / "r.pkl")["law"].machine) == ["m", "other", "m"]
