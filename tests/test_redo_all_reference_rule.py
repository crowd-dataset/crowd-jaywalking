"""The hand check's reference rule passed from the inputs of scripts/crowd/redo_all.py to hand_check.py."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "crowd"))
sys.path.insert(0, str(ROOT / "scripts" / "review"))
import hand_check  # noqa: E402
import redo_all  # noqa: E402


def commands(tmp_path: Path, **extra) -> dict[str, list[str]]:
    i = {"hand_check_answers": str(tmp_path / "answers"), "hand_check_reviewers": ["1", "3", "law=1"],
         "hand_check_records": str(tmp_path), "where_claims": "w.csv", "measures": "m.csv", "osm": "o.csv", **extra}
    plan = redo_all.hand_check(tmp_path, i, "W.csv", ["s.json"], "c.csv", "l.csv", tmp_path / "rel", tmp_path,
                               tmp_path, tmp_path)
    return {name: [str(a) for a in argv] for _, name, argv in plan}


def option(argv: list[str], flag: str) -> str | None:
    return argv[argv.index(flag) + 1] if flag in argv else None


def test_rule_and_adjudicator_passed(tmp_path):
    argv = commands(tmp_path, hand_check_reference_rule="adjudicated", hand_check_adjudicator="5")["hand_check_scores"]
    assert option(argv, "--reference-rule") == "adjudicated"
    assert option(argv, "--adjudicator") == "5"
    start = argv.index("--reviewers") + 1
    assert argv[start:start + 3] == ["1", "3", "law=1"]


def test_default_is_majority(tmp_path):
    argv = commands(tmp_path)["hand_check_scores"]
    assert option(argv, "--reference-rule") == "majority"
    assert "--adjudicator" not in argv


def test_rule_and_adjudicator_are_not_paths(tmp_path):
    path = tmp_path / "inputs.json"
    path.write_text(json.dumps({"hand_check_reference_rule": "adjudicated", "hand_check_adjudicator": "5"}))
    i = redo_all.read_inputs(path)
    assert i["hand_check_reference_rule"] == "adjudicated"
    assert i["hand_check_adjudicator"] == "5"


def test_adjudicated_rule_with_one_reviewer_keeps_decided_answers():
    ref = hand_check.adjudicated_reference({"reviewer_1": {"a": "yes", "b": "no", "c": "unclear"}}, {})
    assert ref == {"a": "yes", "b": "no"}
