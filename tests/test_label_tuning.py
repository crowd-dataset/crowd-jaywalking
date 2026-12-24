"""The choice of the automatic labels' settings by agreement with the hand check: split, measures, rule, prompts."""

import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "review"))
sys.path.insert(0, str(ROOT / "spike"))

import label_tuning as lt  # noqa: E402
import label_tuning_audit_media as am  # noqa: E402
import label_tuning_crossing_client as cc  # noqa: E402


def test_split_is_stratified_reproducible_and_halves_each_stratum():
    items = {f"i{n:03d}": ("a" if n < 11 else "b") for n in range(30)}
    first = lt.split(items, random.Random(lt.SEED))
    again = lt.split(dict(reversed(list(items.items()))), random.Random(lt.SEED))
    assert first == again
    for stratum, size in (("a", 11), ("b", 19)):
        tuning = sum(first[i] == "tuning" for i, s in items.items() if s == stratum)
        assert tuning in (size // 2, size // 2 + 1)


def test_audit_frame_times_give_the_audits_own_frames_for_ten_seconds():
    assert am.times("len10") == [2.0, 4.0, 6.0, 8.0, 10.0]
    assert am.times("len5") == [3.5, 4.5, 5.5, 6.5, 7.5]
    assert am.times("len20") == [-1.0, 3.0, 7.0, 11.0, 15.0]
    assert am.times("frames10") == [float(k) for k in range(1, 11)]
    assert am.frame_name(-1.0) == "t_-01000.jpg" and am.frame_name(3.5) == "t_+03500.jpg"


def test_audit_scores_on_no_facility():
    pairs = [("w1", "none", "none"), ("w2", "none", "marked"), ("w3", "marked", "marked"),
             ("w4", "signalised", "none"), ("w5", "unclear", "none"), ("w6", "other", "other")]
    s = lt.audit_scores(pairs, np.random.Generator(np.random.PCG64(0)))
    assert s["n"] == 5
    assert s["sensitivity"] == 0.5 and abs(s["specificity"] - 2 / 3) < 1e-12
    assert abs(s["balanced_accuracy"] - (0.5 + 2 / 3) / 2) < 1e-12


def test_crossing_measure_counts_only_items_the_setting_labels():
    reference = {"a": "confirmed", "b": "not_crossing", "c": "at_facility", "d": "undecided", "e": "confirmed"}
    labels = {"a": "JAYWALKING", "b": "JAYWALKING", "c": "COMPLIANT", "d": "JAYWALKING", "e": "not_crossing"}
    s = lt.crossing_scores("claims", labels, reference, sorted(reference))
    assert (s["k"], s["n"], s["kept"], s["items"]) == (1, 2, 3, 5)


def test_rule_picks_the_highest_measure_and_breaks_audit_ties_by_balanced_accuracy():
    audit = {"stored": {"n": 9, "kappa_none": 0.99, "balanced_accuracy": 0.99},
             "frames10": {"n": 8, "kappa_none": 0.95, "balanced_accuracy": 0.95},
             "current": {"n": 9, "kappa_none": 0.6001, "balanced_accuracy": 0.80},
             "len20": {"n": 9, "kappa_none": 0.6004, "balanced_accuracy": 0.82},
             "video": {"n": 0, "kappa_none": float("nan"), "balanced_accuracy": float("nan")}}
    assert lt.choose(audit, "audit") == "len20"
    claims = {"current": {"n": 5, "measure": 0.8, "kept": 100}, "near10": {"n": 5, "measure": 0.9, "kept": 96},
              "wide": {"n": 5, "measure": 0.99, "kept": 94}}
    assert lt.choose(claims, "claims") == "near10"  # wide keeps < 95% of current's labels
    claims["track"] = {"n": 5, "measure": 0.9001, "kept": 99}
    assert lt.choose(claims, "claims") == "track"  # tie at three decimals, higher retention


def test_prompt_variants_change_the_distances_and_the_crossing_rule():
    markings = "markings are on the road at the red box, within about 20 metres of it; YES within about 20 " \
               "metres of the red box"
    assert "10 metres" in cc.near10(markings) and "20 metres" not in cc.near10(markings)
    check = "- NO when ...\n- UNCERTAIN when the target's position or movement cannot be judged from the images."
    assert "feet on the vehicle road surface" in cc.strict(check)


def test_crossing_client_retries_once(tmp_path):
    import io
    import json

    client = cc
    attempts, out = {}, io.StringIO()
    for n in (1, 2):
        try:
            raise RuntimeError("CUDA error: test")
        except RuntimeError as error:
            client.failed(tmp_path, attempts, "c001", "current", {"claim_id": "c001"}, error, out, 0.0)
        assert attempts == {"current/c001": n}
        assert (out.getvalue().count('"label": "error"')) == (n == 2)
    assert "Traceback" in (tmp_path / "errors.log").read_text()
    assert json.loads((tmp_path / "attempts.json").read_text()) == {"current/c001": 2}
