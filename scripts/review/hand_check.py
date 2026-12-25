"""The hand check of the review form, scored as part of the analysis: the four tasks against the pipeline's labels and
both audit models, and the label-error forms at the error rates the hand check measured.

Inputs
  --answers DIR    the form's data, copied from its machine: answers_<task>_reviewer_<id>.json for task claims,
                   audit, law and marking; <task>/sample.csv (the items as served); law/law_model.csv (the model's
                   answers to the law conditions, never on the form); marking/marking_sample.csv (the drawn "at a
                   marking" labels with their strata, make_marking_check.py); for task E (rejected, optional):
                   rejected/sample.csv, rejected/rejected_sample.csv and rejected/rejected_draw.json
                   (make_rejected_check.py) and answers_rejected_reviewer_<id>.json
  --reviewers      the reviewers whose answers are used (ids) for every task; TASK=ID,ID gives one task its own
                   reviewers (e.g. law=1,3); a reviewer without an answers file for a task is left out of it
  --kept-answers   optional, per reviewer: a list of claim ids whose answer was kept although its clip was replaced
                   later ("ID=FILE"); the claims are scored with and without them

Reference (the hand check's answer per item): the label that more than half of the used reviewers gave (counted over
all used reviewers who have answers for the task, so an unanswered item counts against every label); with one
reviewer that reviewer's label, with two the label both gave, with three the label at least two gave (score_review's
"at_least_two_agree"). An item without such a label has no reference and is left out of what the reference measures.

Reference rule "adjudicated" (--reference-rule adjudicated, with --adjudicator; added 2026-12-24): with two used
reviewers per task, an item (each measure apart: claims and marking class, claims q1, audit facility and demand, each
law condition) on which both gave the same decided answer takes it; one on which both gave decided answers that differ
takes the adjudicator's answer on task F of the form (make_adjudication_check.py; answers_adjudication_reviewer_<id>
.json and adjudication/sample.csv in --answers); an unclear or undecided answer, of either reviewer or of the
adjudicator, leaves the item without a reference. Not run on real answers before they are declared complete.

Labels (as in score_review.py; "unclear" is the form's "can't tell")
  claims   q1 crosses the carriageway, q2 zebra, signal or sign within about 10 m where they cross:
           confirmed (q1 yes, q2 no); not_crossing (q1 no); at_facility (q1 yes, q2 yes); undecided (otherwise)
  marking  the same questions for people labelled "at a marking": confirmed (yes, yes); not_crossing (q1 no);
           no_facility (q1 yes, q2 no); undecided
  audit    the facility class (none, marked, signalised, other, unclear) and the crossing demand (yes, no, unclear)
  law      each condition yes, no or unclear
Measured (Wilson 95% intervals for shares; kappa with a bootstrap interval over items, seed 20261220, 2,000 draws):
  precision of the unmarked label = confirmed / (confirmed + wrong), wrong = not_crossing + at_facility; also when
  the claims that both coding models place off any road (the where coding of the claims) count as wrong, and with
  them left out; g_n = not_crossing / decided, g_m = at_facility / decided (form E)
  per audit model (codes of the final data's release tables): Se = P(model none | reference none), Sp = P(model
  facility | reference facility) (form F), agreement and kappa on "no facility", the four classes and demand; Se and
  Sp also per third of the countries by that model's audited facility share
  the law conditions: the model's yes or no against the reference's, agreement and kappa
  "at a marking": share wrong = (not_crossing + no_facility) / decided; f = no_facility / decided (the share of the
  label that are crossings without a facility, as forms C and D assume); also by stratum, the mean over countries and
  the label-weighted share (score_review.marking_estimates)
  task E, candidates stage 2 did not count (scored only when its answers are in --answers; give its reviewers
  with rejected=ID): per item the claims' classes; per cell (third of the countries x rejection label) the share
  that are unmarked crossings (missed: confirmed / decided) and crossings at a facility (at_facility / decided),
  Wilson intervals; weighted by the sampling weights N_h / n_h per label and in all (rejected_estimates); the
  numbers of missed crossings in the population; and the stage-2 recall ratio that enters
  scripts/crowd/recall_correction.py (rejected_point): of the crossing step (not_crossing and UNCERTAIN cells)
  r_u = U P / (U P + missed unmarked), r_m = M_true / (M_true + missed at a facility), rho_2 = r_u / r_m, with U the
  unmarked labels of the final data, P the precision of task A, M_true the COMPLIANT labels times their weighted
  share at a facility; u_corr = U / (U + rho M) with rho = rho_JAAD x rho_2. The JAAD ratio of
  recall_correction.py (crowd_city_stage1/summary.json, road_crossing: 25 of 111 unmarked and 144 of 462 crossers)
  is that of stage 1's crossing decision alone, before the VLM crossing check, so the two recalls are of successive
  steps and multiply (assumed: the check's misses do not depend on how stage 1 found the person). The COMPLIANT
  cells' share of unmarked crossings is the same quantity as task D's f and is reported apart,
  not added to the recall. Intervals and P (rho_2 = 1) from a bootstrap of items within cells (seed, draws below).
  the coding models' "not on a road" against q1 of the claims (where_claims_compare.py), with a table of the claims
  on which they disagree and the model's evidence
Per reviewer as well: score_review.py's scores (per reviewer, per pair, the group), score_claims_breakdown.py.

Parts
  scores        the above -> hand_check_values.csv (key, value, low, high, k, n), hand_check.json, exports/,
                road_code_vs_q1/
  label_forms   the estimates of the primary analysis (pooled preference, countries without and with controls,
                localities within countries) and of the map-based slopes, at the measured rates and at the ends of
                their intervals: form E at (g_n, g_m), form F (points per 10 points, unclipped linear correction;
                also with the rates per third, exploratory), forms C and D at the measured f
                -> label_forms_measured.csv, map_label_forms_measured.csv
  form_f_model  for one audit model, the locality multilevel model with the audit's misclassification
                (label_error_form_f_model.py) at the measured Se and Sp, at both lower ends and at both upper ends
                -> form_f_model/ and form_f_model_<audit>.csv

    uv run --no-project -p 3.12 --with 'pandas>=3' --with statsmodels --with scipy python \\
        scripts/review/hand_check.py --part scores --answers DIR --reviewers 1 --output-dir OUT \\
        --release RELEASE --countries C --where-claims ANSWERS --measures M --records R... --track-kind T
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import random
import subprocess
import sys
import warnings
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CROWD = HERE.parents[0] / "crowd"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(CROWD))

from make_audit_check import VLM_CLASS, kappa  # noqa: E402
from score_claims_breakdown import breakdown, replaced_items  # noqa: E402
from score_review import (read, score_audit, score_claims, score_law,  # noqa: E402
                          score_marking)

TASKS = ("claims", "audit", "law", "marking")
OPTIONAL = ("rejected",)  # scored only when its answers are there
KEY = {"claims": "claim_id", "audit": "window_id", "law": "claim_id", "marking": "claim_id", "rejected": "claim_id"}
EXPORT = {"claims": ["claim_id", "rater", "crosses_carriageway", "crossing_facility_at_crossing", "comment"],
          "marking": ["claim_id", "rater", "crosses_carriageway", "crossing_facility_at_crossing", "comment"],
          "rejected": ["claim_id", "rater", "crosses_carriageway", "crossing_facility_at_crossing", "comment"],
          "audit": ["window_id", "rater", "crossing_facility", "crossing_demand", "comment"],
          "law": ["claim_id", "rater", "condition", "answer", "comment"]}
AUDIT_MODELS = {"qwen": "audit_qwen.csv", "gemma": "audit_gemma.csv"}
CODING_MODELS = {"qwen": "qwen3.8-27b", "gemma": "gemma4-31b"}
SEED, DRAWS = 20261220, 2000
THIRDS = ("low", "middle", "high")


# ---------------------------------------------------------------- answers and reference

def rater(reviewer: str) -> str:
    return f"reviewer_{reviewer}"


def per_task(tokens: list[str]) -> tuple[dict[str, list[str]], set[str]]:
    """--reviewers as {task: reviewer ids}, and the tasks that were given their own ("law=1,3")."""
    default = [x for x in tokens if "=" not in x]
    own = {}
    for x in tokens:
        if "=" in x:
            task, ids = x.split("=", 1)
            if task not in TASKS + OPTIONAL:
                raise SystemExit(f"--reviewers: unknown task {task}")
            own[task] = [i for i in ids.split(",") if i]
    return {t: own.get(t, default) for t in TASKS} | {t: own[t] for t in OPTIONAL if t in own}, set(own)


def exports(folder: Path, reviewers: list[str] | dict[str, list[str]], out: Path) -> dict[str, Path]:
    """The form's export of each task (review_server.export_csv: same columns, item order, utf-8-sig), for the task's
    used reviewers (one list for every task, or one per task) that have an answers file."""
    if not isinstance(reviewers, dict):
        reviewers = {t: list(reviewers) for t in TASKS}
    out.mkdir(parents=True, exist_ok=True)
    paths = {}
    for task in reviewers:
        sample = read(folder / task / "sample.csv")
        buffer = io.StringIO()
        w = csv.writer(buffer)
        w.writerow(EXPORT[task])
        for reviewer in reviewers[task]:
            path = folder / f"answers_{task}_reviewer_{reviewer}.json"
            if not path.is_file():
                continue
            answers = json.loads(path.read_text(encoding="utf-8"))
            for item in sample:
                e = answers.get(item[KEY[task]], {})
                if task == "law":
                    for condition, _ in json.loads(item["conditions"]):
                        w.writerow([item["claim_id"], rater(reviewer), condition, e.get(condition, ""),
                                    e.get("comment", "")])
                else:
                    w.writerow([item[KEY[task]], rater(reviewer), e.get("q1", ""), e.get("q2", ""),
                                e.get("comment", "")])
        paths[task] = out / f"{task}.csv"
        paths[task].write_bytes(buffer.getvalue().encode("utf-8-sig"))
    return paths


def claim_class(q1: str, q2: str) -> str:
    if q1 == "no":
        return "not_crossing"
    if q1 == "yes" and q2 == "yes":
        return "at_facility"
    if q1 == "yes" and q2 == "no":
        return "confirmed"
    return "undecided" if q1 else ""


def marking_class(q1: str, q2: str) -> str:
    if q1 == "no":
        return "not_crossing"
    if q1 == "yes" and q2 == "no":
        return "no_facility"
    if q1 == "yes" and q2 == "yes":
        return "confirmed"
    return "undecided" if q1 else ""


def reference(raters: dict[str, dict[str, str]]) -> dict[str, str]:
    """{item: the label that more than half of the reviewers (all of raters) gave}."""
    out = {}
    for item in sorted(set().union(*raters.values()) if raters else set()):
        given = [answers[item] for answers in raters.values() if item in answers]
        top = max(sorted(set(given)), key=given.count)
        if 2 * given.count(top) > len(raters):
            out[item] = top
    return out


UNDECIDED = ("", "unclear", "undecided")


def adjudicated_reference(raters: dict[str, dict], adjudicator: dict) -> dict:
    """{item: label}: the shared answer where all reviewers gave the same decided one; the adjudicator's decided answer
    where all gave decided answers that differ; nothing otherwise (an unclear answer anywhere leaves no reference)."""
    out = {}
    for item in sorted(set().union(*raters.values()) if raters else set(), key=str):
        given = [answers.get(item, "") for answers in raters.values()]
        if any(g in UNDECIDED for g in given):
            continue
        if len(set(given)) == 1:
            out[item] = given[0]
        elif adjudicator.get(item, "") not in UNDECIDED:
            out[item] = adjudicator[item]
    return out


def adjudicator_labels(folder: Path, reviewer: str) -> dict[str, dict[str, dict]]:
    """The adjudicator's answers on task F as {task: {measure: {key: label}}}, keyed like the reviewers' labels."""
    out = {"claims": {"class": {}, "q1": {}}, "marking": {"class": {}}, "audit": {"facility": {}, "demand": {}},
           "law": {"condition": {}}}
    path = folder / f"answers_adjudication_reviewer_{reviewer}.json"
    if not path.is_file():
        return out
    answers = json.loads(path.read_text(encoding="utf-8"))
    for row in read(folder / "adjudication" / "sample.csv"):
        e, kind, source = answers.get(row["item_id"], {}), row["kind"], row["source"]
        if kind == "claims":
            out["claims"]["class"][source] = claim_class(e.get("q1", ""), e.get("q2", ""))
            out["claims"]["q1"][source] = e.get("q1", "")
        elif kind == "marking":
            out["marking"]["class"][source] = marking_class(e.get("q1", ""), e.get("q2", ""))
        elif kind == "audit":
            for q, measure in (("q1", "facility"), ("q2", "demand")):
                if q in json.loads(row["asked"]):
                    out["audit"][measure][source] = e.get(q, "")
        else:
            for condition in json.loads(row["asked"]):
                out["law"]["condition"][(source, condition)] = e.get(condition, "")
    return out


def reference_rule(args):
    """The reference function of --reference-rule: refer(raters, task, measure) -> {item: label}."""
    if getattr(args, "reference_rule", "majority") != "adjudicated":
        return lambda raters, task, measure: reference(raters)
    labels = adjudicator_labels(args.answers, args.adjudicator)
    return lambda raters, task, measure: adjudicated_reference(raters, labels[task][measure])


def by_rater(rows: list[dict], key: str, value) -> dict[str, dict[str, str]]:
    raters = defaultdict(dict)
    for r in rows:
        v = value(r)
        if v:
            raters[r["rater"]][r[key]] = v
    return dict(raters)


# ---------------------------------------------------------------- measures

def wilson_full(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if not n:
        return float("nan"), float("nan")
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return float(centre - half), float(centre + half)


def rate(k: int, n: int) -> dict:
    low, high = wilson_full(k, n)
    return {"value": k / n if n else float("nan"), "low": low, "high": high, "k": k, "n": n}


def kappa_interval(pairs: list[tuple], rng: np.random.Generator) -> dict:
    k, agree, n = kappa(pairs)
    draws = []
    for _ in range(DRAWS if n else 0):
        idx = rng.integers(0, n, n)
        draws.append(kappa([pairs[i] for i in idx])[0])
    draws = np.asarray([d for d in draws if np.isfinite(d)], float)
    low, high = (float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))) if len(draws) else (
        float("nan"), float("nan"))
    return {"value": k, "low": low, "high": high, "k": int(round(agree * n)) if n else 0, "n": n}


def thirds(countries: pd.DataFrame) -> dict[str, str]:
    """Third of each country by the audited facility share 1 - s, as label_error_extra_forms.tercile_rates."""
    rank = (1 - countries.s).rank(method="first")
    third = pd.qcut(rank, 3, labels=list(THIRDS)).astype(str)
    return dict(zip(countries.country, third))


def audit_codes(release: Path) -> dict[str, dict[str, tuple[str, str]]]:
    """{model: {clip_id: (facility class, demand)}} from the final data's release tables."""
    out = {}
    for model, name in AUDIT_MODELS.items():
        codes = {}
        for r in read(release / name):
            facility = r["crossing.crossing_facility"]
            if facility:
                demand = {"True": "yes", "False": "no"}.get(r["crossing.crossing_demand"], "")
                codes[r["clip_id"]] = (VLM_CLASS.get(facility, facility), demand)
        out[model] = codes
    return out


def audit_measures(sample: list[dict], facility: dict[str, str], demand: dict[str, str], codes: dict,
                   tercile: dict[str, dict[str, str]], rng: np.random.Generator) -> tuple[dict, list[dict]]:
    """Per audit model: the reference's "no facility" against the model's (Se, Sp, agreement, kappa)."""
    clip = {r["window_id"]: r["clip_id"] for r in sample}
    country = {r["window_id"]: r["country"] for r in sample}
    report, rows = {}, []
    for model, coded in codes.items():
        ws = [w for w in facility if clip[w] in coded]
        dec = [w for w in ws if facility[w] != "unclear"]
        model_none = {w: coded[clip[w]][0] == "none" for w in ws}
        ref_none = [w for w in dec if facility[w] == "none"]
        ref_fac = [w for w in dec if facility[w] != "none"]
        dem = [(demand[w], coded[clip[w]][1]) for w in ws if demand.get(w) in ("yes", "no")
               and coded[clip[w]][1] in ("yes", "no")]
        four = [(facility[w], coded[clip[w]][0]) for w in dec]
        table = {a: {m: sum(1 for w in ws if facility[w] == a and coded[clip[w]][0] == m)
                     for m in ("none", "marked", "signalised", "other")}
                 for a in ("none", "marked", "signalised", "other", "unclear")}
        m = {"windows_with_reference": len(facility), "windows_coded": len(ws), "windows_decided": len(dec),
             "windows_not_in_final_data": len(facility) - len(ws),
             "sensitivity_none": rate(sum(model_none[w] for w in ref_none), len(ref_none)),
             "specificity_none": rate(sum(not model_none[w] for w in ref_fac), len(ref_fac)),
             "agreement_none": rate(sum((facility[w] == "none") == model_none[w] for w in dec), len(dec)),
             "kappa_none": kappa_interval([(facility[w] == "none", model_none[w]) for w in dec], rng),
             "kappa_four_classes": kappa_interval(four, rng),
             "agreement_four_classes": rate(sum(a == b for a, b in four), len(four)),
             "kappa_demand": kappa_interval(dem, rng),
             "agreement_demand": rate(sum(a == b for a, b in dem), len(dem)),
             "share_none_reference": rate(len(ref_none), len(dec)),
             "share_none_model": rate(sum(model_none[w] for w in dec), len(dec)),
             "model_none_confirmed": rate(sum(facility[w] == "none" for w in dec if model_none[w]),
                                          sum(model_none[w] for w in dec)),
             "table_reference_rows_model_columns": table}
        for third in THIRDS:
            sub = [w for w in dec if tercile[model].get(country[w]) == third]
            none_ = [w for w in sub if facility[w] == "none"]
            fac = [w for w in sub if facility[w] != "none"]
            m[f"sensitivity_none_{third}_third"] = rate(sum(model_none[w] for w in none_), len(none_))
            m[f"specificity_none_{third}_third"] = rate(sum(not model_none[w] for w in fac), len(fac))
        report[model] = m
        rows += [{"model": model, "window_id": w, "country": country[w], "reference": facility[w],
                  "model_class": coded[clip[w]][0]} for w in ws]
    return report, rows


def road_code(where: list[dict], reference_q1: dict[str, str], comments: dict[str, str], sample: list[dict],
              out: Path) -> dict:
    """The coding models' "not on a road" against the reference's q1, and the claims on which they disagree."""
    from where_claims_compare import compare, model_class
    out.mkdir(parents=True, exist_ok=True)
    export = [{"claim_id": c, "rater": "reference", "crosses_carriageway": v} for c, v in sorted(reference_q1.items())]
    income = {r["claim_id"]: r.get("income", "") for r in sample}
    results = compare(where, export, income)
    (out / "claims_crossed_vs_q1.json").write_text(json.dumps(results, indent=1, default=float) + "\n")
    coded = {(r["item_id"], r["model"]): r for r in where if not r["error"]}
    country = {r["claim_id"]: r["country"] for r in sample}
    rows = []
    for claim, q1 in sorted(reference_q1.items()):
        classes = {m: model_class(coded[(claim, full)]["crossed"]) if (claim, full) in coded else "not coded"
                   for m, full in CODING_MODELS.items()}
        disagree = [m for m, c in classes.items() if (q1, c) in (("yes", "not_on_road"), ("no", "on_road"))]
        if disagree:
            row = {"claim_id": claim, "country": country.get(claim, ""), "q1": q1, "comment": comments.get(claim, "")}
            for m, full in CODING_MODELS.items():
                r = coded.get((claim, full), {})
                row.update({f"{m}_crossed": r.get("crossed", ""), f"{m}_road_type": r.get("road_type", ""),
                            f"{m}_evidence": r.get("evidence", "")})
            rows.append(row)
    if rows:
        with (out / "disagreements.csv").open("w", newline="", encoding="utf-8") as h:
            w = csv.DictWriter(h, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    both_off = [r for r in rows if r["q1"] == "yes" and r["qwen_crossed"] == r["gemma_crossed"] == "not_a_road"]
    return {"results": [{k: v for k, v in r.items() if k != "note"} for r in results if r["income_group"] == "all"],
            "disagreements": len(rows),
            "q1_yes_both_models_off_road": len(both_off),
            "road_type_of_q1_yes_both_off_road_qwen": dict(Counter(r["qwen_road_type"] for r in both_off)),
            "road_type_of_q1_yes_both_off_road_gemma": dict(Counter(r["gemma_road_type"] for r in both_off))}


# ---------------------------------------------------------------- part scores

def scores(args) -> None:
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    given, own = per_task(args.reviewers)
    used = {t: [r for r in given[t] if (args.answers / f"answers_{t}_reviewer_{r}.json").is_file()] for t in TASKS}
    reviewers = sorted({r for t in TASKS if t not in own for r in used[t]})
    paths = exports(args.answers, used, out / "exports")
    sample = {t: read(args.answers / t / "sample.csv") for t in TASKS}
    rows = {t: read(paths[t]) for t in TASKS}
    rng = np.random.Generator(np.random.PCG64(SEED))
    refer = reference_rule(args)
    values, report = {}, {"reviewers_used": used, "reviewers_given": args.reviewers,
                          "reference_rule": "the label more than half of the used reviewers gave"
                          if getattr(args, "reference_rule", "majority") == "majority" else
                          "adjudicated: agreed decided answers, else the adjudicator's on disputed items"}

    # claims
    cls = by_rater(rows["claims"], "claim_id",
                   lambda r: claim_class(r["crosses_carriageway"], r["crossing_facility_at_crossing"]))
    ref = refer(cls, "claims", "class")
    q1 = refer(by_rater(rows["claims"], "claim_id", lambda r: r["crosses_carriageway"]), "claims", "q1")
    where = read(args.where_claims)
    off = {r["item_id"] for r in where if r["model"] == CODING_MODELS["qwen"] and r["crossed"] == "not_a_road"} & {
        r["item_id"] for r in where if r["model"] == CODING_MODELS["gemma"] and r["crossed"] == "not_a_road"}
    counts = Counter(ref.values())
    wrong = counts["not_crossing"] + counts["at_facility"]
    decided = counts["confirmed"] + wrong
    values.update({"claims_sample": {"value": len(sample["claims"])},
                   "claims_with_reference": {"value": len(ref)},
                   "claims_confirmed": {"value": counts["confirmed"]}, "claims_wrong": {"value": wrong},
                   "claims_not_crossing": {"value": counts["not_crossing"]},
                   "claims_at_facility": {"value": counts["at_facility"]},
                   "claims_undecided": {"value": counts["undecided"]},
                   "claims_precision": rate(counts["confirmed"], decided),
                   "claims_share_not_crossing": rate(counts["not_crossing"], decided),
                   "claims_share_at_facility": rate(counts["at_facility"], decided)})
    off_confirmed = sum(1 for c, v in ref.items() if v == "confirmed" and c in off)
    off_decided = sum(1 for c, v in ref.items() if v in ("confirmed", "not_crossing", "at_facility") and c in off)
    values["claims_confirmed_both_coding_models_off_road"] = {"value": off_confirmed}
    values["claims_precision_off_road_counted_wrong"] = rate(counts["confirmed"] - off_confirmed, decided)
    values["claims_precision_off_road_left_out"] = rate(counts["confirmed"] - off_confirmed, decided - off_decided)
    continent = {r["claim_id"]: r["continent"] for r in sample["claims"]}
    for name in sorted(set(continent.values())):
        sub = [v for c, v in ref.items() if continent[c] == name]
        k = sub.count("confirmed")
        values[f"claims_precision_{name.lower().replace(' ', '_')}"] = rate(
            k, k + sub.count("not_crossing") + sub.count("at_facility"))
    kept = set()
    for reviewer, path in (args.kept_answers or {}).items():
        if reviewer in used["claims"]:
            kept |= {line.strip() for line in Path(path).read_text().splitlines() if line.strip()}
    sub = [v for c, v in ref.items() if c not in kept]
    k = sub.count("confirmed")
    values["claims_kept_answers_on_replaced_clips"] = {"value": len(kept & set(ref))}
    values["claims_precision_without_kept_answers"] = rate(k, k + sub.count("not_crossing") + sub.count("at_facility"))
    report["claims_per_reviewer"] = score_claims(sample["claims"], rows["claims"])
    if args.records and args.track_kind:
        before = {(rater(r), c) for r, path in (args.kept_answers or {}).items()
                  for c in Path(path).read_text().split()}
        report["claims_breakdown_per_reviewer"] = breakdown(
            sample["claims"], rows["claims"], replaced_items([read(p) for p in args.records]),
            {r["claim_id"]: r["track_kind"] for r in read(args.track_kind)}, before)

    # road code of the where coding against q1
    income = {r["country"]: r["wb_income_group"] for r in read(args.measures)}
    claims_sample = [{**r, "income": income.get(r["country"], "")} for r in sample["claims"]]
    comments = {r["claim_id"]: r["comment"] for r in rows["claims"] if r["comment"]}
    road = road_code(where, {c: v for c, v in q1.items() if v}, comments, claims_sample, out / "road_code_vs_q1")
    report["road_code_vs_q1"] = road
    for r in road["results"]:
        m = {v: k for k, v in CODING_MODELS.items()}[r["model"]]
        values[f"road_code_{m}_kappa"] = {"value": r.get("kappa"), "low": r.get("kappa_low"),
                                          "high": r.get("kappa_high"), "n": r["n_used"]}
        values[f"road_code_{m}_sensitivity"] = rate(r["table"]["no"]["not_on_road"], r.get("n_reviewer_no", 0))
        values[f"road_code_{m}_specificity"] = rate(r["table"]["yes"]["on_road"], r.get("n_reviewer_yes", 0))
    values["road_code_q1_yes_both_off_road"] = {"value": road["q1_yes_both_models_off_road"]}

    # audit windows
    facility = refer(by_rater(rows["audit"], "window_id", lambda r: r["crossing_facility"]), "audit", "facility")
    demand = refer(by_rater(rows["audit"], "window_id", lambda r: r["crossing_demand"]), "audit", "demand")
    tercile = {m: thirds(pd.read_csv(args.countries.format(audit=m))) for m in AUDIT_MODELS}
    audit, long = audit_measures(sample["audit"], facility, demand, audit_codes(args.release), tercile, rng)
    report["audit"] = audit
    report["audit_per_reviewer_against_stored_sample_codes"] = score_audit(sample["audit"], rows["audit"])
    pd.DataFrame(long).to_csv(out / "audit_reference_and_models.csv", index=False)
    values["windows_sample"] = {"value": len(sample["audit"])}
    values["windows_with_reference"] = {"value": len(facility)}
    for name, c in Counter(facility.values()).items():
        values[f"windows_reference_{name}"] = {"value": c}
    for model, m in audit.items():
        for key, v in m.items():
            if isinstance(v, dict) and "value" in v:
                values[f"audit_{model}_{key}"] = v
            elif isinstance(v, int):
                values[f"audit_{model}_{key}"] = {"value": v}

    # law
    law_model = read(args.answers / "law" / "law_model.csv")
    law_ref = refer(_law_raters(rows["law"]), "law", "condition")
    model = {(r["claim_id"], r["condition"]): r["model"].lower() for r in law_model}
    pairs = [(v, model[k]) for k, v in law_ref.items() if k in model and v in ("yes", "no")
             and model[k] in ("yes", "no")]
    values["law_conditions"] = {"value": len(model)}
    values["law_claims"] = {"value": len({c for c, _ in model})}
    values["law_conditions_with_reference"] = {"value": len(law_ref)}
    values["law_agreement"] = rate(sum(a == b for a, b in pairs), len(pairs))
    values["law_kappa"] = kappa_interval(pairs, rng)
    # the model decided, the hand check has no yes or no (an unclear answer; under the adjudicated rule such a
    # condition has no reference at all, so conditions without one count too)
    values["law_model_decided_reference_unclear"] = {"value": sum(
        1 for k, v in model.items() if v in ("yes", "no") and law_ref.get(k, "") not in ("yes", "no"))}
    values["law_model_undecided"] = {"value": sum(1 for v in model.values() if v not in ("yes", "no"))}
    report["law_per_reviewer"] = score_law(law_model, rows["law"])

    # at a marking
    info = {r["claim_id"]: r for r in read(args.answers / "marking" / "marking_sample.csv")}
    mref = refer(by_rater(rows["marking"], "claim_id",
                          lambda r: marking_class(r["crosses_carriageway"], r["crossing_facility_at_crossing"])),
                 "marking", "class")
    mc = Counter(mref.values())
    mwrong = mc["not_crossing"] + mc["no_facility"]
    mdec = mc["confirmed"] + mwrong
    values.update({"marking_sample_drawn": {"value": len(info)}, "marking_shown": {"value": len(sample["marking"])},
                   "marking_with_reference": {"value": len(mref)},
                   "marking_confirmed": {"value": mc["confirmed"]}, "marking_wrong": {"value": mwrong},
                   "marking_not_crossing": {"value": mc["not_crossing"]},
                   "marking_no_facility": {"value": mc["no_facility"]},
                   "marking_undecided": {"value": mc["undecided"]},
                   "marking_share_wrong": rate(mwrong, mdec),
                   "marking_share_no_facility": rate(mc["no_facility"], mdec),
                   "marking_share_not_crossing": rate(mc["not_crossing"], mdec)})
    for stratum in sorted({r["stratum"] for r in info.values()}):
        sub = [v for c, v in mref.items() if info[c]["stratum"] == stratum]
        w_ = sub.count("not_crossing") + sub.count("no_facility")
        values[f"marking_share_wrong_stratum_{stratum}"] = rate(w_, w_ + sub.count("confirmed"))
        values[f"marking_share_no_facility_stratum_{stratum}"] = rate(sub.count("no_facility"),
                                                                      w_ + sub.count("confirmed"))
    for key, wrong_classes in (("marking_share_wrong", ("not_crossing", "no_facility")),
                               ("marking_share_no_facility", ("no_facility",))):
        labels = {c: "wrong" if v in wrong_classes else "confirmed" for c, v in mref.items() if v != "undecided"}
        for name, (value, low, high) in weighted_shares(labels, info).items():
            values[f"{key}_{name}"] = {"value": value, "low": low, "high": high, "n": len(labels)}
    report["marking_per_reviewer"] = score_marking(list(info.values()), rows["marking"])

    # task E: candidates stage 2 did not count
    used["rejected"] = [r for r in given.get("rejected", [x for x in args.reviewers if "=" not in x])
                        if (args.answers / f"answers_rejected_reviewer_{r}.json").is_file()]
    est, by_gemma = score_rejected(args.answers, used["rejected"], out, values["claims_precision"]["value"])
    values.update(est)
    report["rejected_by_gemma_third_exploratory" if est else "rejected"] = by_gemma if est else (
        "not scored: no answers of task E among the inputs")
    values["reviewers_used"] = {"value": len(reviewers)}
    for task in sorted(own):
        values[f"{task}_reviewers_used"] = {"value": len(used[task])}
    flat = [{"key": k, **{c: v.get(c) for c in ("value", "low", "high", "k", "n")}} for k, v in values.items()]
    pd.DataFrame(flat).to_csv(out / "hand_check_values.csv", index=False)
    report["values"] = values
    (out / "hand_check.json").write_text(json.dumps(report, indent=1, default=float, ensure_ascii=False) + "\n",
                                         encoding="utf-8")
    for r in flat:
        print(r["key"], {k: v for k, v in r.items() if k != "key" and v is not None}, flush=True)


def score_rejected(answers: Path, reviewers: list[str], out: Path, precision: float) -> tuple[dict, dict]:
    """Task E's values from the form's files (empty when it has no answers or no item list)."""
    if not reviewers or not (answers / "rejected" / "rejected_sample.csv").is_file():
        return {}, {}
    path = exports(answers, {"rejected": reviewers}, out / "exports")["rejected"]
    ref = reference(by_rater(read(path), "claim_id",
                             lambda r: claim_class(r["crosses_carriageway"], r["crossing_facility_at_crossing"])))
    info = {r["claim_id"]: r for r in read(answers / "rejected" / "rejected_sample.csv")}
    shown = {r["claim_id"] for r in read(answers / "rejected" / "sample.csv")}
    draw = json.loads((answers / "rejected" / "rejected_draw.json").read_text(encoding="utf-8"))
    values, by_gemma = rejected_estimates({i: info[i] for i in shown}, ref, draw["final_data_labels"], precision)
    values.update({"rejected_reviewers_used": {"value": len(reviewers)}, "rejected_shown": {"value": len(shown)},
                   "rejected_with_reference": {"value": len(ref)}})
    return values, by_gemma


def _cell_rates(ref: dict[str, str], items: list[str]) -> tuple[int, int, int]:
    """(decided, unmarked crossings, crossings at a facility) among items with a reference."""
    c = Counter(ref[i] for i in items if i in ref)
    return c["confirmed"] + c["not_crossing"] + c["at_facility"], c["confirmed"], c["at_facility"]


def rejected_point(info: dict[str, dict], ref: dict[str, str], cells: dict[str, list[str]], labels: dict,
                   precision: float) -> dict[str, float]:
    """The weighted estimates of task E from the items of each cell (see the module's docstring)."""
    size = {cell: int(info[items[0]]["N_cell"]) for cell, items in cells.items() if items}
    label = {cell: info[items[0]]["label"] for cell, items in cells.items() if items}
    share = {}
    for cell, items in cells.items():
        d, k, a = _cell_rates(ref, items)
        share[cell] = (k / d, a / d) if d else (float("nan"), float("nan"))
    out = {}
    groups = {"all": list(size)} | {lab: [c for c in size if label[c] == lab] for lab in sorted(set(label.values()))}
    for name, group in groups.items():
        known = [c for c in group if np.isfinite(share[c][0])]
        mass = sum(size[c] for c in known)
        out[f"miss_unmarked_{name}"] = sum(size[c] * share[c][0] for c in known) / mass if mass else float("nan")
        out[f"miss_at_facility_{name}"] = sum(size[c] * share[c][1] for c in known) / mass if mass else float("nan")
        out[f"cells_without_decided_{name}"] = len(group) - len(known)
    step = [c for c in size if label[c] != "COMPLIANT" and np.isfinite(share[c][0])]
    comp = [c for c in size if label[c] == "COMPLIANT" and np.isfinite(share[c][0])]
    missed_u = sum(size[c] * share[c][0] for c in step)
    missed_m = sum(size[c] * share[c][1] for c in step)
    u_true = int(labels.get("JAYWALKING", 0)) * precision
    m_share = sum(size[c] * share[c][1] for c in comp) / sum(size[c] for c in comp) if comp else float("nan")
    m_true = int(labels.get("COMPLIANT", 0)) * m_share
    r_u = u_true / (u_true + missed_u) if u_true + missed_u else float("nan")
    r_m = m_true / (m_true + missed_m) if m_true + missed_m else float("nan")
    out.update({"missed_unmarked_by_crossing_step": missed_u, "missed_at_facility_by_crossing_step": missed_m,
                "unmarked_true_found": u_true, "at_facility_true_found": m_true,
                "stage2_recall_unmarked": r_u, "stage2_recall_at_facility": r_m,
                "stage2_recall_ratio": r_u / r_m if r_m else float("nan")})
    return out


def rejected_estimates(info: dict[str, dict], ref: dict[str, str], labels: dict, precision: float,
                       draws: int = DRAWS, seed: int = SEED) -> tuple[dict, dict]:
    """Values of task E (point, bootstrap interval within cells, Wilson per cell) and, exploratory, the unweighted
    shares by the second audit model's third. info: the shown items' rows of rejected_sample.csv."""
    cells = defaultdict(list)
    for i in sorted(info):
        cells[info[i]["cell"]].append(i)
    point = rejected_point(info, ref, cells, labels, precision)
    rng = random.Random(seed)
    boot = defaultdict(list)
    for _ in range(draws):
        sample = {c: [rng.choice(items) for _ in items] for c, items in cells.items()}
        renamed, rinfo, rref = {}, {}, {}
        for c, items in sample.items():  # the same item may be drawn twice: give each draw its own name
            renamed[c] = [f"{i}#{n}" for n, i in enumerate(items)]
            for i, j in zip(items, renamed[c]):
                rinfo[j] = info[i]
                if i in ref:
                    rref[j] = ref[i]
        for k, v in rejected_point(rinfo, rref, renamed, labels, precision).items():
            if np.isfinite(v):
                boot[k].append(v)
    values = {}
    for k, v in point.items():
        b = sorted(boot.get(k, []))
        low, high = (b[int(0.025 * len(b))], b[int(0.975 * len(b)) - 1]) if len(b) >= 40 else (np.nan, np.nan)
        values[f"rejected_{k}"] = {"value": v, "low": low, "high": high, "n": sum(1 for i in info if i in ref)}
        if k == "stage2_recall_ratio" and b:
            below = sum(x < 1 for x in b) / len(b)  # two-sided bootstrap P of rho_2 = 1
            values["rejected_stage2_recall_ratio_p"] = {"value": min(1.0, 2 * min(below, 1 - below)), "n": len(b)}
    for c, items in sorted(cells.items()):
        d, k, a = _cell_rates(ref, items)
        name = c.replace("|", "_").lower()
        values[f"rejected_cell_{name}_items"] = {"value": len(items)}
        values[f"rejected_cell_{name}_weight"] = {"value": float(info[items[0]]["weight"])}
        values[f"rejected_cell_{name}_miss_unmarked"] = rate(k, d)
        values[f"rejected_cell_{name}_miss_at_facility"] = rate(a, d)
    by_gemma = {}
    for third in THIRDS:
        items = [i for i in info if info[i].get("third_gemma") == third]
        d, k, a = _cell_rates(ref, items)
        by_gemma[third] = {"unmarked": rate(k, d), "at_facility": rate(a, d)}
    return values, by_gemma


def weighted_shares(labels: dict[str, str], info: dict[str, dict], draws: int = 2000,
                    seed: int = 0) -> dict[str, tuple[float, float, float]]:
    """The mean of the countries' shares wrong and the share weighted by the labels each item stands for (labels in
    its country / items drawn there), with a 95% stratified bootstrap interval: the estimates, draws and seed of
    score_review.marking_estimates, unrounded."""
    decided = {i: v == "wrong" for i, v in labels.items() if v in ("wrong", "confirmed")}
    drawn = Counter(r["country"] for r in info.values())

    def estimate(items: list[str]) -> tuple[float, float]:
        by_country = defaultdict(list)
        for i in items:
            by_country[info[i]["country"]].append(decided[i])
        mean = sum(sum(v) / len(v) for v in by_country.values()) / len(by_country)
        weight = [int(info[i]["labels_in_country"]) / drawn[info[i]["country"]] for i in items]
        return mean, sum(w * decided[i] for w, i in zip(weight, items)) / sum(weight)

    items = sorted(decided)
    mean, weighted = estimate(items)
    strata = defaultdict(list)
    for i in items:
        strata[info[i]["stratum"]].append(i)
    rng = random.Random(seed)
    means, weights = [], []
    for _ in range(draws):
        m, w = estimate([rng.choice(group) for group in strata.values() for _ in group])
        means.append(m)
        weights.append(w)

    def interval(v: list[float]) -> tuple[float, float]:
        v = sorted(v)
        return v[int(0.025 * len(v))], v[int(0.975 * len(v)) - 1]

    return {"mean_over_countries": (mean, *interval(means)), "label_weighted": (weighted, *interval(weights))}


def _law_raters(rows: list[dict]) -> dict[str, dict[tuple, str]]:
    raters = defaultdict(dict)
    for r in rows:
        if r["answer"]:
            raters[r["rater"]][(r["claim_id"], r["condition"])] = r["answer"]
    return dict(raters)


# ---------------------------------------------------------------- part label_forms

def measured(path: Path) -> dict:
    return {r["key"]: r for r in pd.read_csv(path).to_dict("records")}


def points(v: dict, key: str) -> dict[str, float]:
    return {"measured": float(v[key]["value"]), "low": float(v[key]["low"]), "high": float(v[key]["high"])}


def marking_rates(v: dict, answers: Path) -> tuple[dict, dict]:
    """The shares f of wrong "at a marking" labels that forms C and D take (the share of all labels, weighted by
    the labels each item stands for; and the unweighted share of the stratified sample), and per country the share
    of its stratum (marking/marking_allocation.csv)."""
    fs, by_stratum = {}, {}
    stratum = {r["country"]: r["stratum"] for r in read(answers / "marking" / "marking_allocation.csv")}
    for name, key in (("f_no_facility", "marking_share_no_facility"), ("f_wrong", "marking_share_wrong")):
        fs[f"{name}_label_weighted"] = points(v, f"{key}_label_weighted")
        fs[f"{name}_unweighted"] = points(v, key)
        strata = {s: float(v[f"{key}_stratum_{s}"]["value"]) for s in sorted(set(stratum.values()))}
        by_stratum[name] = {c: strata[s] for c, s in stratum.items()} | {"_strata": strata}
    return fs, by_stratum


def label_forms(args) -> None:
    from label_error_extra_forms import apply_form_e, apply_form_f_linear
    from primary_analysis import AUDITS, locality_sample, logit_h
    from primary_followup import apply_form, estimates, pooled_psi
    warnings.simplefilter("ignore")
    v = measured(args.output_dir / "hand_check_values.csv")
    gn, gm = points(v, "claims_share_not_crossing"), points(v, "claims_share_at_facility")
    fs, by_stratum = marking_rates(v, args.answers)
    rows = []

    def add(audit, form, point, parameters, kind, d, unclipped=None):
        r = {"audit_model": audit, "form": form, "point": point, **parameters, "target": kind, "n": len(d)}
        try:
            r.update(estimates(d, kind))
            if unclipped is not None:  # form F: points from the unclipped linear correction only
                r = {k: val for k, val in r.items() if not k.startswith("beta")}
            if kind == "country_plain" and unclipped is None:
                r.update(pooled_psi(d))
        except Exception as error:  # noqa: BLE001
            r["error"] = str(error)
        rows.append(r)

    for audit in AUDITS:
        t = pd.read_csv(args.countries.format(audit=audit))
        t["u"] = t.unmarked / t.judged
        t["x"] = logit_h(t.none, t.windows)
        locs = pd.read_csv(args.localities.format(audit=audit))
        targets = {"country_plain": t, "country_controls": t.dropna(subset=["log_gdp", "urban_pct",
                                                                            "traffic_mortality"]),
                   "within": locality_sample(locs, 1)}
        third = thirds(t)
        se, sp = points(v, f"audit_{audit}_sensitivity_none"), points(v, f"audit_{audit}_specificity_none")
        by_third = {th: (float(v[f"audit_{audit}_sensitivity_none_{th}_third"]["value"]),
                         float(v[f"audit_{audit}_specificity_none_{th}_third"]["value"])) for th in THIRDS}
        for kind, d in targets.items():
            add(audit, "none", "uncorrected", {}, kind, d)
            for point in ("measured", "low", "high"):
                dd, clipped = apply_form_e(d, "E_constant", gn[point], gm[point])
                add(audit, "E_constant", point, {"g_n": gn[point], "g_m": gm[point], "clipped": clipped}, kind, dd)
                dd = apply_form_f_linear(d, se[point], sp[point])
                add(audit, "F", point, {"se": se[point], "sp": sp[point]}, kind, dd, unclipped=True)
                for fname, f in fs.items():
                    for form in ("C", "D"):
                        dd, clipped, _ = apply_form(d, form, f[point], np.nan)
                        add(audit, f"{form}_{fname}", point, {"f": f[point], "clipped": clipped}, kind, dd)
            for fname, rates in by_stratum.items():  # form C with the share of each stratum in its countries
                f = np.array([rates.get(c, np.nan) for c in d.country])
                dd, clipped, _ = apply_form(d[np.isfinite(f)], "C", f[np.isfinite(f)], np.nan)
                par = {"f": json.dumps(rates["_strata"]), "clipped": clipped}
                add(audit, f"C_{fname}_by_stratum", "measured", par, kind, dd)
            th = np.array([third.get(c, "middle") for c in d.country])
            dd = apply_form_f_linear(d, np.array([by_third[x][0] for x in th]), np.array([by_third[x][1] for x in th]))
            add(audit, "F_by_third", "measured", {"se": json.dumps({k: x[0] for k, x in by_third.items()}),
                                                  "sp": json.dumps({k: x[1] for k, x in by_third.items()})},
                kind, dd, unclipped=True)
    res = pd.DataFrame(rows)
    res["key"] = [f"{r.audit_model}|{r.form}|{r.point}|{r.target}" for r in res.itertuples()]
    for col, bench in (("beta_low", 0), ("pp_low", 0)):
        if col in res:
            res[f"{col.split('_')[0]}_ci_includes_0"] = res[col] <= bench
    if "psi_low" in res:
        res["psi_ci_includes_1"] = res.psi_low <= 1
    res.to_csv(args.output_dir / "label_forms_measured.csv", index=False)
    if args.osm:
        map_forms(args, gn, gm, fs, by_stratum)
    print(res[["key", *[c for c in ("beta", "beta_low", "beta_high", "pp", "pp_low", "pp_high", "psi")
                        if c in res]]].to_string(), flush=True)


def map_forms(args, gn: dict, gm: dict, fs: dict, by_stratum: dict) -> None:
    from label_error_extra_forms import apply_form_e
    from map_label_error import TARGETS, apply_form, data, slope, table_for
    from primary_analysis import AUDITS
    tables, fits = data(argparse.Namespace(osm=args.osm, localities=Path(args.map_localities),
                                           country_table=args.country_table, mapping=args.mapping))
    rows = []
    for target in TARGETS:
        for form in ("E_constant", *[f"{x}_{name}" for name in fs for x in ("C", "D")], *[
                f"C_{name}_by_stratum" for name in by_stratum]):
            audits = AUDITS if (form.startswith("D") or target.startswith("countries")) else ("any",)
            for audit in audits:
                d0 = table_for(tables, fits, target, "qwen" if audit == "any" else audit)
                for point in ("measured", "low", "high"):
                    if form.endswith("_by_stratum"):
                        if point != "measured":
                            continue
                        rates = by_stratum[form[2:-len("_by_stratum")]]
                        f = np.array([rates.get(c, np.nan) for c in d0.country])
                        d, clipped, _ = apply_form(d0[np.isfinite(f)], "C", f[np.isfinite(f)], np.nan)
                        par = {"f": json.dumps(rates["_strata"])}
                    elif form == "E_constant":
                        d, clipped = apply_form_e(d0, form, gn[point], gm[point])
                        par = {"g_n": gn[point], "g_m": gm[point]}
                    else:
                        f = fs[form[2:]][point]
                        d, clipped, _ = apply_form(d0, form[0], f, np.nan)
                        par = {"f": f}
                    r = {"target": target, "audit_model": audit, "form": form, "point": point, **par,
                         "clipped": clipped}
                    try:
                        r.update(slope(d, target))
                    except Exception as error:  # noqa: BLE001
                        r["error"] = str(error)
                    rows.append(r)
            if form == "E_constant":
                for audit in (AUDITS if target.startswith("countries") else ("any",)):
                    d0 = table_for(tables, fits, target, "qwen" if audit == "any" else audit)
                    rows.append({"target": target, "audit_model": audit, "form": "none", "point": "uncorrected",
                                 **slope(d0, target)})
    res = pd.DataFrame(rows)
    res["key"] = [f"{r.target}|{r.audit_model}|{r.form}|{r.point}" for r in res.itertuples()]
    res["ci_includes_0"] = (res.low <= 0) & (res.high >= 0)
    res.to_csv(args.output_dir / "map_label_forms_measured.csv", index=False)


# ---------------------------------------------------------------- part form_f_model

def form_f_model(args) -> None:
    v = measured(args.output_dir / "hand_check_values.csv")
    a = args.audit_model
    se, sp = points(v, f"audit_{a}_sensitivity_none"), points(v, f"audit_{a}_specificity_none")
    folder = args.output_dir / "form_f_model"
    rows = []
    for point in ("measured", "low", "high"):
        cmd = [sys.executable, str(CROWD / "label_error_form_f_model.py"), "--se", repr(se[point]),
               "--sp", repr(sp[point]), "--audit-model", a, "--windows", str(args.windows), "--summaries",
               *map(str, args.summaries), "--output-dir", str(folder)]
        if args.reference:
            cmd += ["--reference", str(args.reference)]
        if args.model_warmup:  # shorter chains, for a test of the code only
            cmd += ["--warmup", str(args.model_warmup), "--draws", str(args.model_draws)]
        print(" ".join(cmd[:8]), flush=True)
        subprocess.run(cmd, check=True)
        result = json.loads((folder / f"form_f_model_{a}_se{se[point]:g}_sp{sp[point]:g}.json").read_text())
        row = {"audit_model": a, "point": point, "se": se[point], "sp": sp[point]}
        for which in ("between", "within"):
            r = result[f"{which}_per_10_points"]
            row.update({f"{which}_{k}": r[k] for k in r if not isinstance(r[k], (list, dict))})
            for k, val in r.items():
                if isinstance(val, list) and len(val) == 2:
                    row[f"{which}_{k}_low"], row[f"{which}_{k}_high"] = val
        for which in ("between", "within"):
            r = result.get("uncorrected", {}).get(f"{which}_per_10_points", {})
            for k, val in r.items():
                if not isinstance(val, (list, dict)):
                    row[f"uncorrected_{which}_{k}"] = val
                elif isinstance(val, list) and len(val) == 2:
                    row[f"uncorrected_{which}_{k}_low"], row[f"uncorrected_{which}_{k}_high"] = val
        row["minutes"] = result["minutes"]
        row["diagnostics"] = json.dumps(result["diagnostics"])
        rows.append(row)
    pd.DataFrame(rows).to_csv(args.output_dir / f"form_f_model_{a}.csv", index=False)
    print(pd.DataFrame(rows).drop(columns="diagnostics").to_string(), flush=True)


def kept(values: list[str] | None) -> dict[str, str]:
    return dict(v.split("=", 1) for v in values or [])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--part", choices=["scores", "label_forms", "form_f_model"], required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--answers", type=Path)
    p.add_argument("--reviewers", nargs="+", default=["1"])
    p.add_argument("--reference-rule", choices=["majority", "adjudicated"], default="majority")
    p.add_argument("--adjudicator", default="5", help="the reviewer of task F (adjudicated rule)")
    p.add_argument("--kept-answers", nargs="*", help="ID=FILE: claim ids whose answer was kept on a replaced clip")
    p.add_argument("--records", type=Path, nargs="*", help="install records of the form (install_*.csv)")
    p.add_argument("--track-kind", type=Path)
    p.add_argument("--release", type=Path, help="the release folder of the run (audit_qwen.csv, audit_gemma.csv)")
    p.add_argument("--countries", help="A1_countries_{audit}.csv")
    p.add_argument("--localities", help="J_localities_primary_{audit}.csv")
    p.add_argument("--where-claims", type=Path, help="answers_table.csv of the where coding of the claims")
    p.add_argument("--measures", type=Path, help="country measures (wb_income_group)")
    p.add_argument("--osm", type=Path, help="OpenStreetMap locality measures (map-based slopes)")
    p.add_argument("--map-localities", help="J_localities_primary_qwen.csv for the map-based slopes")
    p.add_argument("--country-table", help="D_countries_{audit}.csv")
    p.add_argument("--mapping", type=Path, default=Path("mapping.csv"))
    p.add_argument("--audit-model", default="qwen")
    p.add_argument("--windows", type=Path)
    p.add_argument("--summaries", type=Path, nargs="*")
    p.add_argument("--reference", type=Path, help="J_multilevel.json of locality_multilevel.py")
    p.add_argument("--model-warmup", type=int, help="warmup of the chains (default: the model's); for tests")
    p.add_argument("--model-draws", type=int, default=1000)
    args = p.parse_args()
    args.kept_answers = kept(args.kept_answers)
    {"scores": scores, "label_forms": label_forms, "form_f_model": form_f_model}[args.part](args)


if __name__ == "__main__":
    main()
