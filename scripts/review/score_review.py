"""Score the two hand checks of the review form (scripts/review/review_server.py) against the pipeline and the audit.

Task A, claims: each unmarked-crossing claim of the validation sample (make_validation_sample.py) is, per reviewer,
  confirmed  q1 = yes (crosses the carriageway) and q2 = no (no zebra, signal or sign within about 10 m)
  wrong      q1 = no, or q2 = yes
  undecided  q1 = can't tell, or q2 = can't tell
Precision = confirmed / (confirmed + wrong), with a Wilson 95% interval, per reviewer, per continent and on the
claims both reviewers decided the same way (consensus). The two reviewers' agreement is Cohen's kappa on q1, on q2
(where both said yes to q1) and on the three-way label.

Task C, law (optional, --law-model and --law): each condition stage 3's model answered, reviewer against model, as
Cohen's kappa and agreement on yes/no (both decided), and the share of the model's decided answers a reviewer leaves
undecided; also between the reviewers.

Task D, marking (optional, --marking-sample and --marking): people stage 2 labelled as crossing at a zebra,
  signal or sign (make_marking_check.py), the same two questions as task A, per reviewer
  confirmed  q1 = yes and q2 = yes
  wrong      q1 = no, or q2 = no
  undecided  otherwise (q1 or q2 can't tell)
The share wrong = wrong / (confirmed + wrong), with a Wilson 95% interval, overall and per stratum (thirds of the
countries by the audited share of windows without a facility), per reviewer and on the items both reviewers decided
the same way (consensus); also the mean of the countries' shares and the share weighted by the number of labels
each item stands for (labels in its country / items drawn there), both with a 95% stratified bootstrap interval
(items resampled within strata, 2,000 draws, seed 0); agreement between the reviewers as for task A.

Two or three reviewers: a reviewer without answers is left out. Per reviewer and per pair as above. With three
reviewers who answered, a "group" entry adds Fleiss' kappa on the items all three answered and, for tasks A and D,
two consensus rules side by side: "all_agree" (every reviewer who answered the item gives the same label, at least
two answered) and "at_least_two_agree" (the label at least two reviewers gave). With two reviewers the pair's
"consensus" is the items both answered with the same label (both rules coincide there); the output is unchanged.

Task B, street audit: the reviewers' facility and demand answers against the VLM's (make_audit_check.py score):
kappa for "no facility", the four classes and demand, the share of the VLM's "none" a reviewer confirms, and the
agreement between the reviewers.

The exports come from the form's machine (direct only, not through the tunnel):
    curl -s localhost:8775/export/claims.csv > claims.csv; curl -s localhost:8775/export/audit.csv > audit.csv

    python scripts/review/score_review.py --claims-sample <validation>/sample.csv --claims claims.csv \
        --audit-sample <audit_check>/sample.csv --audit audit.csv --output docs/review_scores.json
    python scripts/review/score_review.py --marking-sample <marking_check>/marking_sample.csv \
        --marking marking.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "crowd"))

from make_audit_check import kappa  # noqa: E402


def read(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def wilson(k: int, n: int) -> list[float]:
    if not n:
        return [float("nan"), float("nan")]
    p, z = k / n, 1.96
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(centre - half, 3), round(centre + half, 3)]


def fleiss(ratings: list[list[str]]) -> tuple[float, int]:
    """Fleiss' kappa of items that each have the same number (>= 2) of ratings; (nan, 0) if none."""
    ratings = [r for r in ratings if len(r) >= 2]
    if not ratings or len({len(r) for r in ratings}) != 1:
        return float("nan"), 0
    m, n = len(ratings[0]), len(ratings)
    categories = sorted({c for r in ratings for c in r})
    p_items = [(sum(r.count(c) ** 2 for c in categories) - m) / (m * (m - 1)) for r in ratings]
    p_bar = sum(p_items) / n
    shares = [sum(r.count(c) for r in ratings) / (n * m) for c in categories]
    p_e = sum(x * x for x in shares)
    return ((p_bar - p_e) / (1 - p_e) if p_e < 1 else 1.0), n


def group_consensus(raters: dict, labeller, summarise) -> dict | None:
    """With three or more reviewers: Fleiss' kappa on the label and the two consensus rules."""
    names = sorted(raters)
    if len(names) < 3:
        return None
    items = sorted(set().union(*(set(raters[r]) for r in names)))
    labels = {i: [labeller(raters[r][i]) for r in names if i in raters[r]] for i in items}
    k, n = fleiss([labels[i] for i in items if len(labels[i]) == len(names)])
    all_agree = [v[0] for v in labels.values() if len(v) >= 2 and len(set(v)) == 1]
    majority = []
    for v in labels.values():
        top = max(set(v), key=v.count) if v else None
        if len(v) >= 2 and v.count(top) >= 2:
            majority.append(top)
    return {"reviewers": names, "all_answered": n, "fleiss_kappa_label": round(k, 3),
            "all_agree": summarise(all_agree), "at_least_two_agree": summarise(majority)}


def label(answer: dict) -> str:
    q1, q2 = answer.get("crosses_carriageway", ""), answer.get("crossing_facility_at_crossing", "")
    if q1 == "no" or (q1 == "yes" and q2 == "yes"):
        return "wrong"
    if q1 == "yes" and q2 == "no":
        return "confirmed"
    return "undecided" if q1 else ""


def precision(labels: list[str]) -> dict:
    confirmed, wrong = labels.count("confirmed"), labels.count("wrong")
    n = confirmed + wrong
    return {"answered": len(labels), "confirmed": confirmed, "wrong": wrong, "undecided": labels.count("undecided"),
            "precision": round(confirmed / n, 3) if n else None, "ci95": wilson(confirmed, n)}


def score_claims(sample: list[dict], rows: list[dict]) -> dict:
    continent = {r["claim_id"]: r["continent"] for r in sample}
    raters = defaultdict(dict)
    for r in rows:
        if r["claim_id"] in continent and label(r):
            raters[r["rater"]][r["claim_id"]] = r
    report = {"sample": len(sample)}
    for name, answers in sorted(raters.items()):
        by = defaultdict(list)
        for claim, answer in answers.items():
            by[continent[claim]].append(label(answer))
        report[name] = {**precision([label(a) for a in answers.values()]),
                        "by_continent": {c: precision(v) for c, v in sorted(by.items())}}
    names = sorted(raters)
    for i, left in enumerate(names):
        for right in names[i + 1:]:
            a, b = raters[left], raters[right]
            both = sorted(set(a) & set(b))
            pair = {"both_answered": len(both)}
            for key, field, keep in (
                    ("crosses", "crosses_carriageway", lambda c: True),
                    ("facility", "crossing_facility_at_crossing",
                     lambda c: a[c]["crosses_carriageway"] == b[c]["crosses_carriageway"] == "yes")):
                pairs = [(a[c][field], b[c][field]) for c in both if keep(c)
                         and "unclear" not in (a[c][field], b[c][field]) and a[c][field] and b[c][field]]
                k, agree, n = kappa(pairs)
                pair[f"{key}_kappa"], pair[f"{key}_agreement"], pair[f"{key}_n"] = round(k, 3), round(agree, 3), n
            k, agree, n = kappa([(label(a[c]), label(b[c])) for c in both])
            pair["label_kappa"], pair["label_agreement"] = round(k, 3), round(agree, 3)
            same = [label(a[c]) for c in both if label(a[c]) == label(b[c])]
            pair["consensus"] = precision(same)
            by = defaultdict(list)
            for c in both:
                if label(a[c]) == label(b[c]):
                    by[continent[c]].append(label(a[c]))
            pair["consensus_by_continent"] = {c: precision(v) for c, v in sorted(by.items())}
            report[f"{left} vs {right}"] = pair
    group = group_consensus(raters, label, precision)
    if group:
        report["group"] = group
    return report


def marking_label(answer: dict) -> str:
    q1, q2 = answer.get("crosses_carriageway", ""), answer.get("crossing_facility_at_crossing", "")
    if q1 == "no" or (q1 == "yes" and q2 == "no"):
        return "wrong"
    if q1 == "yes" and q2 == "yes":
        return "confirmed"
    return "undecided" if q1 else ""


def share_wrong(labels: list[str]) -> dict:
    confirmed, wrong = labels.count("confirmed"), labels.count("wrong")
    n = confirmed + wrong
    return {"answered": len(labels), "confirmed": confirmed, "wrong": wrong, "undecided": labels.count("undecided"),
            "share_wrong": round(wrong / n, 3) if n else None, "ci95": wilson(wrong, n)}


def marking_estimates(labels: dict[str, str], info: dict[str, dict], draws: int = 2000, seed: int = 0) -> dict:
    """Mean of the countries' shares wrong and the label-weighted share, with a stratified bootstrap interval."""
    decided = {i: v == "wrong" for i, v in labels.items() if v in ("wrong", "confirmed")}
    drawn = defaultdict(int)
    for row in info.values():
        drawn[row["country"]] += 1

    def estimate(items: list[str]) -> tuple[float, float]:
        by_country = defaultdict(list)
        for i in items:
            by_country[info[i]["country"]].append(decided[i])
        mean = sum(sum(v) / len(v) for v in by_country.values()) / len(by_country) if by_country else float("nan")
        weight = [int(info[i]["labels_in_country"]) / drawn[info[i]["country"]] for i in items]
        total = sum(weight)
        weighted = sum(w * decided[i] for w, i in zip(weight, items)) / total if total else float("nan")
        return mean, weighted

    items = sorted(decided)
    mean, weighted = estimate(items)
    strata = defaultdict(list)
    for i in items:
        strata[info[i]["stratum"]].append(i)
    rng = random.Random(seed)
    means, weights = [], []
    for _ in range(draws if items else 0):
        sample = [rng.choice(group) for group in strata.values() for _ in group]
        m, w = estimate(sample)
        means.append(m)
        weights.append(w)

    def interval(values: list[float]) -> list[float]:
        if not values:
            return [float("nan"), float("nan")]
        values = sorted(values)
        return [round(values[int(0.025 * len(values))], 3), round(values[int(0.975 * len(values)) - 1], 3)]

    return {"decided": len(items), "countries": len({info[i]["country"] for i in items}),
            "mean_over_countries": round(mean, 3) if items else None, "mean_over_countries_ci95": interval(means),
            "label_weighted": round(weighted, 3) if items else None, "label_weighted_ci95": interval(weights)}


def score_marking(sample: list[dict], rows: list[dict]) -> dict:
    info = {r["claim_id"]: r for r in sample}
    raters = defaultdict(dict)
    for r in rows:
        if r["claim_id"] in info and marking_label(r):
            raters[r["rater"]][r["claim_id"]] = r

    def summary(labels: dict[str, str]) -> dict:
        by = defaultdict(list)
        for item, value in labels.items():
            by[info[item]["stratum"]].append(value)
        return {**share_wrong(list(labels.values())),
                "by_stratum": {s: share_wrong(v) for s, v in sorted(by.items())},
                **marking_estimates(labels, info)}

    report = {"sample": len(sample)}
    for name, answers in sorted(raters.items()):
        report[name] = summary({i: marking_label(a) for i, a in answers.items()})
    names = sorted(raters)
    for i, left in enumerate(names):
        for right in names[i + 1:]:
            a, b = raters[left], raters[right]
            both = sorted(set(a) & set(b))
            pair = {"both_answered": len(both)}
            for key, field, keep in (
                    ("crosses", "crosses_carriageway", lambda c: True),
                    ("facility", "crossing_facility_at_crossing",
                     lambda c: a[c]["crosses_carriageway"] == b[c]["crosses_carriageway"] == "yes")):
                pairs = [(a[c][field], b[c][field]) for c in both if keep(c)
                         and "unclear" not in (a[c][field], b[c][field]) and a[c][field] and b[c][field]]
                k, agree, n = kappa(pairs)
                pair[f"{key}_kappa"], pair[f"{key}_agreement"], pair[f"{key}_n"] = round(k, 3), round(agree, 3), n
            k, agree, n = kappa([(marking_label(a[c]), marking_label(b[c])) for c in both])
            pair["label_kappa"], pair["label_agreement"] = round(k, 3), round(agree, 3)
            pair["consensus"] = summary({c: marking_label(a[c]) for c in both
                                         if marking_label(a[c]) == marking_label(b[c])})
            report[f"{left} vs {right}"] = pair
    group = group_consensus(raters, marking_label, share_wrong)
    if group:
        report["group"] = group
    return report


def score_audit(sample: list[dict], rows: list[dict]) -> dict:
    vlm = {r["window_id"]: r for r in sample}
    raters = defaultdict(dict)
    for r in rows:
        if r["window_id"] in vlm and r["crossing_facility"]:
            raters[r["rater"]][r["window_id"]] = r

    def compare(a: dict, b: dict) -> dict:
        shared = [w for w in a if w in b and "unclear" not in (a[w]["crossing_facility"], b[w]["crossing_facility"])]
        k2, p2, n = kappa([(a[w]["crossing_facility"] == "none", b[w]["crossing_facility"] == "none") for w in shared])
        k4, p4, _ = kappa([(a[w]["crossing_facility"], b[w]["crossing_facility"]) for w in shared])
        demand = [(a[w]["crossing_demand"], b[w]["crossing_demand"]) for w in a if w in b
                  and a[w]["crossing_demand"] in ("yes", "no") and b[w]["crossing_demand"] in ("yes", "no")]
        kd, pd_, nd = kappa(demand)
        return {"n": n, "no_facility_kappa": round(k2, 3), "no_facility_agreement": round(p2, 3),
                "four_class_kappa": round(k4, 3), "four_class_agreement": round(p4, 3),
                "demand_kappa": round(kd, 3), "demand_agreement": round(pd_, 3), "demand_n": nd}

    model = {w: {"crossing_facility": v["vlm_facility"], "crossing_demand": v["vlm_demand"]} for w, v in vlm.items()}
    report = {"sample": len(sample)}
    for name, answers in sorted(raters.items()):
        result = compare(answers, model)
        coded_none = [w for w in answers if vlm[w]["vlm_facility"] == "none"
                      and answers[w]["crossing_facility"] != "unclear"]
        kept = sum(answers[w]["crossing_facility"] == "none" for w in coded_none)
        result["vlm_none_confirmed"] = round(kept / len(coded_none), 3) if coded_none else None
        result["vlm_none_confirmed_ci95"] = wilson(kept, len(coded_none))
        result["answered"] = len(answers)
        report[f"{name} vs VLM"] = result
    names = sorted(raters)
    for i, left in enumerate(names):
        for right in names[i + 1:]:
            report[f"{left} vs {right}"] = compare(raters[left], raters[right])
    if len(names) >= 3:
        def facility(row: dict) -> str:
            return row["crossing_facility"]

        shared = [w for w in set().union(*map(set, raters.values()))
                  if all(w in raters[r] and raters[r][w]["crossing_facility"] != "unclear" for r in names)]
        k4, n = fleiss([[facility(raters[r][w]) for r in names] for w in shared])
        k2, _ = fleiss([[str(facility(raters[r][w]) == "none") for r in names] for w in shared])
        report["group"] = {"reviewers": names, "n": n, "four_class_fleiss_kappa": round(k4, 3),
                           "no_facility_fleiss_kappa": round(k2, 3)}
    return report


def score_law(model_rows: list[dict], rows: list[dict]) -> dict:
    model = {(r["claim_id"], r["condition"]): r["model"].lower() for r in model_rows}
    raters = defaultdict(dict)
    for r in rows:
        if (r["claim_id"], r["condition"]) in model and r["answer"]:
            raters[r["rater"]][(r["claim_id"], r["condition"])] = r["answer"]
    report = {"conditions": len(model), "claims": len({c for c, _ in model})}
    decided = ("yes", "no")
    for name, answers in sorted(raters.items()):
        pairs = [(a, model[k]) for k, a in answers.items() if a in decided and model[k] in decided]
        k, agree, n = kappa(pairs)
        left = [k2 for k2, a in answers.items() if model[k2] in decided and a not in decided]
        report[f"{name} vs model"] = {"answered": len(answers), "n": n, "kappa": round(k, 3),
                                      "agreement": round(agree, 3), "ci95_agreement": wilson(round(agree * n), n),
                                      "model_decided_reviewer_unclear": len(left)}
    names = sorted(raters)
    for i, left in enumerate(names):
        for right in names[i + 1:]:
            a, b = raters[left], raters[right]
            pairs = [(a[k], b[k]) for k in a if k in b and a[k] in decided and b[k] in decided]
            k, agree, n = kappa(pairs)
            report[f"{left} vs {right}"] = {"n": n, "kappa": round(k, 3), "agreement": round(agree, 3)}
    if len(names) >= 3:
        shared = [k2 for k2 in model if all(raters[r].get(k2) in decided for r in names)]
        k, n = fleiss([[raters[r][k2] for r in names] for k2 in shared])
        report["group"] = {"reviewers": names, "n": n, "fleiss_kappa": round(k, 3)}
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--claims-sample", type=Path)
    parser.add_argument("--claims", type=Path, help="the form's claims export")
    parser.add_argument("--audit-sample", type=Path)
    parser.add_argument("--audit", type=Path, help="the form's audit export")
    parser.add_argument("--law-model", type=Path, help="law_model.csv from make_law_check.py")
    parser.add_argument("--law", type=Path, help="the form's law export")
    parser.add_argument("--marking-sample", type=Path, help="marking_sample.csv from make_marking_check.py")
    parser.add_argument("--marking", type=Path, help="the form's marking export")
    parser.add_argument("--output", type=Path)
    arguments = parser.parse_args()
    report = {}
    if arguments.claims_sample and arguments.claims:
        report["claims"] = score_claims(read(arguments.claims_sample), read(arguments.claims))
    if arguments.audit_sample and arguments.audit:
        report["audit"] = score_audit(read(arguments.audit_sample), read(arguments.audit))
    if arguments.law_model and arguments.law:
        report["law"] = score_law(read(arguments.law_model), read(arguments.law))
    if arguments.marking_sample and arguments.marking:
        report["marking"] = score_marking(read(arguments.marking_sample), read(arguments.marking))
    text = json.dumps(report, indent=1, ensure_ascii=False)
    if arguments.output:
        arguments.output.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
