"""Agreement between two reviewers of the review form, per task, and how complete each reviewer's answers are.

For each task (claims, audit, law, marking) and each of the two reviewers: items answered (any answer saved), items
complete (the form's rule: every question asked was answered; for claims and marking q2 is not asked when q1 is no or
can't tell), and the time of the last save. On the items both reviewers decided, raw agreement (Wilson 95% interval)
and Cohen's kappa (bootstrap 95% interval over items, hand_check.py's seed and draws), and the pairs on which they
disagree. Labels as in hand_check.py:
  claims   class confirmed / not_crossing / at_facility (undecided left out); also q1 (crosses, yes / no)
  marking  class confirmed / not_crossing / no_facility (undecided left out)
  audit    facility class none / marked / signalised / other ("can't tell" left out); "no facility" (none against the
           rest); crossing demand yes / no
  law      each condition yes / no

    uv run --no-project -p 3.12 --with 'pandas>=3' --with statsmodels --with scipy python \\
        scripts/review/reviewer_agreement.py --answers DIR --reviewers 1 3 --output-dir OUT
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from hand_check import (DRAWS, KEY, SEED, TASKS, _law_raters, by_rater, claim_class, exports, kappa_interval,
                        marking_class, rate, rater, read)


def completeness(folder: Path, task: str, reviewer: str) -> dict:
    """Items answered and complete (the form's rule) and the last save of one reviewer."""
    sample = read(folder / task / "sample.csv")
    path = folder / f"answers_{task}_reviewer_{reviewer}.json"
    answers = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    answered = complete = 0
    conditions = answered_conditions = 0
    for item in sample:
        e = answers.get(item[KEY[task]], {})
        if task == "law":
            names = [c for c, _ in json.loads(item["conditions"])]
            conditions += len(names)
            answered_conditions += sum(1 for c in names if e.get(c))
            answered += any(e.get(c) for c in names)
            complete += all(e.get(c) for c in names)
        else:
            fields = ("q1", "q2")
            answered += any(e.get(f) for f in fields)
            if task in ("claims", "marking") and e.get("q1") in ("no", "unclear"):
                complete += 1
            else:
                complete += bool(e.get("q1")) and bool(e.get("q2"))
    times = [e.get("time", "") for e in answers.values() if isinstance(e, dict) and e.get("time")]
    out = {"items": len(sample), "answered": answered, "complete": complete, "last_save": max(times, default="")}
    if task == "law":
        out.update({"conditions": conditions, "conditions_answered": answered_conditions})
    return out


def pair_measures(a: dict, b: dict, labels: tuple[str, ...], rng: np.random.Generator) -> dict:
    """Agreement and kappa on the items both gave one of labels; the disagreeing pairs; items only one decided."""
    both = sorted(k for k in set(a) & set(b) if a[k] in labels and b[k] in labels)
    pairs = [(a[k], b[k]) for k in both]
    first_only = sum(1 for k in a if a[k] in labels and b.get(k) not in labels)
    second_only = sum(1 for k in b if b[k] in labels and a.get(k) not in labels)
    return {"n_both_decided": len(pairs), "agreement": rate(sum(x == y for x, y in pairs), len(pairs)),
            "kappa": kappa_interval(pairs, rng),
            "disagreements": {f"{x} / {y}": c
                              for (x, y), c in sorted(Counter(p for p in pairs if p[0] != p[1]).items())},
            "table": {f"{x} / {y}": c for (x, y), c in sorted(Counter(pairs).items())},
            "decided_by_first_only": first_only, "decided_by_second_only": second_only}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--answers", type=Path, required=True)
    p.add_argument("--reviewers", nargs=2, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    args = p.parse_args()
    first, second = args.reviewers
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.Generator(np.random.PCG64(SEED))
    paths = exports(args.answers, {t: [first, second] for t in TASKS}, out / "exports")
    rows = {t: read(paths[t]) for t in TASKS}
    one, two = rater(first), rater(second)
    report = {"reviewers": [first, second], "seed": SEED, "bootstrap_draws": DRAWS,
              "completeness": {t: {r: completeness(args.answers, t, r) for r in (first, second)} for t in TASKS}}

    cls = by_rater(rows["claims"], "claim_id",
                   lambda r: claim_class(r["crosses_carriageway"], r["crossing_facility_at_crossing"]))
    q1 = by_rater(rows["claims"], "claim_id", lambda r: r["crosses_carriageway"])
    mk = by_rater(rows["marking"], "claim_id",
                  lambda r: marking_class(r["crosses_carriageway"], r["crossing_facility_at_crossing"]))
    fac = by_rater(rows["audit"], "window_id", lambda r: r["crossing_facility"])
    none = {k: {w: ("none" if v == "none" else "facility") if v != "unclear" else v for w, v in d.items()}
            for k, d in fac.items()}
    dem = by_rater(rows["audit"], "window_id", lambda r: r["crossing_demand"])
    law = _law_raters(rows["law"])
    get = lambda d, r: d.get(r, {})  # noqa: E731
    report["agreement"] = {
        "claims_class": pair_measures(get(cls, one), get(cls, two), ("confirmed", "not_crossing", "at_facility"), rng),
        "claims_q1": pair_measures(get(q1, one), get(q1, two), ("yes", "no"), rng),
        "audit_facility_four_classes": pair_measures(get(fac, one), get(fac, two),
                                                     ("none", "marked", "signalised", "other"), rng),
        "audit_no_facility": pair_measures(get(none, one), get(none, two), ("none", "facility"), rng),
        "audit_demand": pair_measures(get(dem, one), get(dem, two), ("yes", "no"), rng),
        "law_conditions": pair_measures({f"{c}|{k}": v for (c, k), v in get(law, one).items()},
                                        {f"{c}|{k}": v for (c, k), v in get(law, two).items()}, ("yes", "no"), rng),
        "marking_class": pair_measures(get(mk, one), get(mk, two), ("confirmed", "not_crossing", "no_facility"), rng),
    }
    (out / "reviewer_agreement.json").write_text(json.dumps(report, indent=1, default=float) + "\n", encoding="utf-8")
    for task, c in report["completeness"].items():
        print("completeness", task, c, flush=True)
    for name, m in report["agreement"].items():
        a, k = m["agreement"], m["kappa"]
        print(f"agreement {name}: n {m['n_both_decided']},"
              f" agreement {a['value']:.3f} ({a['low']:.3f}-{a['high']:.3f}),"
              f" kappa {k['value']:.3f} ({k['low']:.3f}-{k['high']:.3f}); disagreements {m['disagreements']};"
              f" decided by reviewer {first} only {m['decided_by_first_only']}, by reviewer {second} only"
              f" {m['decided_by_second_only']}", flush=True)


if __name__ == "__main__":
    main()
