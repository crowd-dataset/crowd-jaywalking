"""The coding model's `crossed` on the hand check's claims against the reviewers' first question of the claim task.

Specified before any reviewer answer was read; to be run only when the evaluation is declared complete.
Model (spike/where_prompt.py, frozen wording; MODEL-CODED): not on a road (crossed = not_a_road) against on a road
(car_road, side_road); the model's cannot_tell is reported as its own column and left out of the statistics.
Reviewer: question 1, "Does the person in the red box cross the carriageway?": no against yes; "can't tell"
(unclear) is its own row and left out of the statistics; unanswered items are counted and left out.
Per reviewer, and for the answers two reviewers share (for each pair, the claims both answered with the same yes or
no): the 3 x 3 table (reviewer yes / no / can't tell x model on road / not on road / cannot tell); sensitivity =
P(model not on road | reviewer no); specificity = P(model on road | reviewer yes); Cohen's kappa of the 2 x 2 part
with a 95% percentile interval from a bootstrap over claims (2,000 draws, PCG64 seed 20261210); for all claims and
by World Bank income group of the claim's country. Both coding models (primary first). No threshold is attached.

Inputs: the coding job's answers_table.csv (item_id = claim_id, model, crossed, error), the form's export of the
claim task (claim_id, rater, crosses_carriageway, crossing_facility_at_crossing, comment; as review_server.py's
export_csv writes it), the claims' sample.csv (claim_id, country) and the country measures (wb_income_group).

    uv run --no-project -p 3.12 --with numpy python scripts/crowd/where_claims_compare.py ANSWERS EXPORT OUT
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from where_dev_tables import kappa  # noqa: E402

HOME = Path.home() / "crowd-jaywalking-results"
REPO = Path(__file__).resolve().parents[2]
MODELS = ("qwen3.8-27b", "gemma4-31b")
SEED, DRAWS = 20261210, 2000
INCOME = ["Low income", "Lower middle income", "Upper middle income", "High income"]
ROWS, COLUMNS = ("yes", "no", "unclear"), ("on_road", "not_on_road", "cannot_tell")
NOTE = "model-coded answers against reviewers' answers"


def model_class(crossed: str) -> str:
    return {"car_road": "on_road", "side_road": "on_road", "not_a_road": "not_on_road"}.get(crossed, "cannot_tell")


def read(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def statistics(pairs: list[tuple[str, str]], seed: int = SEED, draws: int = DRAWS) -> dict:
    """pairs: (reviewer answer, model class). Table over all; statistics on yes/no x on/not on road."""
    table = {r: {c: sum(1 for a, m in pairs if a == r and m == c) for c in COLUMNS} for r in ROWS}
    use = [(a, m) for a, m in pairs if a in ("yes", "no") and m in ("on_road", "not_on_road")]
    out = {"n": len(pairs), "n_used": len(use), "table": table}
    if not use:
        return out
    truth = ["not" if a == "no" else "road" for a, _ in use]
    pred = ["not" if m == "not_on_road" else "road" for _, m in use]
    no = [p for t, p in zip(truth, pred) if t == "not"]
    yes = [p for t, p in zip(truth, pred) if t == "road"]
    out["sensitivity"] = sum(p == "not" for p in no) / len(no) if no else float("nan")
    out["specificity"] = sum(p == "road" for p in yes) / len(yes) if yes else float("nan")
    out["n_reviewer_no"], out["n_reviewer_yes"] = len(no), len(yes)
    out["kappa"] = kappa(truth, pred)
    rng = np.random.Generator(np.random.PCG64(seed))
    boot = []
    for _ in range(draws):
        idx = rng.integers(0, len(use), len(use))
        boot.append(kappa([truth[i] for i in idx], [pred[i] for i in idx]))
    boot = np.asarray(boot, float)
    boot = boot[np.isfinite(boot)]
    out["kappa_low"], out["kappa_high"] = (float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))) \
        if len(boot) else (float("nan"), float("nan"))
    return out


def compare(answers: list[dict], export: list[dict], income: dict[str, str], draws: int = DRAWS) -> list[dict]:
    q1 = {}
    for r in export:
        if r["crosses_carriageway"] in ROWS:
            q1.setdefault(r["rater"], {})[r["claim_id"]] = r["crosses_carriageway"]
    unanswered = {rater: sum(1 for r in export if r["rater"] == rater and r["crosses_carriageway"] not in ROWS)
                  for rater in {r["rater"] for r in export}}
    sets = {rater: answers_of for rater, answers_of in q1.items()}
    for a, b in itertools.combinations(sorted(q1), 2):
        sets[f"shared {a} & {b}"] = {k: v for k, v in q1[a].items()
                                     if q1[b].get(k) == v and v in ("yes", "no")}
    results = []
    for model in MODELS:
        coded = {r["item_id"]: model_class(r["crossed"]) for r in answers if r["model"] == model and not r["error"]}
        for who, given in sorted(sets.items()):
            for group in ["all"] + INCOME:
                pairs = [(v, coded[k]) for k, v in sorted(given.items())
                         if k in coded and (group == "all" or income.get(k) == group)]
                stats = statistics(pairs, draws=draws)
                results.append({"model": model, "reviewers": who, "income_group": group,
                                "unanswered": unanswered.get(who, ""), **stats, "note": NOTE})
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("answers", type=Path)
    parser.add_argument("export", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--claims", type=Path, default=HOME / "validation/sample.csv")
    parser.add_argument("--measures", type=Path, default=REPO / "work/country_measures/country_measures.csv")
    parser.add_argument("--draws", type=int, default=DRAWS)
    args = parser.parse_args()
    groups = {r["country"]: r["wb_income_group"] for r in read(args.measures)}
    income = {r["claim_id"]: groups.get(r["country"], "") for r in read(args.claims)}
    results = compare(read(args.answers), read(args.export), income, args.draws)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "claims_crossed_vs_q1.json").write_text(json.dumps(results, indent=1, default=float))
    flat = [{k: v for k, v in r.items() if k != "table"} | {f"{a}_{m}": r["table"][a][m] for a in ROWS
                                                            for m in COLUMNS} for r in results]
    with (args.output_dir / "claims_crossed_vs_q1.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=sorted({k for r in flat for k in r}, key=lambda k: (
            list(flat[0]).index(k) if k in flat[0] else 99)), restval="")
        writer.writeheader()
        writer.writerows(flat)
    print(f"{len(results)} rows written to {args.output_dir}")


if __name__ == "__main__":
    main()
