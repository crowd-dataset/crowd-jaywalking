"""Lanes of the road a person walks across: the model's class against JAAD's num_lanes (lanes-only request).

Input: answers.jsonl (one line per item, model and wording: item_id, model, wording, answer, error; the answer of a
lanes wording is the request's JSON, {"lanes": {...}}, that of the wording "audit" the street audit's own JSON),
and JAAD's label table (jaad_items.csv of scripts/jaad/jaad_crossing_pictures.py). People who cross in videos whose
road type is street, in one half of JAAD's videos (--half).

Classes (spike/where_lanes_prompt.py): 2_or_fewer (JAAD 1 or 2), 3, 4_or_more (JAAD 4 to 6); the model's
cannot_tell, not_applicable, an inconsistent pair and a missing answer are one more class, non_answer, so they count
as disagreement. Unweighted Cohen's kappa with a 95% percentile interval from 2,000 bootstrap draws over people
(numpy PCG64, seed 20261210, the same draws for every model and wording). Rule: the primary model's wording with the
highest kappa wins and is adopted only at 0.4 or more. Diagnostics, not used for the rule: for per_direction the
class of the sum of the two directions; for the street audit's unchanged prompt (wording "audit") its
number_of_lanes (1 and 2 -> 2_or_fewer). Model-coded answers against JAAD's human labels.

    PYTHONPATH=~/Repos/vlm-street-audit/src:spike uv run --no-project -p 3.12 --with numpy python \
        scripts/crowd/where_lanes_tables.py answers.jsonl jaad_items.csv OUT_DIR --half development
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "spike")]

from where_dev_tables import kappa  # noqa: E402
from where_lanes_prompt import (CLASSES, NON_ANSWER, WORDINGS, direction_sum_class, jaad_class,  # noqa: E402
                                lanes_class)

PRIMARY, SECOND = "qwen3.8-27b", "gemma4-31b"
SEED, DRAWS, THRESHOLD = 20261210, 2000, 0.4
COLUMNS = list(CLASSES) + [NON_ANSWER]


def audit_class(answer: dict | None) -> str:
    value = ((answer or {}).get("road") or {}).get("number_of_lanes", "")
    return {"1": "2_or_fewer", "2": "2_or_fewer", "3": "3", "4_or_more": "4_or_more"}.get(value, NON_ANSWER)


def interval(truth: list[str], pred: list[str], draws: np.ndarray) -> tuple[float, float]:
    values = [kappa([truth[i] for i in idx], [pred[i] for i in idx]) for idx in draws]
    low, high = np.nanpercentile(values, [2.5, 97.5])
    return float(low), float(high)


def evaluate(answers: dict, people: list[dict], specs: list[tuple[str, str, str]], draws: np.ndarray):
    """specs: (model, wording, kind) with kind lanes, sum or audit. Returns rows and 3x4 tables."""
    truth = [jaad_class(p["num_lanes"]) for p in people]
    rows, tables = [], {}
    for model, wording, kind in specs:
        source = "per_direction" if kind == "sum" else wording
        got = [answers.get((p["item_id"], model, source)) for p in people]
        if kind == "audit":
            pred = [audit_class(a) for a in got]
        elif kind == "sum":
            pred = [direction_sum_class((a or {}).get("lanes")) for a in got]
        else:
            pred = [lanes_class(wording, (a or {}).get("lanes")) for a in got]
        k = kappa(truth, pred)
        low, high = interval(truth, pred, draws)
        label = wording if kind != "sum" else "per_direction (sum of directions)"
        rows.append({"model": model, "wording": label, "kind": kind, "n": len(people), "kappa": round(k, 3),
                     "low": round(low, 3), "high": round(high, 3),
                     "agreement": round(sum(t == q for t, q in zip(truth, pred)) / len(people), 3),
                     "non_answer": sum(q == NON_ANSWER for q in pred), "missing": sum(a is None for a in got)})
        c = Counter(zip(truth, pred))
        tables[(model, label)] = [[c[(t, q)] for q in COLUMNS] for t in CLASSES]
    return rows, tables


def rule(rows: list[dict]) -> dict:
    candidates = [r for r in rows if r["model"] == PRIMARY and r["kind"] == "lanes"]
    best = max(candidates, key=lambda r: r["kappa"])
    ties = [r["wording"] for r in candidates if r["kappa"] == best["kappa"]]
    return {"winner": best["wording"], "kappa": best["kappa"], "adopted": best["kappa"] >= THRESHOLD,
            "tied": ties if len(ties) > 1 else []}


def report(rows, tables, decision, half: str, people: list[dict]) -> str:
    n_class = Counter(jaad_class(p["num_lanes"]) for p in people)
    lines = [f"Lanes on JAAD's {half} half, street videos: n = {len(people)} people who cross "
             "(model-coded answers against JAAD's human labels; not hand-checked)",
             "JAAD classes: " + ", ".join(f"{c} {n_class[c]}" for c in CLASSES),
             "kappa: unweighted, 3 JAAD classes against 3 classes + non_answer; 95% bootstrap over people "
             f"({DRAWS} draws, seed {SEED})", "",
             f"{'model':<12} {'wording':<34} {'kappa':>6} {'95% interval':>16} {'agree':>6} {'non-ans':>7} "
             f"{'missing':>7}"]
    for r in rows:
        lines.append(f"{r['model']:<12} {r['wording']:<34} {r['kappa']:>6.3f} {r['low']:>7.3f} to {r['high']:<6.3f} "
                     f"{r['agreement']:>6.3f} {r['non_answer']:>7} {r['missing']:>7}")
    lines += ["", f"Rule (primary model {PRIMARY}, highest kappa, adopted at {THRESHOLD} or more): "
              f"{decision['winner']}, kappa {decision['kappa']:.3f}, "
              f"{'ADOPTED' if decision['adopted'] else 'NOT ADOPTED (below the threshold)'}"
              + (f"; tied: {', '.join(decision['tied'])}" if decision["tied"] else ""),
              "Diagnostics (not used for the rule): per_direction's sum of the two directions; the street audit's "
              "unchanged prompt, number_of_lanes.", "",
              "Tables: rows JAAD, columns model (" + ", ".join(COLUMNS) + ")"]
    for (model, label), table in tables.items():
        lines.append(f"{model} {label}")
        lines += [f"  JAAD {c:<11} " + " ".join(f"{v:>5}" for v in row) for c, row in zip(CLASSES, table)]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("answers", type=Path)
    parser.add_argument("jaad_items", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--half", default="development", choices=["development", "test"])
    parser.add_argument("--wordings", nargs="+", default=list(WORDINGS), choices=WORDINGS)
    parser.add_argument("--audit", action="store_true", help="add the audit prompt's diagnostic (primary model)")
    args = parser.parse_args()
    answers = {}
    for line in args.answers.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r.get("answer") is not None:
            answers[(r["item_id"], r["model"], r["wording"])] = r["answer"]
    people = [r for r in csv.DictReader(args.jaad_items.open(encoding="utf-8"))
              if r["half"] == args.half and r["road_type"] == "street"]
    draws = np.random.Generator(np.random.PCG64(SEED)).integers(0, len(people), (DRAWS, len(people)))
    specs = [(m, w, "lanes") for m in (PRIMARY, SECOND) for w in args.wordings]
    if "per_direction" in args.wordings:
        specs += [(m, "per_direction", "sum") for m in (PRIMARY, SECOND)]
    if args.audit:
        specs.append((PRIMARY, "audit", "audit"))
    rows, tables = evaluate(answers, people, specs, draws)
    decision = rule(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "lanes_kappa.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.out / "lanes_rule.json").write_text(json.dumps(decision, indent=1), encoding="utf-8")
    text = report(rows, tables, decision, args.half, people)
    (args.out / "lanes_result.txt").write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
