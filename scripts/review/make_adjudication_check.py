"""Items for the adjudication of the hand check (task F of the review form, added on 2026-12-24): every item on which
two reviewers both gave a decided answer and the answers differ, on the measure each task is scored on
(scripts/review/hand_check.py):

  claims   the class from q1 and q2 (confirmed, not_crossing, at_facility; undecided is not decided)
  audit    the facility class (none, marked, signalised, other) and the crossing demand (yes, no), each apart: one
           item per window, asking the questions that are disputed
  law      each condition (yes, no): one item per claim, asking only its disputed conditions
  marking  the class from q1 and q2 (confirmed, no_facility, not_crossing)

A third person answers them on the form (reviewer 5), blind: the served list has the item, its original task, its
source item, the questions to ask, country and locality; never a reviewer's or the model's answer. Items are grouped by
original task (A, B, C, D) in a seeded random order within each group.

Writes:
  <form data>/adjudication/sample.csv          item_id, kind, source, clip_id, country, locality, asked (JSON)
  <private>/adjudication_disputes.csv           one row per disputed measure: item_id, kind, source, measure, the two
                                                reviewers' answers (never served)
  <private>/adjudication_draw.json              seed, reviewers, counts

    python3 scripts/review/make_adjudication_check.py --answers DIR --reviewers 1 3 \\
        --form-data OUT --private ~/crowd-jaywalking-results/adjudication_check
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

SEED = 20261224
ORDER = ("claims", "audit", "law", "marking")
FACILITY = ("none", "marked", "signalised", "other")
YES_NO = ("yes", "no")
CLAIMS = ("confirmed", "not_crossing", "at_facility")
MARKING = ("confirmed", "no_facility", "not_crossing")


def claim_class(q1: str, q2: str) -> str:
    """As hand_check.claim_class."""
    if q1 == "no":
        return "not_crossing"
    if q1 == "yes" and q2 == "yes":
        return "at_facility"
    if q1 == "yes" and q2 == "no":
        return "confirmed"
    return "undecided" if q1 else ""


def marking_class(q1: str, q2: str) -> str:
    """As hand_check.marking_class."""
    if q1 == "no":
        return "not_crossing"
    if q1 == "yes" and q2 == "no":
        return "no_facility"
    if q1 == "yes" and q2 == "yes":
        return "confirmed"
    return "undecided" if q1 else ""


def read_csv(path: Path) -> list[dict]:
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def disputed(a: str, b: str, decided: tuple) -> bool:
    return a in decided and b in decided and a != b


def disputes(samples: dict[str, list[dict]], left: dict[str, dict], right: dict[str, dict]) -> list[dict]:
    """[{kind, source, measure, left, right}] in the samples' order; left/right: {task: answers of one reviewer}."""
    out = []
    for kind in ORDER:
        for row in samples[kind]:
            key = row["window_id"] if kind == "audit" else row["claim_id"]
            a, b = left[kind].get(key, {}), right[kind].get(key, {})
            if kind in ("claims", "marking"):
                f = claim_class if kind == "claims" else marking_class
                x, y = f(a.get("q1", ""), a.get("q2", "")), f(b.get("q1", ""), b.get("q2", ""))
                if disputed(x, y, CLAIMS if kind == "claims" else MARKING):
                    out.append({"kind": kind, "source": key, "measure": "class", "left": x, "right": y})
            elif kind == "audit":
                for q, decided in (("q1", FACILITY), ("q2", YES_NO)):
                    if disputed(a.get(q, ""), b.get(q, ""), decided):
                        out.append({"kind": kind, "source": key, "measure": q, "left": a[q], "right": b[q]})
            else:
                for condition, _ in json.loads(row["conditions"]):
                    if disputed(a.get(condition, ""), b.get(condition, ""), YES_NO):
                        out.append({"kind": kind, "source": key, "measure": condition, "left": a[condition],
                                    "right": b[condition]})
    return out


def items(rows: list[dict], samples: dict[str, list[dict]], seed: int = SEED) -> list[dict]:
    """One item per source with disputes, grouped by task in ORDER, seeded order within each group; item ids f001..
    in that order. asked: q1 and q2 for claims and marking (the class needs both), the disputed questions for a
    window, the disputed conditions for a law claim."""
    info = {(k, (r["window_id"] if k == "audit" else r["claim_id"])): r for k in ORDER for r in samples[k]}
    rng = random.Random(seed)
    out = []
    for kind in ORDER:
        sources = list(dict.fromkeys(r["source"] for r in rows if r["kind"] == kind))
        for source in rng.sample(sources, len(sources)):
            r = info[(kind, source)]
            if kind in ("claims", "marking"):
                asked = ["q1", "q2"]
            else:
                asked = [d["measure"] for d in rows if d["kind"] == kind and d["source"] == source]
            out.append({"kind": kind, "source": source, "clip_id": r.get("clip_id", "") if kind == "audit" else "",
                        "country": r["country"], "locality": r["locality"], "asked": json.dumps(asked)})
    for n, item in enumerate(out, start=1):
        item["item_id"] = f"f{n:03d}"
    return out


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--answers", type=Path, required=True, help="answers files and <task>/sample.csv")
    parser.add_argument("--reviewers", nargs=2, required=True)
    parser.add_argument("--form-data", type=Path, required=True)
    parser.add_argument("--private", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    samples = {k: read_csv(args.answers / k / "sample.csv") for k in ORDER}
    answers = [{k: json.loads((args.answers / f"answers_{k}_reviewer_{r}.json").read_text(encoding="utf-8"))
                for k in ORDER} for r in args.reviewers]
    rows = disputes(samples, *answers)
    served = items(rows, samples, args.seed)
    ids = {(i["kind"], i["source"]): i["item_id"] for i in served}
    for r in rows:
        r["item_id"] = ids[(r["kind"], r["source"])]
    write_csv(args.form_data / "adjudication" / "sample.csv", served,
              ["item_id", "kind", "source", "clip_id", "country", "locality", "asked"])
    write_csv(args.private / "adjudication_disputes.csv",
              [{**r, f"reviewer_{args.reviewers[0]}": r["left"], f"reviewer_{args.reviewers[1]}": r["right"]}
               for r in rows],
              ["item_id", "kind", "source", "measure", f"reviewer_{args.reviewers[0]}",
               f"reviewer_{args.reviewers[1]}"])
    counts = {k: {"items": sum(i["kind"] == k for i in served), "disputed_measures": sum(r["kind"] == k for r in rows)}
              for k in ORDER}
    counts["audit"].update({m: sum(r["kind"] == "audit" and r["measure"] == q for r in rows)
                            for m, q in (("facility", "q1"), ("demand", "q2"))})
    (args.private / "adjudication_draw.json").write_text(json.dumps(
        {"seed": args.seed, "reviewers": args.reviewers, "answers": str(args.answers), "counts": counts,
         "items": len(served)}, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(counts), f"items {len(served)}")


if __name__ == "__main__":
    main()
