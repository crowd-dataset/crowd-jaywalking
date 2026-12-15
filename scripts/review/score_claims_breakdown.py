"""Task A of the hand check broken down: with and without the answers given on a clip that was replaced later, and
by the kind of the judged track (one tracker id, or pieces joined by the analysis).

Reads the same claims export as score_review.py and uses its labels and precision (scores nothing differently).
  --replaced      the install records of the form (install_*.csv: task, item, ..., reviewer_<R>_answer_reopened):
                  the items whose media were replaced on the form
  --answered-before  optional (rater, claim_id): answers that existed when their item's media were replaced and
                  were kept. Without it, every answer of rater R on a replaced item whose record does not say that
                  R's answer was reopened is counted as possibly given on the old clip (the export has no times).
  --track-kind    claims_track_kind.csv (claim_id, track_kind)

    python scripts/review/score_claims_breakdown.py --claims-sample sample.csv --claims claims.csv \
        --replaced install_round1.csv install_round2.csv --track-kind claims_track_kind.csv [--output out.json]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from score_review import label, precision, read  # noqa: E402


def replaced_items(records: list[list[dict]]) -> dict[str, set[str]]:
    """{claim_id: raters whose answer was reopened when the item's media were replaced}."""
    items: dict[str, set[str]] = {}
    for rows in records:
        for r in rows:
            if r.get("task", "A") != "A":
                continue
            reopened = items.setdefault(r["item"], set())
            for column, value in r.items():
                found = re.fullmatch(r"reviewer_(\w+)_answer_reopened", column or "")
                if found and str(value).strip() == "1":
                    reopened.add(found.group(1))
    return items


def breakdown(sample: list[dict], rows: list[dict], replaced: dict[str, set[str]], kinds: dict[str, str],
              answered_before: set[tuple[str, str]] | None = None) -> dict:
    claims = {r["claim_id"] for r in sample}
    raters = defaultdict(dict)
    for r in rows:
        if r["claim_id"] in claims and label(r):
            raters[r["rater"]][r["claim_id"]] = label(r)
    report = {"replaced_items": len(replaced), "rule_for_old_answers":
              "given in --answered-before" if answered_before is not None else
              "answer on a replaced item that was not reopened (possibly given on the old clip)"}
    for name, answers in sorted(raters.items()):
        def old(claim: str) -> bool:
            if claim not in replaced:
                return False
            if answered_before is not None:
                return (name, claim) in answered_before
            return name not in replaced[claim]
        kept = {c: v for c, v in answers.items() if not old(c)}
        by_kind, by_kind_kept = defaultdict(list), defaultdict(list)
        for c, v in answers.items():
            by_kind[kinds.get(c, "unknown")].append(v)
            if c in kept:
                by_kind_kept[kinds.get(c, "unknown")].append(v)
        report[name] = {"all": precision(list(answers.values())),
                        "without_answers_on_replaced_clips": precision(list(kept.values())),
                        "answers_on_replaced_clips": len(answers) - len(kept),
                        "by_track_kind": {k: precision(v) for k, v in sorted(by_kind.items())},
                        "by_track_kind_without": {k: precision(v) for k, v in sorted(by_kind_kept.items())}}
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--claims-sample", type=Path, required=True)
    parser.add_argument("--claims", type=Path, required=True, help="the form's claims export")
    parser.add_argument("--replaced", type=Path, nargs="+", required=True)
    parser.add_argument("--answered-before", type=Path)
    parser.add_argument("--track-kind", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    replaced = replaced_items([read(p) for p in args.replaced])
    kinds = {r["claim_id"]: r["track_kind"] for r in read(args.track_kind)}
    before = {(r["rater"], r["claim_id"]) for r in read(args.answered_before)} if args.answered_before else None
    report = breakdown(read(args.claims_sample), read(args.claims), replaced, kinds, before)
    text = json.dumps(report, indent=1, ensure_ascii=False)
    if args.output:
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
