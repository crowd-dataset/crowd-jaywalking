"""Items for the law check of the review form (task C): stage 3's judgements on the claims of the hand check.

For every claim of the claims sample (make_validation_sample.py) that stage 3 judged with at least one condition
answered by the vision-language model (verdict source vlm, or no_as_unknown, where the model's NO was read as
UNKNOWN), the reviewer answers the same conditions (yes, no, can't tell) from the same clip and pictures as task A.
Conditions settled by the pipeline (that the person crosses) or by the location are not asked.

Writes two files:
  <form data>/law/sample.csv   claim_id, country, locality, conditions (JSON list of [id, text]); served
  <private>/law_model.csv      claim_id, condition, model (YES/NO/UNKNOWN as the model answered), label; never served

    python scripts/review/make_law_check.py <validation>/sample.csv paper_data/stats/law/*.jsonl \
        --rules configs/jaywalking_rules.json --form-data <folder> --model-out <private folder>/law_model.csv
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
from pathlib import Path


def parse(value):
    return value if isinstance(value, dict) else ast.literal_eval(value or "{}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("claims", type=Path)
    parser.add_argument("law", nargs="+", type=Path)
    parser.add_argument("--rules", type=Path, default=Path("configs/jaywalking_rules.json"))
    parser.add_argument("--form-data", type=Path, required=True)
    parser.add_argument("--model-out", type=Path, required=True)
    arguments = parser.parse_args()

    rules = json.loads(arguments.rules.read_text(encoding="utf-8"))["countries"]
    text = {c["id"]: c["text"] for r in rules.values()
            for c in r.get("required", []) + r.get("triggers", []) + r.get("supplementary", [])}
    law = {}
    for path in arguments.law:
        for line in path.open(encoding="utf-8"):
            d = json.loads(line)
            law[(d["video_id"], str(d["person_id"]))] = d
    with arguments.claims.open(encoding="utf-8", newline="") as handle:
        claims = list(csv.DictReader(handle))
    items, model = [], []
    for claim in claims:
        d = law.get((claim["video_key"], claim["person_id"]))
        if not d:
            continue
        sources, verdicts = parse(d["verdict_sources"]), parse(d["verdicts"])
        asked = [c for c, s in sources.items() if s in ("vlm", "no_as_unknown") and c in text]
        if not asked:
            continue
        items.append({"claim_id": claim["claim_id"], "country": claim["country"], "locality": claim["locality"],
                      "conditions": json.dumps([[c, text[c]] for c in sorted(asked)], ensure_ascii=False)})
        for c in sorted(asked):
            model.append({"claim_id": claim["claim_id"], "condition": c,
                          "model": "NO" if sources[c] == "no_as_unknown" else verdicts.get(c, ""),
                          "label": d["label"]})
    (arguments.form_data / "law").mkdir(parents=True, exist_ok=True)
    for path, rows in ((arguments.form_data / "law" / "sample.csv", items), (arguments.model_out, model)):
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(f"{len(items)} claims, {len(model)} conditions")


if __name__ == "__main__":
    main()
