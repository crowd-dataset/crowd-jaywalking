"""Reproduction check of stage 2 on stored evidence pictures (laptop side: the list and the summary).

Stage 2 (crossing check, then the marking and traffic-control checks) is judged again with the same model, prompts
and settings on evidence pictures that are kept, and the new answers are compared with the counted run's.
Only the claims (label JAYWALKING) have kept pictures: the Spike runs deleted the evidence after stage 2 and
scripts/law/rebuild_evidence.py drew the claims' pictures again from the run's own kept segment clip and track file
with the same EvidenceBuilder, so for every set the stored answers are crossing YES and no marking.

    list     seeded sample of SAMPLE sets: Spike runs, counted segments without displaced box rows (|lead| < 3
             frames, regular frame rate), evidence folder present -> <out>/repro_list.csv (+ sha256 of every
             picture, checked on Spike against the volume's copy)
    summary  agreement of the new answers with the stored ones (Wilson 95% intervals) -> <out>/repro_summary.json

    uv run --no-project -p 3.12 python scripts/crowd/stage2_repro.py list --output-dir <out>
    uv run --no-project -p 3.12 python scripts/crowd/stage2_repro.py summary --output-dir <out> --answers <jsonl>
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from retime import OFFSET_FRAMES, RESULTS, SEED, number, route, wilson  # noqa: E402

SAMPLE = 300
FIELDS = ("marked_crosswalk", "traffic_light", "authorised_crossing_sign", "visibility")


def build_list(args) -> None:
    rows = []
    for s in csv.DictReader(open(args.segments, encoding="utf-8")):
        if s["status"] != "counted" or not s["run"].startswith("spike/"):
            continue
        lead = number(s["lead_frames"])
        if route(lead, s["irregular_rate"] == "True") or abs(lead or 0.0) >= OFFSET_FRAMES:
            continue
        if s["file_read"].startswith("_"):
            continue  # the earlier table missed their cut parts (checked separately); kept out of this sample
        evidence = RESULTS / s["run"] / "evidence" / s["video_key"]
        if not evidence.is_dir():
            continue
        details = json.loads((RESULTS / s["run"] / "details" / f"{s['video_key']}.json").read_text())
        result = details["result"]
        checks = {int(c["person_id"]): c["answer"] for c in result["crossing_checks"]}
        for p in result["person_decisions"]:
            if p["label"] != "JAYWALKING":
                continue
            e = p["event"]
            folder = evidence / f"person_{p['person_id']}_transition_{e['transition_start_frame']}_" \
                                f"{e['transition_end_frame']}"
            if not any(folder.glob("frame_*_context.jpg")):
                continue
            rows.append({"run": s["run"].split("/", 1)[1], "video_key": s["video_key"], "person_id": p["person_id"],
                         "fps": details["fps"], "folder": folder.name, "crossing": checks.get(int(p["person_id"])),
                         **{f: (p.get("context") or {}).get(f) for f in FIELDS}, "event": json.dumps(e)})
    rows.sort(key=lambda r: (r["run"], r["video_key"], int(r["person_id"])))
    pool = len(rows)
    rows = sorted(random.Random(SEED).sample(rows, min(SAMPLE, pool)),
                  key=lambda r: (r["run"], r["video_key"], int(r["person_id"])))
    for r in rows:
        folder = RESULTS / "spike" / r["run"] / "evidence" / r["video_key"] / r["folder"]
        r["sha256"] = json.dumps({f.name: hashlib.sha256(f.read_bytes()).hexdigest()
                                  for f in sorted(folder.glob("frame_*.jpg"))})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with open(args.output_dir / "repro_list.csv", "w", newline="", encoding="utf-8") as handle:
        w = csv.DictWriter(handle, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(json.dumps({"pool": pool, "sample": len(rows), "runs": len({r["run"] for r in rows}),
                      "segments": len({r["video_key"] for r in rows}), "seed": SEED}))


def summary(args) -> None:
    stored = {(r["run"], r["video_key"], int(r["person_id"])): r
              for r in csv.DictReader(open(args.output_dir / "repro_list.csv", encoding="utf-8"))}
    new = [json.loads(line) for line in open(args.answers, encoding="utf-8")]
    out = {"listed": len(stored), "answered": sum(1 for a in new if "error" not in a),
           "errors": [a for a in new if "error" in a][:20], "input_check": {}, "agreement": {}}
    out["input_check"]["pictures_equal_to_laptop_copy"] = sum(1 for a in new if a.get("pictures_equal"))
    ok = [a for a in new if "error" not in a]

    def agree(name, pairs):
        k = sum(1 for x, y in pairs if x == y)
        low, high = wilson(k, len(pairs))
        out["agreement"][name] = {"n": len(pairs), "agree": k, "share": round(k / len(pairs), 4) if pairs else None,
                                  "ci95": [round(low, 4), round(high, 4)],
                                  "new_answers": {v: sum(1 for _, y in pairs if y == v)
                                                  for v in sorted({str(y) for _, y in pairs})}}

    def key(a):
        return a["run"], a["video_key"], int(a["person_id"])

    agree("crossing check", [(stored[key(a)]["crossing"], a["crossing"]) for a in ok])
    for f in FIELDS:
        agree(f"{f} (all)", [(stored[key(a)][f], (a.get("context") or {}).get(f)) for a in ok])
        agree(f"{f} (new crossing YES)", [(stored[key(a)][f], (a.get("context") or {}).get(f)) for a in ok
                                          if a["crossing"] == "YES"])
    agree("label still a claim (crossing YES and marking NO)",
          [("YES/NO", f"{a['crossing']}/{(a.get('context') or {}).get('marked_crosswalk')}") for a in ok])
    (args.output_dir / "repro_summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out["agreement"], indent=1))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("part", choices=("list", "summary"))
    p.add_argument("--segments", type=Path, default=Path("work/box_lead/all_segments.csv"))
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--answers", type=Path)
    args = p.parse_args()
    build_list(args) if args.part == "list" else summary(args)


if __name__ == "__main__":
    main()
