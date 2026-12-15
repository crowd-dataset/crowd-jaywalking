"""The street audit's own prompt, unchanged (vlm-street-audit, variant "audit"), on the context frames of crossings.

To compare the two prompts' number_of_lanes and road_type on the same pictures. Items (CSV): item_id, frames (paths
relative to FRAMES_ROOT, ";"-separated, in time order), seconds (time from the first to the last frame, which the
audit prompt states). Request as the audit (spike/audit_client.py): build_messages and ask of vlm_street_audit,
max_tokens 2048. One JSON per item in <answers>/audit/<item_id>.json; answered items are skipped.

    PYTHONPATH=<vlm-street-audit>/src python spike/where_audit_client.py items.csv FRAMES_ROOT answers --model M
"""

from __future__ import annotations

import argparse
import csv
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from vlm_street_audit.vlm import ask, build_messages, prompt_version


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("items", type=Path)
    parser.add_argument("frames_root", type=Path)
    parser.add_argument("answers", type=Path)
    parser.add_argument("--model", default="qwen3.8-27b")
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--parallel", type=int, default=32)
    parser.add_argument("--max-side", type=int, default=1280)
    args = parser.parse_args()
    folder = args.answers / "audit"
    folder.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(args.items.open(encoding="utf-8", newline="")))
    todo = []
    for row in rows:
        frames = [args.frames_root / f for f in row["frames"].split(";") if f]
        if frames and all(f.is_file() for f in frames) and not (folder / f"{row['item_id']}.json").is_file():
            todo.append((row, frames))
    print(f"{len(todo)} audit-prompt requests to send", flush=True)
    session = requests.Session()
    version = prompt_version("audit")

    def one(task) -> bool:
        row, frames = task
        record = {"item_id": row["item_id"], "model": args.model, "checkpoint": args.checkpoint,
                  "wording": "audit", "prompt_version": version, "seconds": float(row["seconds"]),
                  "frames": [str(f.relative_to(args.frames_root)) for f in frames]}
        try:
            record.update(ask(args.model, build_messages(frames, float(row["seconds"]), args.max_side),
                              args.base_url, max_tokens=2048, session=session))
        except requests.RequestException as error:
            print(f"{row['item_id']}: request failed: {error}", flush=True)
            return False
        target = folder / f"{row['item_id']}.json"
        target.with_suffix(".part").write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
        target.with_suffix(".part").replace(target)
        return record.get("answer") is not None

    with ThreadPoolExecutor(args.parallel) as pool:
        good = sum(pool.map(one, todo))
    print(f"AUDIT_PROMPT_DONE {good} of {len(todo)} valid", flush=True)


if __name__ == "__main__":
    main()
