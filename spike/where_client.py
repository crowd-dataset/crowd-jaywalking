"""Ask where each person crossed (spike/where_prompt.py) of a vLLM server, one request per item and wording.

Items (CSV): item_id, frames (the item's picture paths, relative to FRAMES_ROOT, separated by ";" and in time
order). Request settings as the street audit (vlm_street_audit.vlm.ask: temperature 0, seed 0, thinking off,
strict JSON schema), with the wording's own schema. One JSON per item in <answers>/<wording>/<item_id>.json; items
already answered are skipped, so a restarted job goes on where it stopped.

    PYTHONPATH=<vlm-street-audit>/src:spike python spike/where_client.py items.csv FRAMES_ROOT answers \
        --model qwen3.8-27b --wordings plain person_first evidence_first
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))

from vlm_street_audit.vlm import ask  # noqa: E402
from where_prompt import WORDINGS, build_messages, prompt_version, schema  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("items", type=Path)
    parser.add_argument("frames_root", type=Path)
    parser.add_argument("answers", type=Path)
    parser.add_argument("--model", default="qwen3.8-27b")
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--wordings", nargs="+", default=list(WORDINGS), choices=WORDINGS)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--parallel", type=int, default=32)
    parser.add_argument("--max-side", type=int, default=1280)
    parser.add_argument("--max-tokens", type=int, default=1024)
    args = parser.parse_args()

    with args.items.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    todo = []
    for wording in args.wordings:
        (args.answers / wording).mkdir(parents=True, exist_ok=True)
        for row in rows:
            frames = [args.frames_root / f for f in row["frames"].split(";") if f]
            target = args.answers / wording / f"{row['item_id']}.json"
            if frames and all(f.is_file() for f in frames) and not target.is_file():
                todo.append((wording, row, frames, target))
    print(f"{len(todo)} requests to send ({len(rows)} items x {len(args.wordings)} wordings)", flush=True)
    session = requests.Session()

    def one(task) -> bool:
        wording, row, frames, target = task
        record = {"item_id": row["item_id"], "model": args.model, "checkpoint": args.checkpoint,
                  "wording": wording, "prompt_version": prompt_version(wording),
                  "frames": [str(f.relative_to(args.frames_root)) for f in frames]}
        try:
            record.update(ask(args.model, build_messages(frames, wording, args.max_side), args.base_url,
                              max_tokens=args.max_tokens, session=session, schema=schema(wording)))
        except requests.RequestException as error:
            print(f"{row['item_id']} {wording}: request failed: {error}", flush=True)
            return False  # not written: asked again on the next run
        target.with_suffix(".part").write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
        target.with_suffix(".part").replace(target)
        return record.get("answer") is not None

    good = 0
    with ThreadPoolExecutor(args.parallel) as pool:
        for n, ok in enumerate(pool.map(one, todo), start=1):
            good += ok
            if n % 100 == 0:
                print(f"{n} of {len(todo)} answered, {good} valid", flush=True)
    print(f"WHERE_DONE {good} of {len(todo)} valid", flush=True)


if __name__ == "__main__":
    main()
