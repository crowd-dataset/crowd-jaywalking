"""Ask the street-audit prompt of vlm-street-audit about each audit window's five frames (spike/audit_frames.py).

The prompt, schema and request are vlm-street-audit's own (vlm_street_audit.vlm, variant "audit", temperature 0,
seed 0, thinking off), so the answers are coded like the 75-city audit and its JAAD check. One JSON per window in
<answers>/<clip_id>.json; windows already answered are skipped.

    PYTHONPATH=<vlm-street-audit>/src python spike/audit_client.py windows.csv frames answers --model qwen3.8-27b
"""

import argparse
import csv
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from vlm_street_audit.vlm import build_messages, prompt_version
from vlm_street_audit.vlm import ask

OFFSETS = (2, 4, 6, 8, 10)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("windows", type=Path)
    parser.add_argument("frames", type=Path)
    parser.add_argument("answers", type=Path)
    parser.add_argument("--model", default="qwen3.8-27b")
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--parallel", type=int, default=32)
    parser.add_argument("--max-side", type=int, default=1280)
    arguments = parser.parse_args()
    arguments.answers.mkdir(parents=True, exist_ok=True)

    with arguments.windows.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    todo = []
    for row in rows:
        frames = [arguments.frames / row["clip_id"] / f"frame_{o:03d}.jpg" for o in OFFSETS]
        answer = arguments.answers / f"{row['clip_id']}.json"
        if all(f.is_file() for f in frames) and not answer.is_file():
            todo.append((row, frames))
    print(f"{len(todo)} windows to answer", flush=True)
    session = requests.Session()
    version = prompt_version("audit")

    def one(item) -> bool:
        row, frames = item
        record = {"clip_id": row["clip_id"], "country": row["country"], "locality": row["locality"],
                  "model": arguments.model, "checkpoint": arguments.checkpoint, "prompt_variant": "audit",
                  "prompt_version": version, "frames": [f.name for f in frames]}
        try:
            record.update(ask(arguments.model, build_messages(frames, float(row["seconds"]), arguments.max_side),
                              arguments.base_url, max_tokens=2048, session=session))
        except requests.RequestException as error:
            record.update({"answer": None, "error": f"request failed: {error}"})
            return False  # not written: asked again on the next run
        path = arguments.answers / f"{row['clip_id']}.json"
        path.with_suffix(".part").write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
        path.with_suffix(".part").replace(path)
        return record.get("answer") is not None

    good = 0
    with ThreadPoolExecutor(arguments.parallel) as pool:
        for n, ok in enumerate(pool.map(one, todo), start=1):
            good += ok
            if n % 200 == 0:
                print(f"{n} of {len(todo)} answered, {good} valid", flush=True)
    print(f"AUDIT_DONE {good} of {len(todo)} valid", flush=True)


if __name__ == "__main__":
    main()
