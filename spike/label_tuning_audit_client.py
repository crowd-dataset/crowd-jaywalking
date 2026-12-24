"""Ask the street audit about the hand check's windows under several settings, for the choice of the audit setting
by agreement with the hand check (scripts/review/label_tuning.py scores them).

The request is the audit's own (vlm-street-audit's prompt, schema and request: temperature 0, seed 0, thinking off,
spike/audit_client.py), served by vLLM; a setting changes one thing:

  current   the audit as run: five frames at s + 2, 4, ..., 10 (identical files to the run's frames)
  len5      five frames over 5 s around the window's centre        (spike/label_tuning_audit_media.py)
  len20     five frames over 20 s around the window's centre
  frames10  ten frames over the 10 s
  video     the window's 10 s as one video (models served with video input only)
  onedef    the current frames, the facility defined as the crossing labels define it (ONE_DEFINITION)
  twostep   the current frames; first the model lists what is in view (INVENTORY_PROMPT, its own schema), then
            the audit prompt is asked in the same conversation

One JSON per window in <answers>/<model>/<setting>/<window_id>.json (skipped when it exists).

    PYTHONPATH=<vlm-street-audit>/src python spike/label_tuning_audit_client.py audit_sample.csv <media> <answers> \\
        --model qwen3.8-27b --settings current len5 len20 frames10 video onedef twostep
"""

from __future__ import annotations

import argparse
import base64
import csv
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from label_tuning_audit_media import SETTINGS as FRAME_SETTINGS  # noqa: E402
from label_tuning_audit_media import frame_paths  # noqa: E402

SETTINGS = ("current", "len5", "len20", "frames10", "video", "onedef", "twostep")
FRAMES_OF = {"current": "len10", "len5": "len5", "len20": "len20", "frames10": "frames10", "onedef": "len10",
             "twostep": "len10"}

# The audit's description of crossing_facility (vlm-street-audit, CROSSING_ITEMS), replaced in "onedef".
AUDIT_FACILITY = ("The purpose-built crossing in view (the riskiest if several). signalised needs signals "
                  "for pedestrians; a refuge is a proper island midway; grade_separated is a footbridge or "
                  "underpass; raised is a speed-reducing platform.")
ONE_DEFINITION = (
    "The crossing facility in view, defined as for a person seen crossing the road: there is a facility where "
    "people crossing on the road would cross at painted pedestrian markings (zebra or striped) or at a traffic "
    "light. Any traffic light that controls the road at a junction or crossing in view counts as signalised, "
    "whether or not it has signals for pedestrians; painted markings without a light are marked; a refuge is a "
    "proper island midway; raised is a speed-reducing platform with markings. A footbridge or underpass does not "
    "count, because people crossing on the road there have no facility: code none unless there are markings or a "
    "traffic light (grade_separated is not used).")
INVENTORY_PROMPT = (
    "These are {intro} Before any coding, list what you can see that matters for people crossing the road the car "
    "is on. For each item say whether it is visible in any frame and, if so, in which frames (numbers from 1) and "
    "where (a few words). Items: painted pedestrian crossing (zebra or striped markings); traffic light for "
    "vehicles; pedestrian signal; pedestrian crossing sign; refuge island; raised crossing or speed table; "
    "footbridge or underpass; junction or side road; bus or tram stop; people crossing the road. Code only what "
    "you can see. Answer with JSON only.")
INVENTORY_ITEMS = ("painted_crossing", "vehicle_traffic_light", "pedestrian_signal", "crossing_sign", "refuge_island",
                   "raised_crossing", "footbridge_or_underpass", "junction", "stop", "people_crossing")
INVENTORY_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": list(INVENTORY_ITEMS),
    "properties": {item: {
        "type": "object", "additionalProperties": False, "required": ["visible", "frames", "where"],
        "properties": {"visible": {"type": "boolean"},
                       "frames": {"type": "array", "maxItems": 10,
                                  "items": {"type": "integer", "minimum": 1, "maximum": 10}},
                       "where": {"type": "string", "maxLength": 80}}} for item in INVENTORY_ITEMS},
}


def audit_prompt(vlm, setting: str) -> str:
    prompt = vlm.AUDIT_PROMPT
    if setting == "onedef":
        if AUDIT_FACILITY not in prompt:
            raise SystemExit("the audit prompt's facility description changed; onedef cannot be built")
        prompt = prompt.replace(AUDIT_FACILITY, ONE_DEFINITION)
    return prompt


def video_message(path: Path, prompt: str) -> list[dict]:
    url = "data:video/mp4;base64," + base64.b64encode(path.read_bytes()).decode()
    text = prompt.format(n=1, seconds=10.0, step=10.0, intro="this 10-second dashcam clip.")
    return [{"role": "user", "content": [{"type": "video_url", "video_url": {"url": url}},
                                         {"type": "text", "text": text}]}]


def messages_for(vlm, setting: str, frames: list[Path], max_side: int) -> list[dict]:
    """The audit's messages (vlm.build_messages) with the setting's frames and prompt."""
    seconds, _ = FRAME_SETTINGS[FRAMES_OF[setting]]
    messages = vlm.build_messages(frames, seconds, max_side)
    text = messages[0]["content"][-1]
    step = seconds / len(frames)
    text["text"] = audit_prompt(vlm, setting).format(n=len(frames), seconds=seconds, step=step,
                                                     intro=vlm.frames_intro(len(frames), seconds, step))
    return messages


def one(vlm, args, row: dict, setting: str, session) -> str:
    target = args.answers / args.model / setting / f"{row['window_id']}.json"
    if target.is_file():
        return "exists"
    record = {"window_id": row["window_id"], "clip_id": row["clip_id"], "model": args.model,
              "checkpoint": args.checkpoint, "setting": setting}
    try:
        if setting == "video":
            video = args.media / "video" / f"{row['window_id']}.mp4"
            if not video.is_file():
                return "no video"
            record.update(vlm.ask(args.model, video_message(video, audit_prompt(vlm, "current")), args.base_url,
                                  max_tokens=2048, session=session))
        else:
            frames = frame_paths(args.media, row["window_id"], FRAMES_OF[setting])
            if not all(f.is_file() for f in frames):
                return "no frames"
            record["frames"] = [f.name for f in frames]
            messages = messages_for(vlm, setting, frames, args.max_side)
            if setting == "twostep":
                seconds, _ = FRAME_SETTINGS["len10"]
                first = vlm.build_messages(frames, seconds, args.max_side)
                first[0]["content"][-1]["text"] = INVENTORY_PROMPT.format(
                    intro=vlm.frames_intro(len(frames), seconds, seconds / len(frames)))
                inventory = vlm.ask(args.model, first, args.base_url, max_tokens=1024, session=session,
                                    schema=INVENTORY_SCHEMA)
                record["inventory"] = inventory
                if inventory.get("answer") is None:
                    record.update({"answer": None, "error": f"inventory: {inventory.get('error')}"})
                    raise ValueError("no inventory")
                messages = first + [{"role": "assistant", "content": inventory["text"]},
                                    {"role": "user", "content": [{"type": "text", "text": (
                                        "Now code the street. Use your list above.\n\n"
                                        + messages[0]["content"][-1]["text"])}]}]
            record.update(vlm.ask(args.model, messages, args.base_url, max_tokens=2048, session=session))
    except ValueError:
        pass
    except Exception as error:  # noqa: BLE001 - written, so a setting the server refuses is seen once per window
        status = getattr(getattr(error, "response", None), "status_code", None)
        body = getattr(getattr(error, "response", None), "text", "")[:300]
        record.update({"answer": None, "error": f"{type(error).__name__}: {status} {body}"})
        if status is None:  # a connection error: not written, asked again on the next run
            return "request failed"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.with_suffix(".part").write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
    target.with_suffix(".part").rename(target)
    return "ok" if record.get("answer") else "no answer"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("windows", type=Path)
    parser.add_argument("media", type=Path)
    parser.add_argument("answers", type=Path)
    parser.add_argument("--model", required=True)
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--settings", nargs="+", default=list(SETTINGS), choices=SETTINGS)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--parallel", type=int, default=16)
    parser.add_argument("--max-side", type=int, default=1280)
    args = parser.parse_args()
    import requests
    from vlm_street_audit import vlm

    with args.windows.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    session = requests.Session()
    for setting in args.settings:
        with ThreadPoolExecutor(args.parallel) as pool:
            results = list(pool.map(lambda r: one(vlm, args, r, setting, session), rows))
        counts = {k: results.count(k) for k in sorted(set(results))}
        print(f"{args.model} {setting}: {json.dumps(counts)}", flush=True)
        if setting == "video" and counts.get("no answer", 0) == len(rows):
            print(f"{args.model}: video refused for every window", flush=True)
    print("CLIENT_DONE", flush=True)


if __name__ == "__main__":
    main()
