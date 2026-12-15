"""Stage 2 again on the re-timed pictures (GPU; reads only the frames spike/retime_frames.py wrote).

For each candidate with stage-2 frames (role scope: frames at the corrected pairing N; role control: frames at the
old pairing O, to measure how much stage 2 changes when nothing but the run changes), the pictures are made by the
run's own picture code (scripts/core/evidence.py, EvidenceBuilder.build with the saved event and the candidate's
track from the current box file in the run's frame numbers) and judged as scripts/core/pipeline.py judges them: the
crossing check (confirm_crossing, the configured version) and, for a clear YES, the marking check (classify), with
the model, prompts and settings of the project configuration (ProjectConfig.load(), as the counted run). Only the
pairing differs: build() reads frame i of the segment from <frames>/<key>/<b|c>/<person>_<i>.jpg instead of from the
segment video. Labels are decided by the policy (decide_all) over the segment's judged crossings; for a control,
the other crossings of its segment keep the run's own context (from the run's details in segment_details/).

Per segment <out>/<video_key>.json (skipped when it exists, so the job resumes per segment): per candidate the
answer, its summary, the context, the label, the frames used; and the configuration's fingerprint.

    python spike/retime_stage2.py segments.csv <frames> <details> <out> [--only KEY ...]
"""

import argparse
import csv
import hashlib
import json
import sys
import tempfile
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from marking_stills import crossing_event  # noqa: E402
from scripts.core.config import ProjectConfig  # noqa: E402
from scripts.core.evidence import EvidenceBuilder  # noqa: E402
from scripts.core.models import (BoundingBox, ContextAssessment, Ternary, TrackObservation,  # noqa: E402
                                 Visibility, to_jsonable)
from scripts.core.policy import JaywalkingPolicy  # noqa: E402
from scripts.core.vlm import HuggingFaceContextClassifier  # noqa: E402

SETTINGS = {}  # what stage 2 ran with (filled in main)
FRAMES = {}  # str(virtual video path) -> (folder, prefix): frame i is folder / f"{prefix}_{i:06d}.jpg"
_VideoCapture = cv2.VideoCapture


class StoredFrames:
    """cv2.VideoCapture for a virtual video whose frames are stored pictures (the frames of one candidate)."""

    def __init__(self, path):
        self.folder, self.prefix = FRAMES[str(path)]
        self.index = 0

    def isOpened(self):  # noqa: N802 - OpenCV's name
        return True

    def set(self, prop, value):
        if prop == cv2.CAP_PROP_POS_FRAMES:
            self.index = int(value)
        return True

    def read(self):
        image = cv2.imread(str(self.folder / f"{self.prefix}_{self.index:06d}.jpg"))
        return image is not None, image

    def release(self):
        pass


def capture(path, *args):
    return StoredFrames(path) if str(path) in FRAMES else _VideoCapture(path, *args)


def context_of(data: dict | None) -> ContextAssessment | None:
    if not data:
        return None

    def ternary(value):
        return None if value is None else Ternary(value)
    return ContextAssessment(
        marked_crosswalk=Ternary(data["marked_crosswalk"]),
        permissive_pedestrian_signal=ternary(data.get("permissive_pedestrian_signal")),
        authorised_crossing_sign=ternary(data.get("authorised_crossing_sign")),
        crossing_guard_permission=ternary(data.get("crossing_guard_permission")),
        prohibitive_pedestrian_signal=ternary(data.get("prohibitive_pedestrian_signal")),
        visibility=Visibility(data["visibility"]), evidence_summary=data.get("evidence_summary", ""),
        traffic_light=ternary(data.get("traffic_light")))


def judge_segment(seg, frames_root, details_root, out, models):
    key = seg["video_key"]
    target = out / f"{key}.json"
    if target.is_file():
        return "exists"
    info = json.loads((frames_root / key / "segment.json").read_text())
    config, builder, classifier, policy, version = models
    fps = float(info["fps_run"])
    started = time.time()
    results = {}
    with tempfile.TemporaryDirectory() as tmp:
        for person, item in sorted(info["stage2"].items(), key=lambda x: int(x[0])):
            if any(v is None for v in item["frames"].values()):
                results[person] = {"role": item["role"], "status": "frames missing"}
                continue
            prefix = "b" if item["role"] == "scope" else "c"
            virtual = str(Path(tmp) / f"{key}_{prefix}_{person}.mp4")
            FRAMES[virtual] = (frames_root / key / prefix, person)
            event = crossing_event(item["event"])
            track = [TrackObservation(int(f), int(t), int(c), float(conf), BoundingBox(x1, y1, x2, y2))
                     for f, t, c, conf, x1, y1, x2, y2 in item["track"]]
            evidence = builder.build(virtual, event, track, Path(tmp) / "evidence", fps)
            used = [e.frame_index for e in evidence]
            if used != item["evidence_frames"]:
                raise RuntimeError(f"{key} {person}: the builder read frames {used}, not {item['evidence_frames']}")
            answer, summary = classifier.confirm_crossing(evidence, version=version)
            result = {"role": item["role"], "status": "judged", "answer": answer.value, "summary": summary,
                      "frames": used, "tolerance": item["tolerance"], "event": item["event"]}
            if answer == Ternary.YES:
                result["context"] = to_jsonable(classifier.classify(evidence))
            results[person] = result
    # labels: the segment's crossings judged YES; for a control the others keep the run's context
    run = json.loads((details_root / f"{key}.json").read_text())["result"]
    old = {str(p["person_id"]): p for p in run["person_decisions"]}
    events = {str(c["event"]["person_id"]): c["event"] for c in run["crossing_classifications"]
              if c["predicted_crossing"]}
    contexts, spans, people = [], [], []
    for person, event in sorted(events.items(), key=lambda x: int(x[0])):
        new = results.get(person)
        if new and new.get("status") == "judged":
            if new["answer"] != "YES":
                continue
            context, used_event = new["context"], new["event"]
        elif person in old:
            context, used_event = old[person]["context"], event
        else:
            continue
        people.append(person)
        contexts.append(context_of(context if isinstance(context, dict) else eval_context(context)))
        spans.append((int(used_event["transition_start_frame"]) / fps,
                      int(used_event["transition_end_frame"]) / fps))
    for person, (label, reason) in zip(people, policy.decide_all(contexts, spans)):
        if person in results and results[person].get("status") == "judged":
            results[person].update(label=label.value, reason=reason)
    for person, value in results.items():
        if value.get("status") == "judged" and value["answer"] != "YES":
            value.update(label="REJECTED", reason="crossing check: " + value["answer"])
    payload = {"video_key": key, "settings": SETTINGS, "seconds": round(time.time() - started, 1),
               "candidates": results}
    target.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    return f"{sum(v.get('status') == 'judged' for v in results.values())} judged, {payload['seconds']} s"


def eval_context(text):
    """The run's details keep a context as JSON or as the text of a dict (older writers)."""
    import ast
    return ast.literal_eval(text) if isinstance(text, str) else text


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("segments", type=Path)
    parser.add_argument("frames", type=Path)
    parser.add_argument("details", type=Path, help="the run's details JSON of these segments (one folder)")
    parser.add_argument("output", type=Path)
    parser.add_argument("--only", nargs="*")
    parser.add_argument("--part", default="0/1", help="i/n: this worker's share of the segments")
    args = parser.parse_args()
    cv2.VideoCapture = capture
    config = ProjectConfig.load()
    builder = EvidenceBuilder(config.evidence_settings())
    classifier = HuggingFaceContextClassifier(config.vlm_settings())
    classifier.ensure_ready()
    policy = JaywalkingPolicy(config.policy_settings())
    version = config.crossing_gate_settings()["vlm_check_version"]
    root = Path(__file__).resolve().parents[1]
    SETTINGS.update(vlm=config.vlm_settings(), crossing_check_version=version, evidence=config.evidence_settings(),
                    policy=config.policy_settings(), prompt_mode=config.get("vlm_prompt_mode"),
                    code_sha256={name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in
                                 ("scripts/core/vlm.py", "scripts/core/evidence.py", "scripts/core/policy.py",
                                  "scripts/core/method.py", "default.config")})
    if config.evidence_settings()["infrastructure_span"] != "transition":
        raise SystemExit("only the configured span 'transition' is reproduced here")
    args.output.mkdir(parents=True, exist_ok=True)
    segments = [s for s in csv.DictReader(open(args.segments, encoding="utf-8"))
                if {"scope", "control"} & set(s["groups"].split(";"))
                and (args.frames / s["video_key"] / "done.json").is_file()]
    if args.only:
        segments = [s for s in segments if s["video_key"] in set(args.only)]
    i, n = (int(v) for v in args.part.split("/"))
    segments = [s for k, s in enumerate(segments) if k % n == i]
    print(time.strftime("%F %T"), f"{len(segments)} segments, part {args.part}, model {config.vlm_settings()}",
          flush=True)
    for k, seg in enumerate(segments, start=1):
        try:
            status = judge_segment(seg, args.frames, args.details, args.output,
                                   (config, builder, classifier, policy, version))
        except Exception as error:  # noqa: BLE001 - listed; the segment is tried again on the next run
            status = f"failed: {type(error).__name__}: {error}"
        print(time.strftime("%F %T"), f"{k}/{len(segments)} {seg['video_key']}: {status}", flush=True)
    print("STAGE2_PART_DONE", flush=True)


if __name__ == "__main__":
    main()
