"""Stage 2 judged again on stored evidence pictures, on Spike (GPU; spike/retime_job.sh MODE=repro runs it).

For each row of the list (scripts/crowd/stage2_repro.py list): the evidence folder of the counted run on the volume
($WORK/results/<run>/evidence/<video_key>/<folder>), each picture checked against the sha256 of the laptop's copy;
the evidence list stage 2 passed (EvidenceBuilder's sample positions, the track frame nearest to each, repeats
included: rebuilt from the event and the folder's frames, which hold every frame the builder picked); then the
crossing check (confirm_crossing at the configured version) and the marking and traffic-control checks (classify),
with the model, prompts and settings of the configuration. classify is asked for every row, also when the new
crossing answer is not YES, so that the marking answers can be compared on all rows. One JSON line per row in the
answers file; rows already answered are skipped (resumable).

    python spike/stage2_repro_job.py LIST RESULTS_ROOT ANSWERS
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "crowd"))

from retime import evidence_frames  # noqa: E402
from scripts.core.config import ProjectConfig  # noqa: E402
from scripts.core.models import EvidenceImage, to_jsonable  # noqa: E402
from scripts.core.vlm import HuggingFaceContextClassifier  # noqa: E402

RUN_FINGERPRINT = "c862c20271b9a9309be64cd16b3b88c6d9e2ce1def83aae95fae4f43d099479f"  # belgium_16bit's manifest


def evidence_of(folder: Path, event: dict, fps: float, positions, context_seconds) -> list[EvidenceImage]:
    frames = sorted({int(p.name.split("_")[1]) for p in folder.glob("frame_*_context.jpg")})
    picked = evidence_frames(event, frames, fps, positions, context_seconds)
    out = []
    for f in picked:
        def path(name):
            return folder / f"frame_{f:06d}_{name}.jpg"
        out.append(EvidenceImage(frame_index=f, context_path=path("context"), focus_path=path("focus"),
                                 road_path=path("road"), trajectory_path=path("trajectory"),
                                 control_left_path=path("control_left"), control_right_path=path("control_right"),
                                 crossing_path=path("crossing"), lower_road_path=path("lower_road"),
                                 tile_paths=tuple(path(f"tile_{i}") for i in range(6))))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("list", type=Path)
    parser.add_argument("results", type=Path)
    parser.add_argument("answers", type=Path)
    args = parser.parse_args()
    config = ProjectConfig.load()
    vlm = config.vlm_settings()
    evidence_settings = config.evidence_settings()
    version = config.crossing_gate_settings()["vlm_check_version"]
    fingerprint = config.fingerprint("zebra-light-v5")
    settings = {"vlm": vlm, "crossing_check_version": version, "evidence": evidence_settings,
                "config_fingerprint": fingerprint, "equals_run_fingerprint": fingerprint == RUN_FINGERPRINT}
    print(json.dumps(settings, default=str), flush=True)
    if evidence_settings["infrastructure_span"] != "transition":
        raise SystemExit("only the span 'transition' is reproduced")
    classifier = HuggingFaceContextClassifier(vlm)
    classifier.ensure_ready()
    done = set()
    if args.answers.is_file():
        done = {(a["run"], a["video_key"], int(a["person_id"])) for a in map(json.loads, open(args.answers))}
    rows = list(csv.DictReader(open(args.list, encoding="utf-8")))
    positions = evidence_settings["sample_positions"]
    context_seconds = float(evidence_settings.get("context_seconds", 0.5))
    with open(args.answers, "a", encoding="utf-8") as out:
        for n, r in enumerate(rows, start=1):
            key = (r["run"], r["video_key"], int(r["person_id"]))
            if key in done:
                continue
            started = time.time()
            answer = {"run": r["run"], "video_key": r["video_key"], "person_id": int(r["person_id"])}
            try:
                folder = args.results / r["run"] / "evidence" / r["video_key"] / r["folder"]
                expected = json.loads(r["sha256"])
                found = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in sorted(folder.glob("frame_*.jpg"))}
                answer["pictures_equal"] = found == expected
                evidence = evidence_of(folder, json.loads(r["event"]), float(r["fps"]), positions, context_seconds)
                answer["evidence_frames"] = [e.frame_index for e in evidence]
                crossing, summary = classifier.confirm_crossing(evidence, version=version)
                answer["crossing"] = crossing.value
                answer["crossing_summary"] = summary
                answer["context"] = to_jsonable(classifier.classify(evidence))
            except Exception as error:  # noqa: BLE001 - listed in the answers
                answer["error"] = f"{type(error).__name__}: {error}"
            answer["seconds"] = round(time.time() - started, 1)
            out.write(json.dumps(answer) + "\n")
            out.flush()
            marking = (answer.get("context") or {}).get("marked_crosswalk")
            print(time.strftime("%F %T"), f"{n}/{len(rows)} {r['video_key']} {r['person_id']}: "
                  f"{answer.get('crossing', answer.get('error'))} {marking} equal={answer.get('pictures_equal')} "
                  f"{answer['seconds']} s", flush=True)
    print(json.dumps({"settings": settings}), flush=True)
    print("REPRO_DONE", flush=True)


if __name__ == "__main__":
    main()
