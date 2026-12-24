"""Judge the hand check's crossing items again with several stage-2 settings, for the choice of the setting by
agreement with the hand check (GPU; scripts/review/label_tuning.py scores the answers).

Stage 2 as the run made it (scripts/core/pipeline.py): the crossing check (confirm_crossing, configured version),
then for a clear YES the marking and traffic-control checks (classify), with the model, prompts and settings of the
project configuration; the label comes from the policy (scripts/core/policy.py, scene scope), with the other judged
crossings of the segment keeping the run's own context (label_tuning_items.py's neighbours column). One thing
changes per setting:

  current          the run's evidence: the run's kept pictures for claims (stored_evidence), drawn again
                   (spike/label_tuning_crossing_media.py, window "run") for "at a marking" labels
  wide             evidence of the transition +- 2 s (window "wide")
  track            evidence of the whole track (window "track")
  fullframe        the run's evidence, every check sees only the full frames (no close-ups or tiles)
  frames6          the run's evidence, every check sees all six moments (instead of four, and two for controls)
  near10           the run's evidence, the marking and control checks ask within about 10 m of where the person
                   crosses (the hand check's question) instead of about 20 m of the red box
  crossing_strict  the run's evidence, the crossing check asks for the step onto the road (NEAR10 and STRICT below)

One JSON line per item and setting in <out>/answers.jsonl (resumable): the crossing answer, the context, the label.
After an error the full traceback goes to <out>/errors.log and the client exits with status 3 (RELOAD), so that the
model is loaded again in a fresh process (a CUDA error can leave the process unusable): the item is tried once more,
and when it fails again it is written as an error (attempts in <out>/attempts.json) and the client exits 3 again.
Run it in a loop while it exits 3 (spike/label_tuning_gpu_job.sh).

    python spike/label_tuning_crossing_client.py crossing_items.csv <media> <results root> <out> --settings ...
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

csv.field_size_limit(sys.maxsize)
RELOAD = 3
SETTINGS = ("current", "wide", "track", "fullframe", "frames6", "near10", "crossing_strict")
WINDOW_OF = {"wide": "wide", "track": "track"}
STRICT = (
    "- NO when the target is already standing or walking in the road without stepping off one side towards the "
    "other in these moments (at a parked vehicle, working, selling, or walking in a lane along the road).\n"
    "- YES needs the target's feet on the vehicle road surface, between the kerbs, in at least one image.\n")


def near10(prompt: str) -> str:
    """The marking and control prompts asking within about 10 m of where the person crosses."""
    out = prompt.replace("within about 20 metres of the red box", "within about 10 metres of where the red box "
                         "crosses the road").replace("within about 20 metres of it", "within about 10 metres of "
                                                     "where it crosses")
    if out == prompt:
        raise SystemExit("the marking or control prompt changed; near10 cannot be built")
    return out


def strict(prompt: str) -> str:
    anchor = "- UNCERTAIN when the target's position or movement cannot be judged from the images."
    if anchor not in prompt:
        raise SystemExit("the crossing check prompt changed; crossing_strict cannot be built")
    return prompt.replace(anchor, STRICT + anchor)


def evidence_from_json(folder: Path):
    from scripts.core.models import EvidenceImage

    info = json.loads((folder / "evidence.json").read_text(encoding="utf-8"))
    out = []
    for e in info["evidence"]:
        def path(name, e=e):
            return folder / e[name] if e.get(name) else None
        out.append(EvidenceImage(frame_index=e["frame_index"], context_path=path("context_path"),
                                 focus_path=path("focus_path"), road_path=path("road_path"),
                                 trajectory_path=path("trajectory_path"), control_left_path=path("control_left_path"),
                                 control_right_path=path("control_right_path"), crossing_path=path("crossing_path"),
                                 lower_road_path=path("lower_road_path"),
                                 tile_paths=tuple(folder / t for t in e.get("tile_paths", []))))
    return out


def evidence_for(row: dict, setting: str, media: Path, results: Path, positions, context_seconds):
    """The evidence list stage 2 would receive for this item and setting."""
    window = WINDOW_OF.get(setting, "run")
    if window == "run" and row["task"] == "claims" and row["stored_evidence"]:
        from stage2_repro_job import evidence_of

        return evidence_of(results / row["stored_evidence"], json.loads(row["event"]), float(row["fps"]),
                           positions, context_seconds), "stored"
    folder = media / window / row["claim_id"]
    if not (folder / "evidence.json").is_file():
        return None, "no evidence"
    return evidence_from_json(folder), f"drawn:{window}"


def context_of(stored: dict):
    from scripts.core.models import ContextAssessment, Ternary, Visibility

    def t(value):
        return None if value is None else Ternary(value)
    return ContextAssessment(marked_crosswalk=Ternary(stored["marked_crosswalk"]),
                             permissive_pedestrian_signal=t(stored.get("permissive_pedestrian_signal")),
                             authorised_crossing_sign=t(stored.get("authorised_crossing_sign")),
                             crossing_guard_permission=t(stored.get("crossing_guard_permission")),
                             prohibitive_pedestrian_signal=t(stored.get("prohibitive_pedestrian_signal")),
                             visibility=Visibility(stored["visibility"]),
                             evidence_summary=stored.get("evidence_summary", ""),
                             traffic_light=t(stored.get("traffic_light")))


def label(policy, row: dict, context) -> str:
    """The policy's label of the item with its new context, the segment's other crossings as the run judged them."""
    event = json.loads(row["event"])
    fps = float(row["fps"])
    neighbours = json.loads(row["neighbours"])
    contexts = [context] + [context_of(n["context"]) for n in neighbours]
    times = [(event["transition_start_frame"] / fps, event["transition_end_frame"] / fps)] + [
        tuple(n["interval"]) for n in neighbours]
    return policy.decide_all(contexts, times)[0][0].value


class Patched:
    """Module prompts, frame counts and views of one setting, restored afterwards."""

    def __init__(self, vlm, classifier, setting: str) -> None:
        self.vlm, self.classifier, self.setting = vlm, classifier, setting
        self.saved = {}

    def __enter__(self):
        vlm, c = self.vlm, self.classifier
        names = ("MARKINGS_V5_PROMPT", "CONTROLS_V5_PROMPT", "CROSSING_CHECK_V3_PROMPT", "CONTROL_TASK_FRAMES")
        self.saved = {n: getattr(vlm, n) for n in names}
        self.saved["task_max_frames"] = c.task_max_frames
        self.saved["_classify_task"] = c._classify_task
        if self.setting == "near10":
            vlm.MARKINGS_V5_PROMPT = near10(vlm.MARKINGS_V5_PROMPT)
            vlm.CONTROLS_V5_PROMPT = near10(vlm.CONTROLS_V5_PROMPT)
        elif self.setting == "crossing_strict":
            vlm.CROSSING_CHECK_V3_PROMPT = strict(vlm.CROSSING_CHECK_V3_PROMPT)
        elif self.setting == "frames6":
            c.task_max_frames = 6
            vlm.CONTROL_TASK_FRAMES = 6
        elif self.setting == "fullframe":
            original = c._classify_task

            def full(evidence, prompt, views, task_name):
                return original(evidence, prompt, ("full scene",), task_name)
            c._classify_task = full
        return self

    def __exit__(self, *exc):
        for name, value in self.saved.items():
            if name == "task_max_frames":
                self.classifier.task_max_frames = value
            elif name == "_classify_task":
                self.classifier._classify_task = value
            else:
                setattr(self.vlm, name, value)
        return False


def failed(output: Path, attempts: dict, claim_id: str, setting: str, answer: dict, error: Exception, out,
           started: float) -> None:
    """Log the traceback; on the item's second failure write it as an error (the first is tried again)."""
    key = f"{setting}/{claim_id}"
    attempts[key] = attempts.get(key, 0) + 1
    (output / "attempts.json").write_text(json.dumps(attempts, indent=1))
    with (output / "errors.log").open("a", encoding="utf-8") as log:
        log.write(f"=== {time.strftime('%F %T')} {key} attempt {attempts[key]}\n{traceback.format_exc()}\n")
    print(time.strftime("%F %T"), f"error on {key}, attempt {attempts[key]}: {type(error).__name__}: {error}",
          flush=True)
    if attempts[key] >= 2:
        answer.update({"label": "error", "error": f"{type(error).__name__}: {error}", "attempts": attempts[key],
                       "seconds": round(time.time() - started, 1)})
        out.write(json.dumps(answer) + "\n")
        out.flush()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("items", type=Path)
    parser.add_argument("media", type=Path)
    parser.add_argument("results", type=Path, help="root of the runs' kept evidence (stored_evidence is under it)")
    parser.add_argument("output", type=Path)
    parser.add_argument("--settings", nargs="+", default=list(SETTINGS), choices=SETTINGS)
    args = parser.parse_args()
    from scripts.core import vlm
    from scripts.core.config import ProjectConfig
    from scripts.core.models import Ternary, to_jsonable
    from scripts.core.policy import JaywalkingPolicy

    config = ProjectConfig.load()
    evidence_settings = config.evidence_settings()
    version = config.crossing_gate_settings()["vlm_check_version"]
    settings = {"vlm": config.vlm_settings(), "crossing_check_version": version, "evidence": evidence_settings,
                "policy": config.policy_settings(), "config_fingerprint": config.fingerprint("zebra-light-v5")}
    print(json.dumps(settings, default=str), flush=True)
    policy = JaywalkingPolicy(config.policy_settings())
    classifier = vlm.HuggingFaceContextClassifier(config.vlm_settings())
    classifier.ensure_ready()
    positions = evidence_settings["sample_positions"]
    context_seconds = float(evidence_settings.get("context_seconds", 0.5))
    with args.items.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    args.output.mkdir(parents=True, exist_ok=True)
    answers = args.output / "answers.jsonl"
    done = set()
    if answers.is_file():
        done = {(a["claim_id"], a["setting"]) for a in map(json.loads, answers.open())}
    attempts_file = args.output / "attempts.json"
    attempts = json.loads(attempts_file.read_text()) if attempts_file.is_file() else {}
    with answers.open("a", encoding="utf-8") as out:
        for setting in args.settings:
            with Patched(vlm, classifier, setting):
                for n, row in enumerate(rows, 1):
                    if (row["claim_id"], setting) in done:
                        continue
                    started = time.time()
                    answer = {"claim_id": row["claim_id"], "task": row["task"], "setting": setting}
                    try:
                        evidence, source = evidence_for(row, setting, args.media, args.results, positions,
                                                        context_seconds)
                        answer["evidence_source"] = source
                        if evidence is None:
                            answer["label"] = "no_evidence"
                        else:
                            crossing, summary = classifier.confirm_crossing(evidence, version=version)
                            answer.update({"crossing": crossing.value, "crossing_summary": summary})
                            if crossing == Ternary.YES:
                                context = classifier.classify(evidence)
                                answer["context"] = to_jsonable(context)
                                answer["label"] = label(policy, row, context)
                            else:
                                answer["label"] = "not_crossing"
                    except Exception as error:  # noqa: BLE001 - logged, tried again in a fresh process
                        failed(args.output, attempts, row["claim_id"], setting, answer, error, out, started)
                        sys.exit(RELOAD)
                    answer["seconds"] = round(time.time() - started, 1)
                    out.write(json.dumps(answer) + "\n")
                    out.flush()
                    if n % 50 == 0:
                        print(time.strftime("%F %T"), f"{setting} {n}/{len(rows)}", flush=True)
            print(time.strftime("%F %T"), f"{setting} done", flush=True)
    print("CLIENT_DONE", flush=True)


if __name__ == "__main__":
    main()
