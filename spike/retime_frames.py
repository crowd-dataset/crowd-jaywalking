"""Reading pass of the re-timing (CPU, reads the uploads on the file server by byte ranges; no GPU).

For each segment of segments.csv (scripts/crowd/retime.py items) the stretches of the upload that are needed are
read once, as short pieces (scripts/core/box_timing.py's cut_piece), and these frames are written:

  measurement (groups scope, sample, known): up to 12 rows of the candidates' own tracks (retime.pick_rows); for
      each row the frame at the old pairing O shifted by every d of retime.search_shifts (the frame nearest to
      (round(start x fps) + f) / fps + d / r) and the frame of the corrected pairing N (the helper's frame of
      frame-count f + 1 + L). Scaled to 640 pixels on the long side (what the detector sees), each distinct frame
      once: m/<ms>.jpg, <ms> the frame's time in the upload in milliseconds.
  stage 2 (candidates with role scope): the six frames EvidenceBuilder.build reads for the candidate
      (retime.evidence_frames), at N, full size: b/<person>_<frame>.jpg.
  controls (role control): the same six frames at O: c/<person>_<frame>.jpg.

The box rows come from the box file of the current data set, placed in the run's frame numbers and checked against
the saved event as spike/marking_stills.py does (placement, joined ids, span within one frame), and the candidates'
own tracks are saved for stage 2. Per segment: <out>/<video_key>/segment.json and done.json (a segment with
done.json is skipped, so a later pass retries only the failed ones); failures in <out>/<video_key>/failed.json.

    python spike/retime_frames.py segments.csv candidates.csv <out> --workers 2
"""

import argparse
import csv
import json
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from audit_frames import remote  # noqa: E402
from marking_stills import NotShown, joined, placement  # noqa: E402
from scripts.core import box_timing  # noqa: E402
from scripts.core.config import ProjectConfig  # noqa: E402
from scripts.crowd import retime  # noqa: E402
from scripts.crowd.crowd_source import CrowdVideoDownloader, ftp_credentials  # noqa: E402
from scripts.crowd.crowd_tracks import load_crowd_tracks  # noqa: E402

WAITS = (30, 60, 120, 240)  # seconds between tries of a file-server request
GAP = 4.0  # seconds between needed frames above which a new piece is cut
LEAD = box_timing.PIECE_LEAD_SECONDS
SMALL = 640
CONTEXT = {}  # per worker process: settings, secrets, downloader, evidence settings


def setup():
    config = ProjectConfig.load()
    settings = config.crowd_settings()
    secrets = ftp_credentials()
    downloader = CrowdVideoDownloader(
        base_url=settings["ftp_server"], username=secrets.username, password=secrets.password, token=secrets.token,
        aliases=settings["ftp_aliases"], timeout_seconds=int(settings["download_timeout_seconds"]),
        max_pages=int(settings["download_max_pages"]))
    CONTEXT.update(settings=settings, secrets=secrets, downloader=downloader, evidence=config.evidence_settings())


def frame_size(url, headers):
    command = ["ffprobe", "-v", "error", "-headers", headers, "-rw_timeout", "60000000", "-select_streams", "v:0",
               "-show_entries", "stream=width,height", "-of", "csv=p=0", url]
    done = subprocess.run(command, capture_output=True, text=True, timeout=180)
    width, height = (int(v) for v in done.stdout.strip().splitlines()[0].split(",")[:2])
    return width, height


def tracks(seg, cands, rate, folder):
    """{person: (event, observations of the person, tolerance)} or {person: reason} for candidates not usable."""
    settings, downloader = CONTEXT["settings"], CONTEXT["downloader"]
    row = {"video_key": seg["video_key"], "video_id": seg["video_id"], "current_spans": seg["current_spans"]}
    fps = float(seg["fps"])
    files, out = {}, {}
    for c in cands:
        person = int(c["person_id"])
        event = json.loads(c["event"])
        try:
            part_start, shift, _ = placement(row, rate, int(event["start_frame"]), int(event["end_frame"]))
            if (part_start, shift) not in files:
                path = downloader.download_track_file(
                    seg["video_id"], int(part_start), fps, settings["bbox_ftp_folder"], settings["bbox_ftp_aliases"],
                    folder / f"part_{part_start}")
                if not path:
                    raise NotShown(f"no box file for the part that starts at {part_start} s")
                limit = (int(seg["output_frames"]) or None) if shift == 0 else None
                raw = [replace(o, frame_index=o.frame_index + shift)
                       for o in load_crowd_tracks(path, max_frames=limit)]
                files[(part_start, shift)] = (joined(raw, fps) if seg["crossing_method"] == "crowd_city" else raw,
                                              path.name)
            observations, name = files[(part_start, shift)]
        except NotShown as reason:
            out[person] = f"not usable: {reason}"
            continue
        own = [o for o in observations if o.track_id == person and o.class_id == 0]
        confident = [o.frame_index for o in own if o.confidence >= retime.MIN_CONFIDENCE]
        tolerance = box_timing.span_tolerance((int(event["start_frame"]), int(event["end_frame"])),
                                              (min(confident), max(confident)) if confident else None)
        if tolerance is None:
            out[person] = "not usable: the person's span in the current box file differs from the run's"
            continue
        if tolerance.startswith("shift"):  # the event follows the track as the current file places it
            delta = 1 if tolerance == "shift+1" else -1
            for key in ("start_frame", "end_frame", "transition_start_frame", "transition_end_frame"):
                event[key] = int(event[key]) + delta
        out[person] = (event, own, tolerance, name, part_start, shift)
    return out


def small(image):
    height, width = image.shape[:2]
    scale = SMALL / max(height, width)
    return cv2.resize(image, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA) \
        if scale < 1 else image


def pieces(times):
    """[(begin, end)] covering the times, a new piece where two needed times are more than GAP apart."""
    out = []
    for t in sorted(times):
        if out and t - out[-1][1] <= GAP:
            out[-1][1] = t
        else:
            out.append([t, t])
    return [(a - LEAD, b + LEAD) for a, b in out]


def retry(what, call, *args):
    """call(*args), tried again after WAITS seconds (a slow file server costs time, not the segment)."""
    for wait in WAITS + (None,):
        try:
            return call(*args)
        except Exception as error:  # noqa: BLE001 - the last failure is raised
            if wait is None:
                raise
            print(time.strftime("%F %T"), f"  {what}: {type(error).__name__}; again in {wait} s", flush=True)
            time.sleep(wait)


def source(seg):
    found = remote(seg["video_id"], CONTEXT["settings"], CONTEXT["secrets"])
    if not found:
        raise RuntimeError("no byte-range source")
    return found


def plan_segment(seg, cands, folder):
    """Everything decided before a frame is read (box rows, targets, pieces): plan.json, written once, so that a
    later pass reads exactly the same frames and skips the pieces already read."""
    key = seg["video_key"]
    groups = seg["groups"].split(";")
    measure = any(g in ("scope", "sample") or g.startswith("known") for g in groups)
    url, headers = retry("source", source, seg)
    rate = retry("rate", box_timing.url_rate, url, headers)
    origin = retry("stream start", box_timing.stream_start, url, headers)
    width, height = retry("frame size", frame_size, url, headers)
    start, fps, lead = float(seg["start"]), float(seg["fps"]), int(seg["L"])
    with tempfile.TemporaryDirectory() as tmp:
        people = retry("box file", tracks, seg, cands, rate, Path(tmp))
    usable = {p: v for p, v in people.items() if not isinstance(v, str)}
    targets, rows = [], []  # target: [name, kind, time in the upload, frame-count for the helper or None]
    if measure:
        by_person = {p: [(o.frame_index, (o.box.y2 - o.box.y1) * height) for o in v[1]
                         if o.confidence >= retime.MIN_CONFIDENCE
                         and int(v[0]["start_frame"]) <= o.frame_index <= int(v[0]["end_frame"])]
                     for p, v in usable.items()}
        for n, (person, f) in enumerate(retime.pick_rows(by_person, key)):
            box = next(o.box for o in usable[person][1] if o.frame_index == f)
            t_o = retime.old_time(f, start, fps)
            t_n = box_timing.box_time(start, f + 1 + lead, rate)
            n_shift = round((t_n - t_o) * rate)
            rows.append({"row": n, "person_id": person, "frame": f, "box": [box.x1, box.y1, box.x2, box.y2],
                         "height_px": round((box.y2 - box.y1) * height, 1), "t_old": t_o, "t_new": t_n,
                         "n_shift": n_shift})
            for d in retime.search_shifts(n_shift):
                targets.append([["m", n, d], "near", t_o + d / rate, None])
            targets.append([["m", n, "N"], "helper", t_n, f + 1 + lead])
    positions = CONTEXT["evidence"]["sample_positions"]
    context_seconds = float(CONTEXT["evidence"].get("context_seconds", 0.5))
    roles = {int(c["person_id"]): c["role"] for c in cands}
    saved = {}
    for person, (event, own, tolerance, name, part_start, shift) in usable.items():
        role = roles[person]
        if role not in ("scope", "control"):
            continue
        frames = retime.evidence_frames(event, [o.frame_index for o in own], fps, positions, context_seconds)
        for fi in sorted(set(frames)):
            if role == "scope":
                targets.append([["b", person, fi], "helper", box_timing.box_time(start, fi + 1 + lead, rate),
                                fi + 1 + lead])
            else:
                targets.append([["c", person, fi], "near", retime.old_time(fi, start, fps), None])
        saved[str(person)] = {"role": role, "event": event, "tolerance": tolerance, "box_file": name,
                              "part_start": part_start, "frame_shift": shift, "evidence_frames": frames,
                              "track": [[o.frame_index, o.track_id, o.class_id, o.confidence, o.box.x1, o.box.y1,
                                         o.box.x2, o.box.y2] for o in own]}
    seeks = box_timing.helper().moviepy_seeks(start, rate)
    plan = {"video_key": key, "video_id": seg["video_id"], "start": start, "fps_run": fps, "r": rate,
            "origin": origin, "width": width, "height": height, "L": lead, "route": seg["route"], "groups": groups,
            "provenance": box_timing.provenance("time", rate),
            "candidates": {str(p): (v if isinstance(v, str) else "usable") for p, v in people.items()},
            "rows": rows, "targets": targets, "pieces": pieces([x[2] for x in targets]), "stage2": saved,
            "needs_start_lead": any(x[1] == "helper" for x in targets) and seeks}
    (folder / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
    return plan


def read_piece(plan, n_piece, url, headers, start_lead, folder, tmp):
    """The targets of one piece: {target name as text: {file, asked, shown} or None}."""
    begin, end = plan["pieces"][n_piece]
    start, rate, origin = plan["start"], plan["r"], plan["origin"]
    inside = [x for x in plan["targets"] if begin <= x[2] <= end]
    path = tmp / f"piece_{n_piece}.nut"
    offset = box_timing.cut_piece(url, headers, begin, end, path, origin)
    helper = box_timing.BoxFrames(path, start, rate, offset=offset, start_lead=start_lead)
    near = box_timing.BoxFrames(path, start, rate, offset=offset)
    results = {}
    try:
        for name, kind, t, k in sorted(inside, key=lambda x: x[2]):
            if kind == "helper":
                image = helper.frame(k)
                shown = helper.last_time
            else:
                image = near.reader.frame_at(t - offset + 0.5 / rate)
                shown = None if near.reader.last_time is None else near.reader.last_time + offset
                if shown is not None and abs(shown - t) > 2.0 / rate:  # before the video, or in a gap
                    image = None
            if image is None or shown is None:
                results[json.dumps(name)] = None
                continue
            if name[0] == "m":
                file = f"m/{round(shown * 1000):09d}.jpg"
                if not (folder / file).is_file():
                    (folder / "m").mkdir(exist_ok=True)
                    cv2.imwrite(str(folder / file), small(image), [cv2.IMWRITE_JPEG_QUALITY, 92])
            else:
                file = f"{name[0]}/{name[1]}_{name[2]:06d}.jpg"
                (folder / name[0]).mkdir(exist_ok=True)
                cv2.imwrite(str(folder / file), image, [cv2.IMWRITE_JPEG_QUALITY, 97])
            results[json.dumps(name)] = {"file": file, "asked": round(t, 6), "shown": round(shown, 6)}
    finally:
        helper.close()
        near.close()
        path.unlink(missing_ok=True)
    return results


def read_segment(seg, cands, root):
    key = seg["video_key"]
    folder = root / key
    if (folder / "done.json").is_file():
        return key, "exists"
    started = time.time()
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "failed.json").unlink(missing_ok=True)
    plan = json.loads((folder / "plan.json").read_text()) if (folder / "plan.json").is_file() else \
        plan_segment(seg, cands, folder)
    url, headers = retry("source", source, seg)
    state = folder / "pieces"
    state.mkdir(exist_ok=True)
    start_lead = None
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        if plan["needs_start_lead"]:
            lead_file = state / "start_lead.json"
            if lead_file.is_file():
                start_lead = json.loads(lead_file.read_text())["start_lead"]
            else:
                def measure_lead():
                    piece = tmp / "segment_start.nut"
                    offset = box_timing.cut_piece(url, headers, plan["start"] - LEAD, plan["start"] + LEAD, piece,
                                                  plan["origin"])
                    probe = box_timing.BoxFrames(piece, plan["start"], plan["r"], offset=offset)
                    try:
                        return probe.segment_lead()
                    finally:
                        probe.close()
                start_lead = retry("segment start", measure_lead)
                lead_file.write_text(json.dumps({"start_lead": start_lead}))
        failed = []
        order = list(range(len(plan["pieces"])))
        for attempt in (1, 2):  # a piece that failed in every try is tried once more at the end
            for n_piece in order:
                if (state / f"{n_piece}.json").is_file():
                    continue
                try:
                    got = retry(f"piece {n_piece}", read_piece, plan, n_piece, url, headers, start_lead, folder, tmp)
                    (state / f"{n_piece}.json").write_text(json.dumps(got))
                except Exception as error:  # noqa: BLE001 - listed; the segment stays open for a later pass
                    if attempt == 2:
                        failed.append(f"piece {n_piece}: {type(error).__name__}: {error}")
            order = [n for n in order if not (state / f"{n}.json").is_file()]
            if not order:
                break
    if failed:
        raise RuntimeError(f"{len(failed)} of {len(plan['pieces'])} pieces not read; " + failed[0])
    results = {}
    for n_piece in range(len(plan["pieces"])):
        results.update(json.loads((state / f"{n_piece}.json").read_text()))

    def got(name):
        return results.get(json.dumps(name))
    measured = [{"row": x[0][1], "shift": x[0][2], **(got(x[0]) or {"file": None})}
                for x in plan["targets"] if x[0][0] == "m"]
    stage2 = {p: {**v, "frames": {str(fi): got(["b" if v["role"] == "scope" else "c", int(p), fi])
                                  for fi in sorted(set(v["evidence_frames"]))}}
              for p, v in plan["stage2"].items()}
    info = {k: v for k, v in plan.items() if k not in ("targets", "stage2")}
    info.update(start_lead=start_lead, measured=measured, stage2=stage2, seconds=round(time.time() - started, 1))
    (folder / "segment.json").write_text(json.dumps(info), encoding="utf-8")
    missing = sum(1 for v in results.values() if v is None)
    written = len({v["file"] for v in results.values() if v and v["file"].startswith("m/")})
    status = (f"ok, {len(plan['rows'])} rows, {written} measurement frames, {len(stage2)} stage-2 candidates, "
              f"{missing} frames not read, {sum(v != 'usable' for v in plan['candidates'].values())} candidates "
              f"not usable, {len(plan['pieces'])} pieces, {info['seconds']} s")
    (folder / "done.json").write_text(json.dumps({"status": status}), encoding="utf-8")
    return key, status


def work(args):
    seg, cands, root = args
    if not CONTEXT:
        setup()
    try:
        return read_segment(seg, cands, Path(root))
    except Exception as error:  # noqa: BLE001 - recorded, the next pass retries
        folder = Path(root) / seg["video_key"]
        folder.mkdir(parents=True, exist_ok=True)
        text = f"{type(error).__name__}: {error}"
        (folder / "failed.json").write_text(json.dumps({"error": text, "trace": traceback.format_exc()[-2000:]}))
        return seg["video_key"], f"failed: {text}"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("segments", type=Path)
    parser.add_argument("candidates", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=2, help="file-server readers at once")
    parser.add_argument("--only", nargs="*", help="only these video keys")
    parser.add_argument("--first", nargs="*", default=[], help="these video keys before all others (a test set)")
    args = parser.parse_args()
    if not shutil.which("ffmpeg"):
        raise SystemExit("ffmpeg is needed")
    box_timing.provenance("time", None)  # fails here if the helper is missing
    segments = list(csv.DictReader(open(args.segments, encoding="utf-8")))
    cands = {}
    for c in csv.DictReader(open(args.candidates, encoding="utf-8")):
        cands.setdefault(c["video_key"], []).append(c)
    if args.only:
        segments = [s for s in segments if s["video_key"] in set(args.only)]
    # known cases first (the self-test), then the segments in scope, the controls, the sample
    order = {"known": 0, "scope": 1, "control": 2, "sample": 3}
    first = {k: n for n, k in enumerate(args.first)}
    segments.sort(key=lambda s: (first.get(s["video_key"], len(first)),
                                 min(order[g.split(":")[0]] for g in s["groups"].split(";")), s["video_key"]))
    args.output.mkdir(parents=True, exist_ok=True)
    print(time.strftime("%F %T"), f"{len(segments)} segments, {args.workers} readers", flush=True)
    jobs = [(s, cands.get(s["video_key"], []), str(args.output)) for s in segments]
    failed = 0
    with ProcessPoolExecutor(args.workers) as pool:
        for n, (key, status) in enumerate(pool.map(work, jobs), start=1):
            failed += status.startswith("failed")
            print(time.strftime("%F %T"), f"{n}/{len(jobs)} {key}: {status}", flush=True)
    print("FRAMES_PASS_DONE" if not failed else f"FRAMES_PASS_PARTIAL {failed} of {len(jobs)} failed", flush=True)
    sys.exit(0 if not failed else 3)  # 3: partial; the pieces read are kept and a later pass resumes


if __name__ == "__main__":
    main()
