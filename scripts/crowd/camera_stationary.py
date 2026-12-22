"""Whether the camera car stands still, from the tracked boxes of the objects around it (no video needed).

When the car moves, roadside objects (parked cars, signs, traffic lights) shift and grow in the picture; when it
stands, most of them keep their place. For every pair of detections of one tracked non-person object half a second
apart, the shift is measured in box heights per second (p = hypot(dx, dy) / mean height / dt) and the change of size
as |log(h2 / h1)| / dt (g). Each second of footage gets the median and lower quartile of p and g over the pairs whose
midpoint falls in it, the share of pairs with p and g both below 0.05 per second ("static"), the share of tracks
whose median p and g in that second are below it, and the number of tracks; each also as a centred running mean over
3 and 5 seconds. A second with fewer than --min-tracks tracks has no state. With --lane-band, boxes centred in the
middle 30% of the width are left out (a vehicle ahead in the same lane keeps its place while both move); both
versions are calibrated.

  jaad   calibration and validation on JAAD, whose ego-vehicle action is annotated per frame (stopped against
         moving_slow, moving_fast, accelerating, decelerating; a second takes the action of most of its frames):
         the YOLO tracks of the JAAD clips (frame_index, track_id, class_id, confidence, x1, y1, x2, y2, normalised).
         The feature and its threshold are chosen on the JAAD train and val clips (largest AUC; Youden threshold);
         AUC, sensitivity and specificity for "stopped" on the test clips with a bootstrap over clips (seed 0).
  crowd  the counted segments' CROWD box files (yolo-id, x-center, y-center, width, height, unique-id, confidence,
         frame-count), read as one tar stream on stdin (or from --box-dir), with the calibrated rule: per segment the
         seconds with a state and the stationary ones; per judged crossing the stationary share of the seconds from
         one second before its transition to one second after (frames of the box file); per audit window the
         stationary share of its 10 s; and the first and last frame-count of the crossing's person track (yolo-id 0,
         unique-id = person_id) in the file, against the run's track frames (identity check of the box file).
         Both with the Youden threshold and with a strict one (95% specificity on the JAAD fit clips).

Seconds of a segment are counted from frame-count 1 at the segment's start; the box timing correction of the run
(scripts/core/box_timing.py) is not applied, which at one-second resolution moves at most the segments listed in
configs/timing_affected_segments.csv (reported).

    uv run --no-project -p 3.12 --with 'pandas>=3' --with numpy python scripts/crowd/camera_stationary.py jaad \\
        --tracks JAAD_TRACKS_ROOT --vehicle ANNOTATIONS_VEHICLE --splits SPLIT_IDS --output-dir OUT \\
        --name calibration_all   (and --lane-band --name calibration_band)
    ssh STORAGE 'tar cf - -C BOX_DIR --verbatim-files-from -T -' < names.txt | uv run ... \\
        python scripts/crowd/camera_stationary.py crowd --calibration all=OUT/calibration_all.json \\
        band=OUT/calibration_band.json --release RELEASE --segment-fps SEGMENT_FPS --box-names NAMES.csv \\
        --output-dir OUT2
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import tarfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exclusions import read_windows  # noqa: E402

SPAN_SECONDS = 0.5
STATIC_RATE = 0.05
BASE = ("med_p", "q25_p", "med_g", "q25_g", "static_share", "static_tracks_share")
LANE_BAND = (0.35, 0.65)  # with --lane-band, boxes centred here are left out (a lead vehicle keeps its place)
SMOOTH = (1, 3, 5)  # centred running mean over this many seconds (seconds without a state left out)
FEATURES = tuple(f"{b}_s{k}" for k in SMOOTH for b in BASE)
SEED = 0


# ---------------------------------------------------------------- features

def pair_rates(boxes: pd.DataFrame, fps: float, band: bool = False) -> pd.DataFrame:
    """Pairs of detections of one non-person track SPAN_SECONDS apart (up to 2 frames later if the exact frame is
    missing). boxes: frame, track, cls, x, y, h (normalised centre and height). Returns frame_mid, track, p, g."""
    keep = (boxes.cls != 0) & (boxes.track >= 0) & (boxes.h > 0)
    if band:
        keep &= ~boxes.x.between(*LANE_BAND)
    b = boxes[keep][["frame", "track", "x", "y", "h"]]
    b = b.drop_duplicates(["track", "frame"])
    span = max(1, int(round(SPAN_SECONDS * fps)))
    out = []
    taken = pd.Series(False, index=b.index)
    for extra in (0, 1, 2):
        later = b.assign(frame=b.frame - span - extra)
        m = b[~taken.loc[b.index].to_numpy()].reset_index().merge(later, on=["track", "frame"], suffixes=("", "_2"))
        if m.empty:
            continue
        taken.loc[m["index"]] = True
        dt = (span + extra) / fps
        hm = (m.h + m.h_2) / 2
        out.append(pd.DataFrame({"frame_mid": m.frame + (span + extra) / 2, "track": m.track,
                                 "p": np.hypot(m.x_2 - m.x, m.y_2 - m.y) / hm / dt,
                                 "g": np.abs(np.log(m.h_2 / m.h)) / dt}))
    if not out:
        return pd.DataFrame(columns=["frame_mid", "track", "p", "g"])
    return pd.concat(out, ignore_index=True)


def second_features(pairs: pd.DataFrame, fps: float, first_frame: float = 0.0) -> pd.DataFrame:
    """Per second (index from first_frame): tracks, med_p, q25_p, med_g, q25_g, static_share."""
    if pairs.empty:
        return pd.DataFrame(columns=["second", "tracks", *BASE])
    p = pairs.assign(second=np.floor((pairs.frame_mid - first_frame) / fps).astype(int),
                     static=((pairs.p < STATIC_RATE) & (pairs.g < STATIC_RATE)).astype(float))
    g = p.groupby("second")
    per_track = p.groupby(["second", "track"])[["p", "g"]].median()
    track_static = ((per_track.p < STATIC_RATE) & (per_track.g < STATIC_RATE)).groupby("second").mean()
    return pd.DataFrame({"tracks": g.track.nunique(), "med_p": g.p.median(), "q25_p": g.p.quantile(0.25),
                         "med_g": g.g.median(), "q25_g": g.g.quantile(0.25),
                         "static_share": g.static.mean(), "static_tracks_share": track_static}).reset_index()


def smoothed(features: pd.DataFrame, min_tracks: int) -> pd.DataFrame:
    """Adds FEATURES: each base feature as a centred running mean over SMOOTH seconds of one clip or segment, from
    the seconds with at least min_tracks tracks."""
    f = features.sort_values("second").reset_index(drop=True)
    if f.empty:
        return f.assign(**{c: pd.Series(dtype=float) for c in FEATURES})
    full = f.set_index("second").reindex(range(int(f.second.min()), int(f.second.max()) + 1))
    ok = full.tracks >= min_tracks
    for k in SMOOTH:
        for b in BASE:
            full[f"{b}_s{k}"] = full[b].where(ok).rolling(k, center=True, min_periods=1).mean()
    return full.loc[f.second.to_numpy()].reset_index().rename(columns={"index": "second"})


def stationary(features: pd.DataFrame, rule: dict) -> pd.Series:
    """1.0 stationary, 0.0 moving, NaN without a state (too few tracks)."""
    v = features[rule["feature"]]
    s = (v >= rule["threshold"]) if rule["direction"] == "high_is_stationary" else (v <= rule["threshold"])
    s = s.astype(float)
    s[features.tracks < rule["min_tracks"]] = np.nan
    return s


# ---------------------------------------------------------------- JAAD

def auc(score: np.ndarray, label: np.ndarray) -> float:
    """Probability that a positive (label 1) has a higher score than a negative (ties count half)."""
    score, label = np.asarray(score, float), np.asarray(label, int)
    pos, neg = score[label == 1], score[label == 0]
    if not len(pos) or not len(neg):
        return float("nan")
    ranks = pd.Series(np.concatenate([pos, neg])).rank().to_numpy()
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def youden(score: np.ndarray, label: np.ndarray) -> tuple[float, float]:
    """Threshold t (stationary when score >= t) with the largest sensitivity + specificity - 1, and that value."""
    best = (float("nan"), -1.0)
    for t in np.unique(np.quantile(score, np.linspace(0.01, 0.99, 197))):
        pred = score >= t
        j = pred[label == 1].mean() + (~pred[label == 0]).mean() - 1
        if j > best[1]:
            best = (float(t), float(j))
    return best


def jaad_actions(xml_path: Path) -> pd.Series:
    root = ET.parse(xml_path).getroot()
    return pd.Series({int(f.get("id")): f.get("action") for f in root.iter("frame")})


def jaad_table(tracks_root: Path, vehicle: Path, splits: Path, min_tracks: int, band: bool,
               fps: float = 30.0) -> pd.DataFrame:
    """Per second of each JAAD clip: features, the ego vehicle's state (1 stopped) and the split."""
    split_of = {}
    for split in ("train", "val", "test"):
        for name in (splits / f"{split}.txt").read_text().split():
            split_of[name] = split
    rows = []
    for csv_path in sorted(tracks_root.glob("*/tracks/video_*.csv")):
        clip = csv_path.stem
        xml_path = vehicle / f"{clip}_vehicle.xml"
        if clip not in split_of or not xml_path.exists():
            continue
        t = pd.read_csv(csv_path)
        boxes = pd.DataFrame({"frame": t.frame_index, "track": t.track_id, "cls": t.class_id,
                              "x": (t.x1 + t.x2) / 2, "y": (t.y1 + t.y2) / 2, "h": t.y2 - t.y1})
        f = smoothed(second_features(pair_rates(boxes, fps, band), fps), min_tracks)
        act = jaad_actions(xml_path)
        sec = pd.DataFrame({"second": act.index // int(fps), "stopped": (act == "stopped").astype(float).to_numpy()})
        truth = sec.groupby("second").stopped.mean()
        share_stopped = f.second.map(truth)
        f["stopped"] = (share_stopped >= 0.5).astype(float).where(share_stopped.notna())
        rows.append(f.assign(clip=clip, split=split_of[clip]))
    return pd.concat(rows, ignore_index=True).dropna(subset=["stopped"])


def calibrate(table: pd.DataFrame, min_tracks: int, boot: int = 1000) -> dict:
    fit = table[table.split.isin(["train", "val"]) & (table.tracks >= min_tracks)]
    test = table[(table.split == "test") & (table.tracks >= min_tracks)]
    out = {"min_tracks": min_tracks, "span_seconds": SPAN_SECONDS, "static_rate": STATIC_RATE,
           "seconds_fit": len(fit), "seconds_test": len(test), "clips_fit": int(fit["clip"].nunique()),
           "clips_test": int(test["clip"].nunique()), "stopped_share_fit": float(fit.stopped.mean()),
           "stopped_share_test": float(test.stopped.mean()),
           "seconds_without_state_share": float((table.tracks < min_tracks).mean()), "features": {}}
    for feat in FEATURES:  # a high static share, or low rates, mean stationary
        sign = 1 if feat.startswith("static") else -1
        out["features"][feat] = {"auc_fit": auc(sign * fit[feat].to_numpy(), fit.stopped.to_numpy()),
                                 "auc_test": auc(sign * test[feat].to_numpy(), test.stopped.to_numpy())}
    feat = max(FEATURES, key=lambda k: out["features"][k]["auc_fit"])
    sign = 1 if feat.startswith("static") else -1
    t, j = youden(sign * fit[feat].to_numpy(), fit.stopped.to_numpy())
    moving_scores = sign * fit.loc[fit.stopped == 0, feat].dropna().to_numpy()
    strict = float(np.quantile(moving_scores, 0.95))  # 95% of the moving seconds of the fit clips below it
    rule = {"feature": feat, "threshold": sign * t, "min_tracks": min_tracks,
            "direction": "high_is_stationary" if sign == 1 else "low_is_stationary", "youden_fit": j,
            "threshold_strict": sign * np.nextafter(strict, np.inf)}
    out["rule"] = rule
    strict_rule = {**rule, "threshold": rule["threshold_strict"]}

    def metrics(d: pd.DataFrame) -> tuple[float, float, float]:
        pred = stationary(d, rule).to_numpy() == 1
        y = d.stopped.to_numpy() == 1
        return float(pred[y].mean()), float((~pred[~y]).mean()), auc(sign * d[feat].to_numpy(), y.astype(int))

    sens, spec, a = metrics(test)
    rng = np.random.default_rng(SEED)
    clips = test["clip"].unique()
    groups = {c: g for c, g in test.groupby("clip")}
    draws = []
    for _ in range(boot):
        d = pd.concat([groups[c] for c in rng.choice(clips, len(clips))], ignore_index=True)
        if d.stopped.nunique() == 2:
            draws.append(metrics(d))
    draws = np.array(draws)
    lo, hi = np.percentile(draws, 2.5, axis=0), np.percentile(draws, 97.5, axis=0)
    out["test"] = {"sensitivity_stopped": sens, "sensitivity_low": lo[0], "sensitivity_high": hi[0],
                   "specificity_moving": spec, "specificity_low": lo[1], "specificity_high": hi[1],
                   "auc": a, "auc_low": lo[2], "auc_high": hi[2], "bootstrap_replicates": len(draws),
                   "seed": SEED}
    pred = stationary(test, strict_rule).to_numpy() == 1
    y = test.stopped.to_numpy() == 1
    out["test_strict"] = {"sensitivity_stopped": float(pred[y].mean()),
                          "specificity_moving": float((~pred[~y]).mean())}
    return out


# ---------------------------------------------------------------- CROWD

def read_box_file(handle, name: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(non-person boxes as frame, track, cls, x, y, h; person rows as frame, track)."""
    t = pd.read_csv(handle, usecols=["yolo-id", "y-center", "x-center", "height", "unique-id", "frame-count"])
    boxes = pd.DataFrame({"frame": t["frame-count"], "track": t["unique-id"], "cls": t["yolo-id"],
                          "x": t["x-center"], "y": t["y-center"], "h": t["height"]})
    people = boxes.loc[boxes.cls == 0, ["frame", "track"]]
    return boxes, people


def segment_states(boxes: pd.DataFrame, fps: float, rule: dict) -> pd.DataFrame:
    """Per second from frame-count 1: tracks and state (1 stationary, 0 moving, NaN none)."""
    pairs = pair_rates(boxes, fps, rule.get("lane_band", False))
    f = smoothed(second_features(pairs, fps, first_frame=1.0), rule["min_tracks"])
    f["state"] = stationary(f, rule)
    f["state_strict"] = stationary(f, {**rule, "threshold": rule["threshold_strict"]})
    return f


def share(states: pd.Series, first: int, last: int) -> tuple[float, int]:
    """(stationary share of the seconds first..last that have a state, number of such seconds)."""
    s = states.reindex(range(first, last + 1)).dropna()
    return (float(s.mean()) if len(s) else float("nan")), len(s)


def crowd(args) -> None:
    rules = {}
    for item in args.calibration:  # NAME=PATH
        name, path = item.split("=", 1)
        rules[name] = json.loads(Path(path).read_text())["rule"]
    names = pd.read_csv(args.box_names)  # video_key, box_file
    fps = pd.read_csv(args.segment_fps).set_index("video_key").fps
    cross = pd.read_csv(args.release / "crossings.csv", low_memory=False)
    cross = cross[cross.jaywalking_label.isin(["JAYWALKING", "COMPLIANT"]) & cross.segment_counts_match_summary]
    windows = read_windows(args.release / "audit_windows.csv")
    seg_start = {k: int(re.search(r"_s(\d+)_e\d+$", k).group(1)) for k in names.video_key}
    by_file = {}
    for key, fname in zip(names.video_key, names.box_file):
        by_file.setdefault(fname, []).append(key)
    cross_by = {k: g for k, g in cross.groupby("video_key")}
    win_by = {k: g for k, g in windows.groupby("video_key")}
    seg_rows, cross_rows, win_rows = [], [], []

    def handle_file(fname: str, handle) -> None:
        boxes, people = read_box_file(handle, fname)
        person_frames = people.groupby("track").frame.agg(["min", "max"])
        for key in by_file.get(fname, []):
            rate = float(fps.get(key, 30.0))
            # state series per calibration and threshold: {name: series}, name or name_strict
            series = {}
            for name, rule in rules.items():
                st = segment_states(boxes, rate, rule).set_index("second")
                series[name], series[f"{name}_strict"] = st.state, st.state_strict
            seg = {"video_key": key, "box_file": fname, "fps": rate}
            for name, st in series.items():
                seg[f"seconds_with_state_{name}"] = int(st.notna().sum())
                seg[f"seconds_stationary_{name}"] = float(st.fillna(0).sum())
            seg_rows.append(seg)
            for r in cross_by.get(key, pd.DataFrame()).itertuples():
                # run frames are 0-based (frame-count - 1); the second before and the one after the transition
                a = int(math.floor(r.transition_start_frame / rate)) - 1
                b = int(math.floor(r.transition_end_frame / rate)) + 1
                pf = person_frames.loc[r.person_id] if r.person_id in person_frames.index else None
                row = {"video_key": key, "person_id": r.person_id, "label": r.jaywalking_label,
                       "track_start_frame": r.track_start_frame, "track_end_frame": r.track_end_frame,
                       "file_person_first_frame": None if pf is None else int(pf["min"]),
                       "file_person_last_frame": None if pf is None else int(pf["max"])}
                for name, st in series.items():
                    row[f"stationary_share_{name}"], row[f"seconds_with_state_{name}"] = share(st, a, b)
                cross_rows.append(row)
            for r in win_by.get(key, pd.DataFrame()).itertuples():
                a = int(r.start_second) - seg_start[key]
                row = {"clip_id": r.clip_id, "video_key": key}
                for name, st in series.items():
                    row[f"stationary_share_{name}"], row[f"seconds_with_state_{name}"] = share(
                        st, a, a + int(r.seconds) - 1)
                win_rows.append(row)

    done = set()
    if args.box_dir:
        for fname in sorted(by_file):
            path = args.box_dir / fname
            if path.exists():
                with path.open() as h:
                    handle_file(fname, h)
                done.add(fname)
    else:
        with tarfile.open(fileobj=sys.stdin.buffer, mode="r|") as tar:
            for member in tar:
                if member.isfile():
                    fname = Path(member.name).name
                    handle_file(fname, tar.extractfile(member))
                    done.add(fname)
                    if len(done) % 500 == 0:
                        print(f"{len(done)} files", flush=True)
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(seg_rows).to_csv(out / f"segments_state{args.tag}.csv", index=False)
    pd.DataFrame(cross_rows).to_csv(out / f"crossings_state{args.tag}.csv", index=False)
    pd.DataFrame(win_rows).to_csv(out / f"windows_state{args.tag}.csv", index=False)
    missing = sorted(set(by_file) - done)
    (out / f"missing_box_files{args.tag}.txt").write_text("\n".join(missing) + ("\n" if missing else ""))
    print(f"files read {len(done)}, missing {len(missing)}, segments {len(seg_rows)}, crossings {len(cross_rows)}, "
          f"windows {len(win_rows)}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="part", required=True)
    j = sub.add_parser("jaad")
    j.add_argument("--tracks", type=Path, required=True, help="folder with {train,val,test}/tracks/video_*.csv")
    j.add_argument("--vehicle", type=Path, required=True, help="JAAD annotations_vehicle")
    j.add_argument("--splits", type=Path, required=True, help="JAAD split_ids/default")
    j.add_argument("--min-tracks", type=int, default=2)
    j.add_argument("--lane-band", action="store_true", help="leave out boxes centred in the middle 30%% of the width")
    j.add_argument("--name", default="jaad_calibration", help="output file name (without .json)")
    j.add_argument("--boot", type=int, default=1000)
    j.add_argument("--output-dir", type=Path, required=True)
    c = sub.add_parser("crowd")
    c.add_argument("--calibration", nargs="+", required=True, help="NAME=PATH of jaad's output, one or more")
    c.add_argument("--release", type=Path, required=True)
    c.add_argument("--segment-fps", type=Path, required=True)
    c.add_argument("--box-names", type=Path, required=True, help="csv: video_key, box_file")
    c.add_argument("--box-dir", type=Path, help="read the box files from here instead of a tar stream on stdin")
    c.add_argument("--tag", default="")
    c.add_argument("--output-dir", type=Path, required=True)
    args = p.parse_args()
    if args.part == "jaad":
        args.output_dir.mkdir(parents=True, exist_ok=True)
        table = jaad_table(args.tracks, args.vehicle, args.splits, args.min_tracks, args.lane_band)
        table.to_csv(args.output_dir / f"{args.name}_seconds.csv", index=False)
        res = calibrate(table, args.min_tracks, args.boot)
        res["rule"]["lane_band"] = bool(args.lane_band)
        (args.output_dir / f"{args.name}.json").write_text(json.dumps(res, indent=1))
        print(json.dumps(res, indent=1))
    else:
        crowd(args)


if __name__ == "__main__":
    main()
