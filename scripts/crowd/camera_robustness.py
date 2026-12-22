"""Robustness of the u-s relation to the camera car standing still.

A car stopped at a red light sees many crossings at the signal, while people crossing away from a facility avoid
crossing in front of a moving car, so the chance that a crossing is filmed may differ between the car's states. The
car's state per second comes from camera_stationary.py (tracked boxes of the objects around the car, calibrated on
JAAD's annotated ego-vehicle action); a crossing's stationary share covers one second before to one second after its
transition, a window's its 10 s. A crossing whose person track does not start in the box file at the run's first
frame (frame-count 0 to 2 after it) has no state, as has one without a
box file or without enough tracked objects; such crossings and windows are kept unchanged in every variant.

Variants, each for both audit models and for each state definition (all objects or without the lane band, Youden or
strict threshold; the first is the primary one):
  baseline          as counted (reproduces the country and locality tables).
  moving_crossings  crossings made while the car stood (stationary share >= 0.5) left out of u; all windows.
  moving_both       the same, and windows in which the car stood left out of s.
  moving_weighted   every crossing and window weighted by the share of its seconds in which the car moved.
Descriptive: share of time stationary (overall and per country), the stationary share of crossings without and at a
marking and of windows with and without a facility, with intervals from 2,000 bootstrap resamples of segments (seed
0); the JAAD validation of the rule.

Planned robustness analysis (internal review, sampling by the camera car). Association only.

    uv run --no-project -p 3.12 --with 'pandas>=3' --with statsmodels --with scipy \\
        python scripts/crowd/camera_robustness.py --release RELEASE --states STATES_DIR \\
        --countries 'countries/A1_countries_{audit}.csv' --localities 'localities/J_localities_primary_{audit}.csv' \\
        --output-dir OUT
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from exposure_tables import (AUDITS, check_counts, controls_of, estimates, flat, load_crossings,  # noqa: E402
                             load_windows, tables)

STATES = ("all", "all_strict", "band", "band_strict")
SEED, BOOT = 0, 2000


def read_parts(folder: Path, stem: str) -> pd.DataFrame:
    return pd.concat([pd.read_csv(p) for p in sorted(folder.glob(f"{stem}*.csv"))], ignore_index=True)


def identity_ok(c: pd.DataFrame) -> pd.Series:
    # the run's frames are frame-count - 1, so the same track starts 1 later in the file; its end can differ, as the
    # run's track may run on past the file's last box of that id, so only the start is compared
    first = c.file_person_first_frame - c.track_start_frame
    return first.between(0, 2)


def attach_states(cross: pd.DataFrame, windows: pd.DataFrame, folder: Path) -> tuple:
    cs = read_parts(folder, "crossings_state").drop_duplicates(["video_key", "person_id"])
    ok = identity_ok(cs)
    for s in STATES:
        cs.loc[~ok, f"stationary_share_{s}"] = np.nan
    cols = [f"stationary_share_{s}" for s in STATES]
    c = cross.merge(cs[["video_key", "person_id", *cols]], on=["video_key", "person_id"], how="left")
    ws = read_parts(folder, "windows_state").drop_duplicates("clip_id")
    w = windows.merge(ws[["clip_id", *cols]], on="clip_id", how="left")
    info = {"crossings": len(c), "crossings_in_box_files": len(cs), "identity_ok": int(ok.sum()),
            "crossings_with_state": {s: int(c[f"stationary_share_{s}"].notna().sum()) for s in STATES},
            "windows": len(w), "windows_with_state": {s: int(w[f"stationary_share_{s}"].notna().sum())
                                                      for s in STATES}}
    return c, w, info


def weights(d: pd.DataFrame, state: str) -> pd.DataFrame:
    v = d[f"stationary_share_{state}"]
    return d.assign(w_moving=(v.isna() | (v < 0.5)).astype(float), w_weighted=(1 - v).fillna(1.0))


def boot_share(d: pd.DataFrame, value: str, group: str, boot: int = BOOT) -> dict:
    """Mean of value per level of group (0/1) and their difference; bootstrap over segments."""
    d = d.dropna(subset=[value])
    keys = d.video_key.to_numpy()
    uniq, inv = np.unique(keys, return_inverse=True)
    g = d[group].to_numpy()
    v = d[value].to_numpy()
    sums = np.zeros((len(uniq), 4))
    np.add.at(sums, inv, np.column_stack([v * (g == 1), g == 1, v * (g == 0), g == 0]))
    tot = sums.sum(axis=0)
    point = (tot[0] / tot[1], tot[2] / tot[3])
    rng = np.random.default_rng(SEED)
    draws = []
    with np.errstate(divide="ignore", invalid="ignore"):
        for _ in range(boot):
            t = sums[rng.integers(0, len(uniq), len(uniq))].sum(axis=0)
            draws.append((t[0] / t[1], t[2] / t[3], t[0] / t[1] - t[2] / t[3]))
    lo, hi = np.nanpercentile(draws, [2.5, 97.5], axis=0)
    return {f"{group}_1": point[0], f"{group}_1_low": lo[0], f"{group}_1_high": hi[0], f"{group}_0": point[1],
            f"{group}_0_low": lo[1], f"{group}_0_high": hi[1], "difference": point[0] - point[1],
            "difference_low": lo[2], "difference_high": hi[2], "n": len(d), "segments": len(uniq)}


def time_shares(folder: Path, release: Path) -> dict:
    seg = read_parts(folder, "segments_state").drop_duplicates("video_key")
    seg = seg.merge(pd.read_csv(release / "segments.csv")[["video_key", "country"]], on="video_key")
    out = {"segments_with_box_file": len(seg)}
    for s in STATES:
        tot = seg[[f"seconds_stationary_{s}", f"seconds_with_state_{s}"]].sum()
        per = seg.groupby("country")[[f"seconds_stationary_{s}", f"seconds_with_state_{s}"]].sum()
        share = per.iloc[:, 0] / per.iloc[:, 1]
        out[s] = {"stationary_share_of_time": float(tot.iloc[0] / tot.iloc[1]),
                  "seconds_with_state": float(tot.iloc[1]),
                  "by_country_median": float(share.median()), "by_country_min": float(share.min()),
                  "min_country": share.idxmin(), "by_country_max": float(share.max()), "max_country": share.idxmax()}
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--release", type=Path, required=True)
    p.add_argument("--states", type=Path, required=True, help="camera_stationary.py output (crowd and jaad parts)")
    p.add_argument("--countries", required=True, help="country table per audit model, with {audit}")
    p.add_argument("--localities", required=True, help="locality table per audit model, with {audit}")
    p.add_argument("--boot", type=int, default=BOOT)
    p.add_argument("--output-dir", type=Path, required=True)
    args = p.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out = {"jaad_validation": {}, "time": time_shares(args.states, args.release), "checks": {}, "shares": {}}
    for name in ("all", "band"):
        cal = args.states / f"calibration_{name}.json"
        if cal.exists():
            j = json.loads(cal.read_text())
            out["jaad_validation"][name] = {"rule": j["rule"], "test": j["test"], "test_strict": j["test_strict"],
                                            "seconds_test": j["seconds_test"], "clips_test": j["clips_test"]}
    cross = load_crossings(args.release)
    rows = []
    for audit in AUDITS:
        c, w, info = attach_states(cross, load_windows(args.release, audit), args.states)
        out["checks"][audit] = {**info, "countries_differing_from_country_table": check_counts(
            tables(c, w, ["country"]), pd.read_csv(args.countries.format(audit=audit)), ["country"],
            {"unmarked": "unmarked", "marked": "marked", "windows": "windows", "none": "none"}),
            "localities_differing_from_locality_table": check_counts(
                tables(c, w, ["country", "locality"]).query("windows > 0"),
                pd.read_csv(args.localities.format(audit=audit)).query("windows > 0"), ["country", "locality"],
                {"unmarked": "unmarked", "judged": "judged", "windows": "windows", "k": "k"})}
        ctl = controls_of(args.countries.format(audit=audit))
        rows += flat("baseline", audit, estimates(c, w, ctl), state="as counted")
        for s in STATES:
            cw, ww = weights(c, s), weights(w, s)
            rows += flat("moving_crossings", audit, estimates(cw, ww, ctl, cw="w_moving"), state=s)
            rows += flat("moving_both", audit, estimates(cw, ww, ctl, cw="w_moving", ww="w_moving"), state=s)
            rows += flat("moving_weighted", audit, estimates(cw, ww, ctl, cw="w_weighted", ww="w_weighted"), state=s)
            col = f"stationary_share_{s}"
            out["shares"][f"{audit}_{s}"] = {
                "crossings_unmarked_vs_marked": boot_share(c, col, "unmarked", args.boot) if audit == "qwen" else None,
                "windows_none_vs_facility": boot_share(w, col, "none", args.boot)}
    res = pd.DataFrame(rows)
    base = res[res.variant == "baseline"].set_index(["audit_model", "estimate_of"]).estimate
    res["baseline_estimate"] = [base[(a, e)] for a, e in zip(res.audit_model, res.estimate_of)]
    res.to_csv(args.output_dir / "camera_robustness.csv", index=False)
    out["estimates"] = res.to_dict(orient="records")
    (args.output_dir / "camera_robustness.json").write_text(json.dumps(out, indent=1, default=float))
    with pd.option_context("display.width", 200, "display.max_columns", 20, "display.max_rows", 200):
        print(res[["variant", "state", "audit_model", "estimate_of", "n", "estimate", "low", "high", "p"]].round(4))
    print(json.dumps({k: out[k] for k in ("jaad_validation", "time", "checks", "shares")}, indent=1, default=float))


if __name__ == "__main__":
    main()
