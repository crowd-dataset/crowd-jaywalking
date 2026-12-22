"""Robustness of the u-s relation to one shared definition of a crossing facility in u and in s.

u (stage 2) counts a crossing as at a facility when a marked crosswalk or any traffic light, vehicle signals
included, is within about 20 m (own or seen for another crossing within 10 s); a footbridge or underpass is not a
facility, so a person crossing at grade under one is unmarked. s (the audit) counts a window as having a facility
when it codes a marked, signalised, raised or grade-separated crossing or a refuge; a traffic signal in view without
a pedestrian crossing is "none" (scene.traffic_signal_visible true, crossing_facility none). Variants, each with both
audit models:

  baseline           as counted (reproduces the country and locality tables).
  both_include       footbridges and every traffic light count as a facility in both: s also counts windows with a
                     traffic signal in view; u also counts an unmarked crossing whose transition starts within a
                     window coded grade-separated, or within 30 s of one in the same segment.
  both_exclude       neither counts: u counts a marking only (crossings labelled at a marking on a traffic light
                     alone become unmarked); s counts marked, raised and refuge-marked crossings and signalised ones
                     with a zebra in view; grade-separated, refuge only and signalised without a zebra become none.
  both_exclude_drop  the same items are left out instead: crossings at a light alone dropped from u,
                     grade-separated and refuge-only windows dropped from s.
  both_exclude_items the two named items only: crossings at a light alone become unmarked in u, grade-separated
                     windows become none in s (signalised windows stay a facility: the audit codes a pedestrian
                     crossing there, while u cannot tell a pedestrian signal from a vehicle signal).
  exclude_u_only, exclude_s_only   (exploratory decomposition of both_exclude) the narrower definition in one of
                     the two shares only.

Also: the share of at-a-marking labels that rest on a traffic light alone (overall, per country: median and range),
and of those whose basis is not stated. Planned robustness analysis (internal review, facility definitions).
Association only.

    uv run --no-project -p 3.12 --with 'pandas>=3' --with statsmodels --with scipy \\
        python scripts/crowd/definition_alignment.py --release RELEASE --segment-fps SEGMENT_FPS \\
        --countries 'countries/A1_countries_{audit}.csv' --localities 'localities/J_localities_primary_{audit}.csv' \\
        --output-dir OUT
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from exposure_tables import (AUDITS, check_counts, controls_of, estimates, flat, load_crossings,  # noqa: E402
                             load_windows, tables)

NEAR_SECONDS = 30
MARKED = {"marked", "marked_with_refuge", "raised"}
SIGNAL = {"signalised", "signalised_with_refuge"}


def crossing_seconds(cross: pd.DataFrame, fps: pd.Series) -> pd.Series:
    """Second of the upload at which each crossing's transition starts."""
    start = cross.video_key.str.extract(r"_s(\d+)_e\d+$")[0].astype(float)
    return start + cross.transition_start_frame / cross.video_key.map(fps).fillna(30.0)


def near_grade(cross: pd.DataFrame, windows: pd.DataFrame, fps: pd.Series, near: float = NEAR_SECONDS) -> pd.Series:
    """1 for an unmarked crossing that starts within a grade-separated window or within `near` s of one."""
    t = crossing_seconds(cross, fps)
    g = windows[windows["crossing.crossing_facility"] == "grade_separated"]
    spans = {k: list(zip(d.start_second, d.start_second + d.seconds)) for k, d in g.groupby("video_key")}
    flag = [int(u == 1 and any(a - near <= s <= b + near for a, b in spans.get(k, [])))
            for k, s, u in zip(cross.video_key, t, cross.unmarked)]
    return pd.Series(flag, index=cross.index)


def light_shares(cross: pd.DataFrame) -> dict:
    at = cross[cross.unmarked == 0]
    per = at.groupby("country").basis.apply(lambda b: float((b == "light_only").mean()))
    return {"at_a_marking": len(at), "light_only": int((at.basis == "light_only").sum()),
            "light_only_share": float((at.basis == "light_only").mean()),
            "unstated": int((at.basis == "unstated").sum()),
            "light_only_share_by_country_median": float(per.median()),
            "light_only_share_by_country_min": float(per.min()), "min_country": per.idxmin(),
            "light_only_share_by_country_max": float(per.max()), "max_country": per.idxmax()}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--release", type=Path, required=True)
    p.add_argument("--segment-fps", type=Path, required=True)
    p.add_argument("--countries", required=True, help="country table per audit model, with {audit}")
    p.add_argument("--localities", required=True, help="locality table per audit model, with {audit}")
    p.add_argument("--output-dir", type=Path, required=True)
    args = p.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    fps = pd.read_csv(args.segment_fps).set_index("video_key").fps
    cross = load_crossings(args.release)
    rows, out = [], {"light_basis": light_shares(cross), "near_seconds": NEAR_SECONDS, "checks": {}, "counts": {}}
    for audit in AUDITS:
        win = load_windows(args.release, audit)
        fac, sig = win["crossing.crossing_facility"], win["scene.traffic_signal_visible"].astype(str) == "True"
        zebra = win["scene.zebra_crossing_visible"].astype(str) == "True"
        win["none_include"] = ((fac == "none") & ~sig).astype(int)
        win["none_exclude"] = (~(fac.isin(MARKED) | (fac.isin(SIGNAL) & zebra))).astype(int)
        win["keep_drop"] = (~fac.isin({"grade_separated", "refuge_only"})).astype(float)
        win["none_items"] = (fac.isin({"none", "grade_separated"})).astype(int)
        c = cross.copy()
        c["grade_near"] = near_grade(c, win, fps)
        c["unmarked_include"] = c.unmarked * (1 - c.grade_near)
        c["unmarked_exclude"] = ((c.unmarked == 1) | (c.basis == "light_only")).astype(int)
        c["keep_drop"] = (c.basis != "light_only").astype(float)
        ct = tables(c, win, ["country"])
        lt = tables(c, win, ["country", "locality"])
        out["checks"][audit] = {
            "countries_differing_from_country_table": check_counts(
                ct, pd.read_csv(args.countries.format(audit=audit)), ["country"],
                {"unmarked": "unmarked", "marked": "marked", "windows": "windows", "none": "none"}),
            "localities_differing_from_locality_table": check_counts(
                lt[lt.windows > 0], pd.read_csv(args.localities.format(audit=audit)).query("windows > 0"),
                ["country", "locality"], {"unmarked": "unmarked", "judged": "judged", "windows": "windows",
                                          "k": "k"})}
        out["counts"][audit] = {
            "windows": len(win), "none_baseline": int(win["none"].sum()), "none_include": int(win.none_include.sum()),
            "none_exclude": int(win.none_exclude.sum()), "none_items": int(win.none_items.sum()),
            "windows_dropped": int((win.keep_drop == 0).sum()),
            "unmarked_baseline": int(c.unmarked.sum()), "unmarked_include": int(c.unmarked_include.sum()),
            "unmarked_reclassified_near_grade": int(c.grade_near.sum()),
            "unmarked_exclude": int(c.unmarked_exclude.sum()), "crossings_dropped": int((c.keep_drop == 0).sum())}
        variants = {"baseline": {}, "both_include": {"cu": "unmarked_include", "wn": "none_include"},
                    "both_exclude": {"cu": "unmarked_exclude", "wn": "none_exclude"},
                    "both_exclude_drop": {"cw": "keep_drop", "ww": "keep_drop"},
                    "both_exclude_items": {"cu": "unmarked_exclude", "wn": "none_items"},
                    "exclude_u_only": {"cu": "unmarked_exclude"}, "exclude_s_only": {"wn": "none_exclude"}}
        for name, kw in variants.items():
            rows += flat(name, audit, estimates(c, win, controls_of(args.countries.format(audit=audit)), **kw))
    res = pd.DataFrame(rows)
    base = res[res.variant == "baseline"].set_index(["audit_model", "estimate_of"]).estimate
    res["baseline_estimate"] = [base[(a, e)] for a, e in zip(res.audit_model, res.estimate_of)]
    res.to_csv(args.output_dir / "definition_alignment.csv", index=False)
    out["estimates"] = res.to_dict(orient="records")
    (args.output_dir / "definition_alignment.json").write_text(json.dumps(out, indent=1, default=float))
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(res[["variant", "audit_model", "estimate_of", "n", "estimate", "low", "high", "p"]].round(4))
    print(json.dumps({k: out[k] for k in ("light_basis", "checks", "counts")}, indent=1, default=float))


if __name__ == "__main__":
    main()
