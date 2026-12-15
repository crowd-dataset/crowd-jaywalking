"""Exploratory checks beside the re-timing result (not planned tests; from tables that exist, nothing is re-run).

  (i)   the rejected share of the counted candidates in the unaffected counted segments (|lead| < 3 frames or no
        lead, in the segment table of box_lead_v2.py) of the same videos (restored ids) as the corrected segments,
        pooled and for Myanmar and Pakistan, beside the rejected share of the corrected candidates after re-timing;
        also over all videos with a segment of |lead| >= 3
  (ii)  whether a corrected candidate that was rejected stays rejected depending on its segment's measured overlap at
        the corrected pairing (median_N of the alignment table) or on the size of the offset (the measured |best_shift|
        in seconds; the rule's lead is empty for the 8 segments of the irregular route):
        logistic regression on the candidates that were rejected before, standard errors clustered by video
  (iii) the controls' drift: the label changes of the controls (unchanged pairing, judged again), their direction,
        and the net change of the controls' rejected share, as the size of what the rerun alone does

Intervals: Wilson for shares, video-cluster bootstrap (2,000 draws, seed 0) for pooled shares and differences,
Clopper-Pearson and a two-sided exact sign test for the direction of the controls' changes.

    uv run --no-project -p 3.12 --with 'pandas>=3' --with statsmodels --with scipy \\
        python scripts/crowd/retime_exploratory.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
ROOT = HERE.parents[1]
R21 = ROOT / "work" / "retiming"

from retime_estimates import LABEL, wilson  # noqa: E402

SEED, DRAWS = 0, 2000


def boot_share(df: pd.DataFrame, num: str, den: str, rng) -> list:
    g = df.groupby("video")[[num, den]].sum()
    idx = rng.integers(0, len(g), size=(DRAWS, len(g)))
    n, d = g[num].to_numpy()[idx].sum(1), g[den].to_numpy()[idx].sum(1)
    return [round(float(x), 4) for x in np.percentile(n / d, [2.5, 97.5])]


def share(df, num, den, rng) -> dict:
    k, n = int(df[num].sum()), int(df[den].sum())
    return {"segments": len(df), "videos": int(df.video.nunique()), "candidates": n, "rejected": k,
            "share": round(k / n, 4) if n else None, "wilson95": wilson(k, n),
            "video_bootstrap95": boot_share(df, num, den, rng) if n else None}


def main() -> None:
    from scipy import stats
    import statsmodels.api as sm
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--estimates", type=Path, default=R21 / "estimates")
    p.add_argument("--align", type=Path, default=R21 / "align_full/align_segments.csv")
    p.add_argument("--segments", type=Path, default=ROOT / "work/box_lead_v2/all_segments.csv")
    args = p.parse_args()
    rng = np.random.default_rng(SEED)
    out = {"label": "exploratory, not planned", "seed": SEED, "draws": DRAWS}

    cand = pd.read_csv(args.estimates / "candidates_new.csv")
    cand["old"], cand["new"] = cand.old_label.map(LABEL), cand.new_label.map(LABEL)
    cor = cand[cand.role == "scope"].copy()
    ctl = cand[cand.role == "control"].copy()

    # (i) the segment table of box_lead_v2.py: every segment with its restored video id and its lead
    table = pd.read_csv(args.segments)
    table = table[table.status == "counted"].rename(columns={"video_id": "video"})
    table["affected"] = table.lead_frames.abs() >= 3
    key_video = dict(zip(table.video_key, table.video))
    cor["video"] = cor.video_key.map(key_video)
    ctl["video"] = ctl.video_key.map(key_video)
    corrected_videos = set(cor.video)
    unaffected = table[~table.affected]
    same = unaffected[unaffected.video.isin(corrected_videos)]
    cor["is_rej_new"], cor["is_rej_old"], cor["one"] = (cor.new == "rejected").astype(int), \
        (cor.old == "rejected").astype(int), 1
    part_i = {"definition": "counted segments with |lead| < 3 frames or no lead (not in the earlier table) in the "
                            "videos (restored ids) of the corrected segments",
              "unaffected_segments_same_videos": share(same, "rejected", "detected", rng),
              "of_which_lead_known": share(same[same.lead_frames.notna()], "rejected", "detected", rng),
              "of_which_lead_not_known": share(same[same.lead_frames.isna()], "rejected", "detected", rng),
              "unaffected_segments_all_videos_with_lead_ge3": share(
                  unaffected[unaffected.video.isin(set(table[table.affected].video))], "rejected", "detected", rng),
              "corrected_after": share(cor, "is_rej_new", "one", rng),
              "corrected_before": share(cor, "is_rej_old", "one", rng),
              "all_counted_segments": share(table, "rejected", "detected", rng),
              "videos_with_corrected_segments": len(corrected_videos),
              "of_which_have_unaffected_segments": int(same.video.nunique())}
    for country in ("Myanmar", "Pakistan"):
        part_i[country] = {"unaffected_same_videos": share(same[same.country == country], "rejected", "detected",
                                                           rng),
                           "corrected_after": share(cor[cor.country == country], "is_rej_new", "one", rng),
                           "corrected_before": share(cor[cor.country == country], "is_rej_old", "one", rng)}
    out["i_rejected_share"] = part_i

    # (ii)
    align = pd.read_csv(args.align)
    # the measured offset: the rule's lead is empty on the irregular route
    align["lead_s"] = align.best_shift.abs() / align.r
    was = cor[cor.old == "rejected"].merge(align[["video_key", "median_N", "lead_s"]], on="video_key")
    was["stays"] = (was.new == "rejected").astype(int)
    X = pd.DataFrame({"median_N_per_0.1": was.median_N / 0.1, "log2_lead_s": np.log2(was.lead_s)})
    rows = []
    for cols in (["median_N_per_0.1"], ["log2_lead_s"], ["median_N_per_0.1", "log2_lead_s"]):
        fit = sm.GLM(was.stays, sm.add_constant(X[cols]), family=sm.families.Binomial()).fit(
            cov_type="cluster", cov_kwds={"groups": pd.factorize(was.video)[0]})
        ci = fit.conf_int()
        for c in cols:
            rows.append({"model": " + ".join(cols), "term": c, "odds_ratio": round(float(np.exp(fit.params[c])), 3),
                         "low": round(float(np.exp(ci.loc[c, 0])), 3), "high": round(float(np.exp(ci.loc[c, 1])), 3),
                         "p": float(f"{fit.pvalues[c]:.3g}"), "n": int(len(was)),
                         "videos": int(was.video.nunique()), "segments": int(was.video_key.nunique())})
    seg = was.groupby("video_key").agg(stays=("stays", "mean"), n=("stays", "size"), median_N=("median_N", "first"),
                                       lead_s=("lead_s", "first"))
    spearman = {c: dict(zip(("rho", "p"), [round(float(v), 4) for v in stats.spearmanr(seg.stays, seg[c])]))
                for c in ("median_N", "lead_s")}
    tert = []
    for c in ("median_N", "lead_s"):
        was["bin"] = pd.qcut(was[c], 3, duplicates="drop")
        for b, g in was.groupby("bin", observed=True):
            tert.append({"by": c, "bin": str(b), "n": len(g), "stays": int(g.stays.sum()),
                         "share": round(g.stays.mean(), 4), "wilson95": wilson(int(g.stays.sum()), len(g))})
    out["ii_stays_rejected"] = {"candidates_rejected_before": int(len(was)), "stayed": int(was.stays.sum()),
                                "share": round(was.stays.mean(), 4),
                                "wilson95": wilson(int(was.stays.sum()), len(was)),
                                "logistic_cluster_by_video": rows, "segment_level_spearman": spearman,
                                "segments": int(len(seg)), "tertiles": tert,
                                "median_N_range": [round(float(was.median_N.min()), 3),
                                                   round(float(was.median_N.max()), 3)],
                                "lead_s_range": [round(float(was.lead_s.min()), 3), round(float(was.lead_s.max()), 3)]}

    # (iii)
    changed = ctl[ctl.old != ctl.new]
    to_rej = int((changed.new == "rejected").sum())
    from_rej = int((changed.old == "rejected").sum())
    ci = stats.binomtest(to_rej, len(changed)).proportion_ci(method="exact") if len(changed) else None
    ctl["d"] = (ctl.new == "rejected").astype(int) - (ctl.old == "rejected").astype(int)
    g = ctl.groupby("video").d.agg(["sum", "size"])
    idx = rng.integers(0, len(g), size=(DRAWS, len(g)))
    diffs = g["sum"].to_numpy()[idx].sum(1) / g["size"].to_numpy()[idx].sum(1)
    cor_d = (cor.is_rej_new - cor.is_rej_old)
    gc = cor.assign(d=cor_d).groupby("video").d.agg(["sum", "size"])
    idc = rng.integers(0, len(gc), size=(DRAWS, len(gc)))
    cdiffs = gc["sum"].to_numpy()[idc].sum(1) / gc["size"].to_numpy()[idc].sum(1)
    out["iii_controls_drift"] = {
        "controls": int(len(ctl)), "label_changes": int(len(changed)), "towards_rejected": to_rej,
        "away_from_rejected": from_rej,
        "towards_share": round(to_rej / len(changed), 4) if len(changed) else None,
        "towards_clopper_pearson95": [round(ci.low, 4), round(ci.high, 4)] if ci else None,
        "sign_test_p": round(float(stats.binomtest(to_rej, len(changed)).pvalue), 4) if len(changed) else None,
        "net_change_rejected": int(ctl.d.sum()), "net_change_rejected_share": round(float(ctl.d.mean()), 4),
        "net_change_video_bootstrap95": [round(float(x), 4) for x in np.percentile(diffs, [2.5, 97.5])],
        "corrected_net_change_share": round(float(cor_d.mean()), 4),
        "corrected_net_change_video_bootstrap95": [round(float(x), 4) for x in np.percentile(cdiffs, [2.5, 97.5])]}
    (args.estimates / "exploratory.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
