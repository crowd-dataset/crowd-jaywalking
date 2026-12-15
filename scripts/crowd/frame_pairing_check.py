"""Does the pairing of CROWD box frames with decoded video frames fail at non-standard frame rates?

Stage 1 pairs box frame-count k with the k-th frame it decodes from the segment. The box files were made on frames
taken every 1/r of the stream's nominal rate r; the details store OpenCV's rate (`fps`). Where the two differ, the
pairing may drift with k. This script reads only the stage 1 and 2 details of the counted runs on the laptop and
classes each segment by its stored fps:

    a  a standard rate (24000/1001, 24, 25, 30000/1001, 30, 50, 60000/1001, 60, ... to 1e-6)
    b  within 0.01 of a standard rate (but not a)
    c  any other rate

Parts (outputs in --output-dir):
    dose      stage 2 rejection of stage 1 proposals by frame index (log bins) per class, and by the drift proxy
              k x |fps / nearest standard rate - 1|; logistic model with errors clustered by video
    extent    class c: videos, segments, hours, proposals, judged crossings, in total, by country and by start
    sheet     one contact sheet of kept evidence pictures (12 of class c with the largest drift proxy, 4 of class a)
    list      class_c_segments.csv (video_key), the drop list for box_file_whatif.py

    uv run --no-project -p 3.12 --with 'pandas>=3' --with statsmodels --with pillow \\
        python scripts/crowd/frame_pairing_check.py --output-dir work/frame_timing
"""

import argparse
import json
import math
import sys
import time
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from box_file_changes import HOME, STANDARD, nominal, review_items, summaries  # noqa: E402

BINS = [0, 300, 1000, 3000, 10000, 30000, 1e9]
DRIFT_BINS = [-1, 0.5, 2, 5, 15, 50, 1e9]


def rate_class(fps: float) -> tuple[str, Fraction]:
    near = min(STANDARD, key=lambda q: abs(float(q) - fps))
    if nominal(fps) is not None:
        return "a", near
    return ("b" if abs(float(near) - fps) < 0.01 else "c"), near


def load(stats: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One row per counted segment and one per stage 1 proposal (from the counted run's details)."""
    segs, props = [], []
    for key, s in summaries(stats).items():
        machine = s["summary"].split("_")[0]
        path = next(p for p in (HOME / machine / run / "details" / f"{key}.json" for run in s["runs"]) if p.is_file())
        d = json.loads(path.read_text(encoding="utf-8"))
        fps, start = float(d["fps"]), int(d["segment"]["start_second"])
        cls, near = rate_class(fps)
        r = d.get("result") or {}
        labels = {p["person_id"]: p["label"] for p in r.get("person_decisions", [])}
        events = {c["person_id"]: c.get("event") or {} for c in r.get("crossing_classifications", [])}
        for p in r.get("person_decisions", []):
            events.setdefault(p["person_id"], p.get("event") or {})
        video = d["segment"]["video_id"]
        segs.append({"video_key": key, "video_id": video, "country": s["country"], "locality": s["locality"],
                     "hours": s["hours"], "start": start, "fps": fps, "cls": cls, "near": float(near),
                     "detected": s["detected"], "rejected": s["rejected"], "compliant": s["compliant"],
                     "jaywalking": s["jaywalking"], "uncertain": s["uncertain"], "run": f"{machine}/{path.parts[-3]}"})
        for c in r.get("crossing_checks", []):
            e = events.get(c["person_id"], {})
            k = e.get("transition_start_frame", e.get("start_frame"))
            outcome = "rejected" if c.get("answer") == "NO" else labels.get(c["person_id"], "other")
            props.append({"video_key": key, "video_id": video, "cls": cls, "fps": fps, "near": float(near),
                          "start": start, "person_id": c["person_id"], "frame": k, "answer": c.get("answer"),
                          "outcome": outcome, "run": f"{machine}/{path.parts[-3]}"})
    return pd.DataFrame(segs), pd.DataFrame(props)


def wilson(k: int, n: int) -> tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    z, p = 1.959964, k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def rate_table(props: pd.DataFrame, column: str, bins: list, labels: list) -> pd.DataFrame:
    p = props.assign(bin=pd.cut(props[column], bins, labels=labels, right=False))
    rows = []
    for (cls, b), g in p.groupby(["cls", "bin"], observed=True):
        k, n = int((g.outcome == "rejected").sum()), len(g)
        lo, hi = wilson(k, n)
        rows.append({"class": cls, column: b, "proposals": n, "rejected": k, "rate": k / n, "low": lo, "high": hi,
                     "videos": g.video_id.nunique()})
    return pd.DataFrame(rows)


def dose(props: pd.DataFrame, out: Path) -> dict:
    import statsmodels.formula.api as smf
    p = props[props.frame.notna()].copy()
    p["frame"] = p.frame.astype(float)
    p["drift"] = p.frame * (p.fps / p.near - 1).abs()
    p["y"] = (p.outcome == "rejected").astype(int)
    p["log_frame"] = np.log10(p.frame + 1)
    t1 = rate_table(p, "frame", BINS, ["<300", "300-1k", "1k-3k", "3k-10k", "10k-30k", ">=30k"])
    t2 = rate_table(p, "drift", DRIFT_BINS, ["<0.5", "0.5-2", "2-5", "5-15", "15-50", ">=50"])
    t1.to_csv(out / "rejection_by_frame.csv", index=False)
    judged = p[p.outcome.isin(["JAYWALKING", "COMPLIANT"])].assign(outcome=lambda d: np.where(
        d.outcome == "JAYWALKING", "rejected", "kept"))  # reuse rate_table: "rate" = unmarked share of judged
    share = rate_table(judged, "frame", BINS, ["<300", "300-1k", "1k-3k", "3k-10k", "10k-30k", ">=30k"])
    share.rename(columns={"rejected": "unmarked", "proposals": "judged"}).to_csv(
        out / "unmarked_share_by_frame.csv", index=False)
    t2.to_csv(out / "rejection_by_drift.csv", index=False)
    fits = {}
    for name, formula, data in (
            ("frame x class", "y ~ log_frame * C(cls, Treatment('a'))", p),
            ("drift proxy, class c only", "y ~ np.log10(drift + 1)", p[p.cls == "c"]),
            ("frame, class c only", "y ~ log_frame", p[p.cls == "c"]),
            ("frame, class a only", "y ~ log_frame", p[p.cls == "a"])):
        g = data.video_id.astype("category").cat.codes
        f = smf.logit(formula, data).fit(disp=0, cov_type="cluster", cov_kwds={"groups": g})
        ci = f.conf_int()
        fits[name] = {"n": int(f.nobs), "videos": int(data.video_id.nunique()),
                      "terms": {t: {"or": float(np.exp(f.params[t])), "low": float(np.exp(ci.loc[t, 0])),
                                    "high": float(np.exp(ci.loc[t, 1])), "p": float(f.pvalues[t])}
                                for t in f.params.index if t != "Intercept"}}
    return {"proposals_with_frame": len(p), "missing_frame": int(props.frame.isna().sum()), "models": fits}


def extent(segs: pd.DataFrame, props: pd.DataFrame, out: Path) -> dict:
    s = segs.assign(judged=segs.compliant + segs.jaywalking)
    by = s.groupby("country").agg(hours=("hours", "sum"), judged=("judged", "sum"))
    c = s[s.cls == "c"]
    cc = c.groupby("country").agg(videos=("video_id", "nunique"), segments=("video_key", "size"),
                                  hours=("hours", "sum"), proposals=("detected", "sum"),
                                  compliant=("compliant", "sum"), jaywalking=("jaywalking", "sum"),
                                  uncertain=("uncertain", "sum"), judged=("judged", "sum"))
    cc["share_of_hours"] = cc.hours / by.hours.reindex(cc.index)
    cc["share_of_judged"] = cc.judged / by.judged.reindex(cc.index)
    cc.sort_values("share_of_judged", ascending=False).round(4).to_csv(out / "class_c_by_country.csv")
    c[["video_key"]].to_csv(out / "class_c_segments.csv", index=False)

    def tot(g):
        return {"videos": int(g.video_id.nunique()), "segments": len(g), "hours": round(float(g.hours.sum()), 2),
                "proposals": int(g.detected.sum()), "rejected": int(g.rejected.sum()),
                "compliant": int(g.compliant.sum()), "jaywalking": int(g.jaywalking.sum()),
                "uncertain": int(g.uncertain.sum())}
    res = {cls: tot(g) for cls, g in s.groupby("cls")}
    res["c_start_0"] = tot(c[c.start == 0])
    res["c_start_gt_0"] = tot(c[c.start > 0])
    res["c_fps_values"] = {f"{v:.3f}": int(n) for v, n in c.fps.round(3).value_counts().head(30).items()}
    keys = set(c.video_key)
    items = review_items()
    res["review_items_in_c"] = {t: sorted(i["item"] for i in items if i["task"] == t and i["video_key"] in keys)
                                for t in ("A", "B", "D")}
    res["review_items_in_c"]["C"] = sorted(i["item"] for i in items
                                           if i["task"] == "A" and i.get("in_task_C") and i["video_key"] in keys)
    return res


def sheet(segs: pd.DataFrame, out: Path) -> list:
    from PIL import Image, ImageDraw
    info = segs.set_index("video_key")
    cands = []
    for key, row in info.iterrows():
        folder = HOME / row.run / "evidence" / key
        if not folder.is_dir():
            continue
        for person in sorted(folder.iterdir()):
            pics = sorted(person.glob("*_context.jpg")) or sorted(person.glob("*.jpg"))
            if not pics:
                continue
            k = int(person.name.split("_transition_")[1].split("_")[0])
            cands.append({"video_key": key, "cls": row.cls, "fps": row.fps, "start": int(row.start), "frame": k,
                          "drift": k * abs(row.fps / row.near - 1), "pic": pics[len(pics) // 2],
                          "person": person.name})
    c = pd.DataFrame(cands)
    top = c[c.cls == "c"].sort_values("drift", ascending=False).drop_duplicates("video_key").head(12)
    a = c[c.cls == "a"]
    picks = []
    for k in np.quantile(top.frame, [0.1, 0.4, 0.6, 0.9]):
        j = (a.frame - k).abs().idxmin()
        picks.append(a.loc[j])
        a = a.drop(index=j)
    chosen = pd.concat([top, pd.DataFrame(picks)])
    w, h = 480, 300
    canvas = Image.new("RGB", (4 * w, 4 * (h + 36)), "white")
    for i, r in enumerate(chosen.itertuples()):
        im = Image.open(r.pic).convert("RGB")
        im.thumbnail((w, h))
        x, y = (i % 4) * w, (i // 4) * (h + 36)
        canvas.paste(im, (x, y + 36))
        ImageDraw.Draw(canvas).text(
            (x + 4, y + 2), f"[{r.cls}] {r.video_key[6:]}\nfps {r.fps:.4f}  S {r.start}  frame {r.frame}  "
            f"drift proxy {r.drift:.1f}", fill="black")
    canvas.save(out / "evidence_sheet.jpg", quality=88)
    listing = chosen.drop(columns=["pic"]).assign(picture=[str(p) for p in chosen.pic])
    listing.to_csv(out / "evidence_sheet.csv", index=False)
    return chosen.video_key.tolist()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--stats", type=Path, default=Path("paper_data/stats"))
    args = parser.parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    segs, props = load(args.stats)
    check = {"segments": len(segs), "proposals": len(props), "summary_detected": int(segs.detected.sum()),
             "summary_rejected": int(segs.rejected.sum()),
             "proposals_rejected": int((props.outcome == "rejected").sum()),
             "outcomes": props.outcome.value_counts().to_dict()}
    print(json.dumps(check))
    report = {"check": check, "dose": dose(props, out), "extent": extent(segs, props, out)}
    report["sheet"] = sheet(segs, out)
    report["written"] = time.strftime("%Y-%m-%d %H:%M:%S %Z")
    (out / "frame_pairing.json").write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("dose", "extent")}, indent=1, default=str)[:6000])


if __name__ == "__main__":
    main()
