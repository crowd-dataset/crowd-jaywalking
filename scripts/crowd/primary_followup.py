"""Follow-up analyses to scripts/crowd/primary_analysis.py: four forms of label error, a calibrated within-country
slope, what the norm measures can exclude, and u and s from disjoint halves of the footage.

  label_forms   wrong "at a marking" labels in four forms, for unit i with T = U + M and a = 1 - s:
                A constant sensitivity Se and specificity Sp of the unmarked label:
                  U' = T (u - (1 - Sp)) / (Se + Sp - 1);
                B mechanism: an unmarked crossing is labelled "at a marking" with probability e1 where a marking is
                  in view and e0 where none is: Se_i = 1 - e1 a_i - e0 (1 - a_i), Sp = 1, U' = U / Se_i;
                C constant predictive value: U' = U + f M;
                D adverse: U' = U + f_i M with f_i = f0 a_i / mean(a).
                U' clipped to [0, T], M' = T - U', logit s unchanged. Per grid point: beta (logit u on logit s) and
                the slope in percentage points for countries (plain, with controls), localities within country, the
                pooled psi; tipping points on a fine grid; for C and D the sensitivity each implies (U / U').
                Probabilistic analysis with Se ~ U(0.5, 1) (form A) and e1 ~ U(0, 0.8) (form B), with m and r.
  within_rc     within-country slope with regression calibration: the Haldane logit of s shrunk towards its
                country mean by tau2 / (tau2 + v_i) (v_i its binomial sampling variance, tau2 the within-country
                variance of true logit s by moments), the whole procedure inside a bootstrap over countries.
  norms_bounds  per measure of the norms model: the largest factor per SD the 90% interval allows and the deviance
                the measure adds over logit s and controls.
  split_videos  u and s from disjoint random halves of each country's videos (200 splits).

    uv run --no-project -p 3.12 --with 'pandas>=3' --with statsmodels --with scipy \
        python scripts/crowd/primary_followup.py --output-dir OUT
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))

from channelling import load_segments, load_windows, segment_arrays  # noqa: E402
from country_effects import fe_sample, left_out_text  # noqa: E402
from primary_analysis import (AUDITS, CONTROLS, MEASURES, SEED, Z90, Z95, boot_summary,  # noqa: E402
                              cluster_resample, locality_sample, logit_h, qb_fit, reml, row, wls_fit)

GRIDS = {"A": np.round(np.arange(1.0, 0.295, -0.01), 2), "B": np.round(np.arange(0.0, 0.951, 0.01), 2),
         "C": np.round(np.arange(0.0, 0.501, 0.005), 3), "D": np.round(np.arange(0.0, 0.501, 0.005), 3)}
REPORTED = {"A": [1.0, 0.9, 0.8, 0.7, 0.6, 0.5], "B": [0.0, 0.2, 0.4, 0.6, 0.8],
            "C": [0.0, 0.02, 0.05, 0.1, 0.15, 0.2], "D": [0.0, 0.02, 0.05, 0.1, 0.15, 0.2]}


# ---------------------------------------------------------------- label forms

def apply_form(d: pd.DataFrame, form: str, p: float, second: float) -> tuple[pd.DataFrame, int, np.ndarray]:
    """second = Sp for form A, e0 for form B. Returns the corrected table, units clipped, implied sensitivity."""
    T, U, M = d.judged.to_numpy(float), d.unmarked.to_numpy(float), d.marked.to_numpy(float)
    a = 1 - d.s.to_numpy(float)
    if form == "A":
        new = T * (U / T - (1 - second)) / (p + second - 1)
    elif form == "B":
        new = U / (1 - p * a - second * (1 - a))
    elif form == "C":
        new = U + p * M
    else:
        new = U + np.clip(p * a / a.mean(), 0, 1) * M
    clipped = int(((new < 0) | (new > T)).sum())
    new = np.clip(new, 0, T)
    with np.errstate(divide="ignore", invalid="ignore"):
        se = np.where(new > 0, U / new, np.nan)
    return d.assign(unmarked=new, marked=T - new, u=new / T), clipped, se


def estimates(d: pd.DataFrame, kind: str) -> dict:
    """beta and points with intervals; kind country_plain, country_controls, within."""
    extra = {}
    if kind == "within":  # the logit leaves out countries without information (scripts/crowd/country_effects.py)
        dl, left = fe_sample(d)
        f, g = qb_fit(dl, "u ~ x + C(country)", "country"), wls_fit(d, "u ~ s + C(country)", "country")
        extra = {"n_beta": len(dl), "countries_beta": int(dl.country.nunique()), "left_out_beta": left_out_text(left)}
    elif kind == "country_controls":
        f, g = qb_fit(d, f"u ~ x + {CONTROLS}"), wls_fit(d, f"u ~ s + {CONTROLS}")
    else:
        f, g = qb_fit(d, "u ~ x"), wls_fit(d, "u ~ s")
    b, se = float(f.params.x), float(f.bse.x)
    q, qs = 10 * float(g.params.s), 10 * float(g.bse.s)
    return {"beta": b, "beta_low": b - Z95 * se, "beta_high": b + Z95 * se, "beta_p": float(f.pvalues.x),
            "beta_p_vs_1": float(2 * stats.norm.sf(abs(b - 1) / se)),
            "pp": q, "pp_low": q - Z95 * qs, "pp_high": q + Z95 * qs, "pp_p": float(g.pvalues.s), **extra}


def pooled_psi(d: pd.DataFrame) -> dict:
    lp = np.log(((d.marked + 0.5) / (d.unmarked + 0.5)) / ((d.windows - d.none + 0.5) / (d.none + 0.5)))
    m = reml(lp.to_numpy(), d.log_psi_var.to_numpy())
    return {"psi": math.exp(m["mu"]), "psi_low": math.exp(m["low"]), "psi_high": math.exp(m["high"]),
            "psi_p": m["p"]}


def label_forms(tables: dict, locs: dict) -> tuple[pd.DataFrame, dict]:
    out = []
    for audit, t in tables.items():
        targets = {"country_plain": t, "country_controls": t.dropna(subset=["log_gdp", "urban_pct",
                                                                            "traffic_mortality"]),
                   "within": locality_sample(locs[audit], 1)}
        for form, grid in GRIDS.items():
            seconds = {"A": [1.0, 0.995, 0.99], "B": [0.0, 0.05]}.get(form, [np.nan])
            for second in seconds:
                for p in grid:
                    for kind, d in targets.items():
                        dd, clipped, se = apply_form(d, form, float(p), second)
                        r = {"audit_model": audit, "form": form, "parameter": float(p), "second": second,
                             "target": kind, "n": len(dd), "clipped": clipped}
                        try:
                            r.update(estimates(dd, kind))
                        except Exception as error:  # noqa: BLE001
                            r["error"] = str(error)
                        if kind == "country_plain":
                            r.update(pooled_psi(dd))
                        if form in ("C", "D"):
                            r.update(se_min=float(np.nanmin(se)), se_median=float(np.nanmedian(se)),
                                     se_max=float(np.nanmax(se)))
                        out.append(r)
    res = pd.DataFrame(out)
    tips = {}
    for (audit, form, second, kind), g in res.groupby(["audit_model", "form", "second", "target"], dropna=False):
        g = g.sort_values("parameter", ascending=(form != "A"))

        def first(mask):
            hit = g[mask]
            return float(hit.parameter.iloc[0]) if len(hit) else "not reached"

        tips[f"{audit}|{form}|{second}|{kind}"] = {
            "beta_ci_includes_1": first((g.beta_low <= 1) & (g.beta_high >= 1)),
            "beta_ci_includes_0": first(g.beta_low <= 0),
            "pp_ci_includes_0": first(g.pp_low <= 0),
            "psi_ci_includes_1": first(g.psi_low <= 1) if kind == "country_plain" else None,
            "grid": [float(g.parameter.min()), float(g.parameter.max())]}
    return res, tips


def probabilistic_forms(tables: dict, segments, windows_by_audit: dict, draws: int) -> pd.DataFrame:
    rows = []
    for audit, t in tables.items():
        arrays = segment_arrays(segments, windows_by_audit[audit], ["country"])
        names = sorted(arrays)
        info = t.set_index("country").loc[names, ["log_gdp", "urban_pct", "traffic_mortality", "log_psi_var"]]
        rng = np.random.default_rng(SEED)
        res = []
        for scen in ("form_A_Se_U(0.5,1)", "form_B_e1_U(0,0.8)"):
            for _ in range(draws):
                tot = np.array([rng.multinomial(len(arrays[c]), np.full(len(arrays[c]), 1 / len(arrays[c])))
                                @ arrays[c] for c in names])
                c, j, n, none = tot[:, 0], tot[:, 1], tot[:, 2], tot[:, 3]
                m, r = rng.uniform(0, 0.2), rng.uniform(1, 1.5)
                T = c + j
                a = 1 - none / n
                if scen.startswith("form_A"):
                    se = rng.uniform(0.5, 1.0)
                    new = np.clip(j / se, 0, T)
                else:
                    e1 = rng.uniform(0, 0.8)
                    new = np.clip(j / (1 - e1 * a), 0, T)
                d = pd.DataFrame({"country": names, "marked": T - new, "unmarked": new * r, "windows": n,
                                  "none": (1 - m) * none}, index=names).join(info)
                d["judged"] = d.marked + d.unmarked
                d["u"] = d.unmarked / d.judged
                d["s"] = d.none / d.windows
                d["x"] = logit_h(d.none, d.windows)
                full = d.dropna(subset=["log_gdp", "urban_pct", "traffic_mortality"])
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        e = {"beta_plain": float(qb_fit(d, "u ~ x").params.x),
                             "beta_controls": float(qb_fit(full, f"u ~ x + {CONTROLS}").params.x),
                             "pp_plain": 10 * float(wls_fit(d, "u ~ s").params.s),
                             "pp_controls": 10 * float(wls_fit(full, f"u ~ s + {CONTROLS}").params.s),
                             "pooled_psi": pooled_psi(d)["psi"]}
                except Exception:  # noqa: BLE001
                    continue
                res.append({"scenario": scen, **e})
        dr = pd.DataFrame(res)
        for scen, g in dr.groupby("scenario", sort=False):
            for col in ("beta_plain", "beta_controls", "pp_plain", "pp_controls", "pooled_psi"):
                v = g[col].to_numpy()
                lo, mid, hi = np.percentile(v, [2.5, 50, 97.5])
                ref = 1.0 if col == "pooled_psi" else 0.0
                extra = {"p_vs_1": float(2 * min((v <= 1).mean(), (v >= 1).mean()))} if col.startswith("beta") \
                    else {}
                rows.append(row("country", audit, "label_error_probabilistic", f"{scen}: {col}", len(names),
                                float(mid), float(lo), float(hi), float(2 * min((v <= ref).mean(), (v >= ref).mean())),
                                col, replicates=len(g), **extra))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- within-country calibration

def calibrate_within(d: pd.DataFrame, scale: str = "logit") -> pd.DataFrame:
    """scale logit: shrink the Haldane logit (v_i = 1/(k+0.5) + 1/(w-k+0.5)); scale share: shrink the Haldane
    share (k+0.5)/(w+1) with v_i = p(1-p)/w, then take its logit."""
    if scale == "logit":
        y = d.x
        v = 1 / (d.k + 0.5) + 1 / (d.windows - d.k + 0.5)
    else:
        y = (d.k + 0.5) / (d.windows + 1)
        v = y * (1 - y) / d.windows
    mean = y.groupby(d.country).transform("mean")
    dev = y - mean
    df = len(d) - d.country.nunique()
    raw = float((dev ** 2).sum() / df - v.mean())
    tau2 = max(raw, 1e-6)
    yc = mean + tau2 / (tau2 + v) * dev
    if scale == "logit":
        return d.assign(x=yc, s=1 / (1 + np.exp(-yc)), tau2=tau2, tau2_raw=raw)
    yc = yc.clip(1e-4, 1 - 1e-4)
    return d.assign(x=np.log(yc / (1 - yc)), s=yc, tau2=tau2, tau2_raw=raw)


def within_rc(locs: dict, boot: int) -> pd.DataFrame:
    rows = []
    for audit in AUDITS:
        for (spec0, mw), scale in itertools.product((("audited localities with a judged crossing", 1),
                                                     ("localities with >= 9 windows", 9)), ("logit", "share")):
            spec = f"{spec0}; calibrated on the {scale} scale"
            d = locality_sample(locs[audit], mw)
            dc = calibrate_within(d, scale)
            point = estimates(dc, "within")
            rng = np.random.default_rng(SEED)
            bs, ps = [], []
            for _ in range(boot):
                db = cluster_resample(d, rng)
                try:
                    e = estimates(calibrate_within(db, scale), "within")
                except Exception:  # noqa: BLE001
                    continue
                bs.append(e["beta"])
                ps.append(e["pp"])
            bs, ps = np.array(bs), np.array(ps)
            b = boot_summary(point["beta"], bs)
            rows.append(row("locality", audit, "within_country_slope_calibrated", spec, point["n_beta"], *b,
                            "beta_logit_u_on_logit_s", p_vs_1=float(2 * min((bs <= 1).mean(), (bs >= 1).mean())),
                            countries=point["countries_beta"], tau2_within=float(dc.tau2.iloc[0]),
                            tau2_moment_raw=float(dc.tau2_raw.iloc[0]),
                            spread_ratio=float(((dc.x - dc.groupby("country").x.transform("mean")).abs().sum()
                                                / (d.x - d.groupby("country").x.transform("mean")).abs().sum())),
                            bootstrap_replicates=len(bs), left_out=point["left_out_beta"], n_analysed=len(d)))
            rows.append(row("locality", audit, "within_country_pp_calibrated", spec, len(d),
                            *boot_summary(point["pp"], ps), "pp_of_u_per_10_points_of_s",
                            countries=int(d.country.nunique()), bootstrap_replicates=len(ps),
                            note="linear model of u on the calibrated share inv_logit(x)"))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- norms

def norms_bounds(tables: dict, measures: pd.DataFrame) -> pd.DataFrame:
    rows = []
    extra = [m for m in MEASURES if m not in ("trust_pct", "illegal", "enforced")]
    for audit, t in tables.items():
        data = t.merge(measures[["country"] + extra], on="country", how="left")
        for measure, label in MEASURES.items():
            d = data.dropna(subset=[measure, "log_gdp", "urban_pct", "traffic_mortality"]).copy()
            d["z"] = (d[measure] - d[measure].mean()) / d[measure].std()
            f = qb_fit(d, f"u ~ x + {CONTROLS} + z")
            f0 = qb_fit(d, f"u ~ x + {CONTROLS}")
            null = qb_fit(d, "u ~ 1")
            b, se = float(f.params.z), float(f.bse.z)
            lo, hi = math.exp(b - Z90 * se), math.exp(b + Z90 * se)
            rows.append({"audit_model": audit, "measure": measure, "label": label, "n": len(d),
                         "ratio_per_sd": math.exp(b), "ci90_low": lo, "ci90_high": hi,
                         "ci95_low": math.exp(b - Z95 * se), "ci95_high": math.exp(b + Z95 * se),
                         "p": float(f.pvalues.z), "largest_factor_allowed": max(hi, 1 / lo),
                         "inside_0.8_1.25": bool(lo > 0.8 and hi < 1.25),
                         "inside_0.67_1.5": bool(lo > 1 / 1.5 and hi < 1.5),
                         "deviance_added": float(f0.deviance - f.deviance),
                         "deviance_added_share_of_null": float((f0.deviance - f.deviance) / null.deviance),
                         "deviance_added_share_of_residual": float((f0.deviance - f.deviance) / f0.deviance),
                         "pearson_scale": float(f.scale)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- split videos

def video_of(key: str) -> str:
    m = re.match(r"^(.*)_s\d+_e\d+$", key)
    return m.group(1) if m else key


def split_videos(tables: dict, segments, windows_by_audit: dict, splits: int) -> pd.DataFrame:
    seg = segments.assign(video=segments.video_key.map(video_of))
    rows = []
    for audit, t in tables.items():
        w = windows_by_audit[audit].assign(video=lambda x: x.video_key.map(video_of))
        info = t[["country", "log_gdp", "urban_pct", "traffic_mortality"]]
        vids = seg.groupby("country").video.unique()
        eligible = [c for c in vids.index if len(vids[c]) >= 2]
        rng = np.random.default_rng(SEED)
        res = []
        for _ in range(splits):
            half = {}
            for c in eligible:
                v = rng.permutation(vids[c])
                half.update({x: i < len(v) // 2 for i, x in enumerate(v)})
            sw = w[w.video.map(half).fillna(False).astype(bool)]
            ss = seg[~seg.video.map(half).fillna(True).astype(bool)]
            a = sw.groupby("country").agg(windows=("clip_id", "size"), none=("no_facility", "sum"))
            b = ss.groupby("country").agg(unmarked=("jaywalking", "sum"), marked=("compliant", "sum"))
            d = a.join(b, how="inner").reset_index().merge(info, on="country")
            d["judged"] = d.unmarked + d.marked
            d = d[(d.judged > 0) & (d.windows > 0)]
            d["u"] = d.unmarked / d.judged
            d["s"] = d.none / d.windows
            d["x"] = logit_h(d.none, d.windows)
            full = d.dropna(subset=["log_gdp", "urban_pct", "traffic_mortality"])
            try:
                e1, e2 = estimates(d, "country_plain"), estimates(full, "country_controls")
            except Exception:  # noqa: BLE001
                continue
            res.append({"n_plain": len(d), "n_controls": len(full), "beta_plain": e1["beta"],
                        "beta_plain_low": e1["beta_low"], "pp_plain": e1["pp"], "beta_controls": e2["beta"],
                        "beta_controls_low": e2["beta_low"], "beta_controls_high": e2["beta_high"],
                        "pp_controls": e2["pp"], "pp_controls_low": e2["pp_low"]})
        r = pd.DataFrame(res)
        for col, ncol in (("beta_plain", "n_plain"), ("pp_plain", "n_plain"), ("beta_controls", "n_controls"),
                          ("pp_controls", "n_controls")):
            lo, mid, hi = np.percentile(r[col], [2.5, 50, 97.5])
            rows.append(row("country", audit, "split_videos", f"{col}; median and 95% range over splits",
                            int(r[ncol].median()), float(mid), float(lo), float(hi), np.nan, col,
                            splits=len(r), countries_eligible=len(eligible),
                            share_splits_ci_above_0=float((r[col + "_low"] > 0).mean())
                            if col + "_low" in r else np.nan,
                            share_splits_ci_includes_1=float(((r.beta_controls_low <= 1)
                                                              & (r.beta_controls_high >= 1)).mean())
                            if col == "beta_controls" else np.nan))
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    res = Path("work")
    parser.add_argument("--countries", default=str(res / "countries/A1_countries_{audit}.csv"))
    parser.add_argument("--localities", default=str(res / "localities/J_localities_primary_{audit}.csv"))
    parser.add_argument("--measures", default=str(res / "country_measures/country_measures.csv"))
    parser.add_argument("--windows", type=Path, default=Path("results/audit_windows.csv"))
    parser.add_argument("--summaries", nargs="+", type=Path,
                        default=sorted(Path("paper_data/stats").glob("summary_*.json")))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--parts", nargs="+", default=["label_forms", "probabilistic", "within_rc",
                                                       "norms_bounds", "split_videos"])
    parser.add_argument("--boot", type=int, default=2000)
    parser.add_argument("--draws", type=int, default=1000)
    parser.add_argument("--splits", type=int, default=200)
    args = parser.parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    tables, locs = {}, {}
    for audit in AUDITS:
        t = pd.read_csv(args.countries.format(audit=audit))
        t["u"] = t.unmarked / t.judged
        t["x"] = logit_h(t.none, t.windows)
        tables[audit] = t
        locs[audit] = pd.read_csv(args.localities.format(audit=audit))
    measures = pd.read_csv(args.measures)
    segments = windows_by_audit = None
    if set(args.parts) & {"probabilistic", "split_videos"}:
        segments = load_segments(args.summaries)
        windows_by_audit = {a: load_windows(args.windows, a) for a in AUDITS}
    warnings.simplefilter("ignore")
    settings = {"seed": SEED, "boot": args.boot, "draws": args.draws, "splits": args.splits,
                "grids": {k: [float(v.min()), float(v.max()), len(v)] for k, v in GRIDS.items()}}
    if "label_forms" in args.parts:
        r, tips = label_forms(tables, locs)
        r.to_csv(out / "label_forms_grid.csv", index=False, float_format="%.6g")
        (out / "label_forms_tipping.json").write_text(json.dumps({"settings": settings, "tipping": tips},
                                                                 indent=1, default=str))
        print("label_forms done", len(r), flush=True)
    for part, fn, name in (("probabilistic", lambda: probabilistic_forms(tables, segments, windows_by_audit,
                                                                         args.draws), "label_forms_probabilistic"),
                           ("within_rc", lambda: within_rc(locs, args.boot), "within_country_calibrated"),
                           ("norms_bounds", lambda: norms_bounds(tables, measures), "norms_bounds"),
                           ("split_videos", lambda: split_videos(tables, segments, windows_by_audit, args.splits),
                            "split_videos")):
        if part in args.parts:
            fn().to_csv(out / f"{name}.csv", index=False, float_format="%.6g")
            print(part, "done", flush=True)
    (out / "followup_settings.json").write_text(json.dumps(settings, indent=1))


if __name__ == "__main__":
    main()
