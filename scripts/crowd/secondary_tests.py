"""Three small tests that decide whether secondary claims stay.

  L1 crossing alone. A crossing is "with others" when another judged crossing (unmarked or at a marking) of the
     same segment overlaps it within 1 s: the interval [transition start - 1 s, transition end + 1 s] meets another
     one's (the rule of scripts/crowd/summarise_runs.py, which gave the manuscript's 32.1% against 70.0%). Here it is
     computed for every judged crossing of the counted runs (release_4tu/crossings.csv), not only those whose
     movement could be measured. Three types: unmarked (JAYWALKING), at a marking without a traffic light (COMPLIANT,
     decision reason names a marked crosswalk and no traffic light) and at a light (decision reason names a traffic
     light; the rule facility_types.py uses). Logistic model with country fixed effects (errors clustered by
     segment), and conditional logistic within segment; per country shares. The manuscript's claim stays only if
     unmarked crossers cross with others less often than people at unsignalised markings.
  L2 street types at the window: judged crossings starting within 5, 15, 30 s of an audit window, window with a
     facility against without (negative binomial, alpha 1, exposure = seconds, country fixed effects, errors
     clustered by segment; as A6 of channelling.py), separately on wide roads (4+ lanes) and narrower ones, and in
     urban and other windows, with the interaction facility x street type. Both audit models.
  L3 measurement error carried into the country estimates: draws of the false "at a marking" rate f, the audit's
     missed facilities m (a facility coded none) and the recall ratio r (unmarked crossings found r times less often)
     correct the counts as in A4 of channelling.py (unmarked' = (unmarked + f marked) r, marked' = (1 - f) marked,
     none' = (1 - m) none), combined with a bootstrap of each country's segments. Re-estimated per draw: the country
     ratio per 10 points (negative binomial, exposure hours, plain and with log GDP, urban share and road deaths),
     the quasi-binomial logit-logit slope of u on s, and A2's decomposition (share of the log ratio that random
     crossing and a constant psi would give). Draws are systematic (one f, m, r for all countries) or independent
     per country. The distributions are read from --bias-config (JSON; default: the assumed ranges of A4 of
     channelling.py, U(0, 0.2), U(0, 0.2), U(1, 1.5)); measured values can replace them later as
     {"beta": [a, b]} or {"measured": [k, n]} (Jeffreys beta of a proportion) per parameter and, if needed, per
     audit model. No hand-evaluation data are read here.

    uv run --no-project -p 3.12 --with 'pandas>=3' --with statsmodels --with scipy \
        python scripts/crowd/secondary_tests.py --output-dir work/localities [--bias-config FILE]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.discrete.conditional_models import ConditionalLogit

sys.path.insert(0, str(Path(__file__).resolve().parent))

from exclusions import drop_excluded  # noqa: E402
from channelling import (HOME, MODELS, SEED, ci, country_info, load_segments, load_windows,  # noqa: E402
                         nb_term, psi, window_counts)
from street_robustness import CONTROLS  # noqa: E402

ASSUMED = {"f": {"uniform": [0.0, 0.2]}, "m": {"uniform": [0.0, 0.2]}, "r": {"uniform": [1.0, 1.5]},
           "source": "assumed ranges of channelling.py A4 (no measured values)"}


# ---------------------------------------------------------------- L1

def crossing_types(release: Path, fps: pd.Series) -> pd.DataFrame:
    cols = ["video_key", "country", "person_id", "transition_start_frame", "transition_end_frame",
            "jaywalking_label", "decision_reason"]
    x = drop_excluded(pd.read_csv(release / "crossings.csv", usecols=cols))
    x = x[x.jaywalking_label.isin(["JAYWALKING", "COMPLIANT"])].reset_index(drop=True)
    reason = x.decision_reason.fillna("")
    x["ctype"] = np.select([x.jaywalking_label == "JAYWALKING", reason.str.contains("traffic light"),
                            reason.str.contains("marked crosswalk")], ["unmarked", "light", "marking_no_light"],
                           default="other")
    margin = x.video_key.map(fps).fillna(30.0).round()
    x["a"], x["b"] = x.transition_start_frame - margin, x.transition_end_frame + margin
    with_others = np.zeros(len(x), bool)
    for _, g in x.groupby("video_key", sort=False):
        a, b = g.a.to_numpy(), g.b.to_numpy()
        hit = (a[:, None] <= b[None, :]) & (a[None, :] <= b[:, None])
        np.fill_diagonal(hit, False)
        with_others[g.index.to_numpy()] = hit.any(axis=1)
    x["with_others"] = with_others.astype(int)
    x["others_in_segment"] = x.groupby("video_key").ctype.transform("size") - 1
    return x


def wilson(k: int, n: int) -> list:
    if n == 0:
        return [np.nan, np.nan]
    p, z = k / n, 1.96
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(centre - half, 4), round(centre + half, 4)]


def l1(x: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    out = {"crossings": len(x), "by_type": {}}
    for t, g in x.groupby("ctype"):
        out["by_type"][t] = {"n": len(g), "share_with_others": round(float(g.with_others.mean()), 4),
                             "ci95": wilson(int(g.with_others.sum()), len(g))}
    d = x[x.ctype != "other"].copy()
    d["ctype"] = pd.Categorical(d.ctype, ["marking_no_light", "unmarked", "light"])
    fit = smf.glm("with_others ~ C(ctype) + C(country)", d, family=sm.families.Binomial()).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(d.video_key)[0]})
    out["country_fe_logit_vs_marking_no_light"] = {
        k: odds(fit, f"C(ctype)[T.{k}]") for k in ("unmarked", "light")}
    out["country_fe_logit_vs_marking_no_light"]["n"] = int(fit.nobs)
    fit2 = smf.glm("with_others ~ C(ctype) + np.log1p(others_in_segment) + C(country)", d,
                   family=sm.families.Binomial()).fit(cov_type="cluster",
                                                      cov_kwds={"groups": pd.factorize(d.video_key)[0]})
    out["country_fe_logit_adjusted_log_crossers_in_segment"] = {
        k: odds(fit2, f"C(ctype)[T.{k}]") for k in ("unmarked", "light")}
    # within segment: conditional logit (segments with variation in the outcome and in type)
    v = d.groupby("video_key").agg(o=("with_others", "nunique"), t=("ctype", "nunique"))
    keep = v[(v.o > 1) & (v.t > 1)].index
    s = d[d.video_key.isin(keep)]
    exog = pd.get_dummies(s.ctype, drop_first=True).astype(float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cl = ConditionalLogit(s.with_others.to_numpy(), exog, groups=pd.factorize(s.video_key)[0]).fit(disp=0)
    ci_ = cl.conf_int()
    out["conditional_logit_within_segment_vs_marking_no_light"] = {
        k: {"odds_ratio": round(math.exp(cl.params[k]), 4),
            "ci95": [round(math.exp(ci_.loc[k, 0]), 4), round(math.exp(ci_.loc[k, 1]), 4)],
            "p": float(f"{cl.pvalues[k]:.4g}")} for k in exog.columns}
    out["conditional_logit_within_segment_vs_marking_no_light"]["segments"] = int(len(keep))
    out["conditional_logit_within_segment_vs_marking_no_light"]["crossings"] = len(s)
    rows = []
    for c, g in d.groupby("country"):
        r = {"country": c}
        for t in ("unmarked", "marking_no_light", "light"):
            gg = g[g.ctype == t]
            r[f"n_{t}"] = len(gg)
            r[f"with_others_{t}"] = gg.with_others.mean() if len(gg) else np.nan
            lo, hi = wilson(int(gg.with_others.sum()), len(gg))
            r[f"with_others_{t}_low"], r[f"with_others_{t}_high"] = lo, hi
        rows.append(r)
    t = pd.DataFrame(rows)
    both = t[(t.n_unmarked >= 20) & (t.n_marking_no_light >= 20)]
    out["countries_20_each"] = {
        "countries": len(both),
        "unmarked_lower_than_marking_no_light": int((both.with_others_unmarked < both.with_others_marking_no_light)
                                                    .sum()),
        "intervals_apart_lower": int((both.with_others_unmarked_high < both.with_others_marking_no_light_low).sum()),
        "intervals_apart_higher": int((both.with_others_unmarked_low > both.with_others_marking_no_light_high).sum())}
    out["verdict_claim_survives"] = bool(
        out["country_fe_logit_vs_marking_no_light"]["unmarked"]["ci95"][1] < 1)
    return out, t


def odds(fit, name: str) -> dict:
    lo, hi = fit.conf_int().loc[name]
    return {"odds_ratio": round(math.exp(fit.params[name]), 4), "ci95": [round(math.exp(lo), 4),
                                                                         round(math.exp(hi), 4)],
            "p": float(f"{fit.pvalues[name]:.4g}")}


# ---------------------------------------------------------------- L2

def nb_glm(d: pd.DataFrame, formula: str):
    return smf.glm(formula, d, family=sm.families.NegativeBinomial(alpha=1.0), exposure=d.exposure).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(d.video_key)[0]})


def l2(windows: pd.DataFrame, crossings: pd.DataFrame) -> dict:
    w = windows.assign(facility=1 - windows.no_facility, wide=windows.wide_road.astype(int),
                       urb=windows.urban.astype(int))
    out = {"windows": len(w), "wide_share": round(float(w.wide.mean()), 4),
           "urban_share": round(float(w.urb.mean()), 4)}
    for margin in (5, 15, 30):
        d = window_counts(w, crossings, ("COMPLIANT", "JAYWALKING"), margin)
        r = {"all": {**nb_term(nb_glm(d, "y ~ facility + C(country)"), "facility"), "crossings": int(d.y.sum())}}
        for col, levels in (("wide", {1: "wide_4plus_lanes", 0: "narrower"}), ("urb", {1: "urban", 0: "other"})):
            for value, name in levels.items():
                dd = d[d[col] == value]
                if dd.y.sum() < 20:
                    r[name] = {"error": "not estimable (fewer than 20 crossings)", "crossings": int(dd.y.sum()),
                               "windows": len(dd)}
                    continue
                try:
                    r[name] = {**nb_term(nb_glm(dd, "y ~ facility + C(country)"), "facility"),
                               "crossings": int(dd.y.sum()), "windows": len(dd),
                               "no_facility_share": round(float(1 - dd.facility.mean()), 4)}
                except Exception as error:  # noqa: BLE001
                    r[name] = {"error": str(error)}
            f = nb_glm(d, f"y ~ facility * {col} + C(country)")
            name = f"facility:{col}"
            if np.isfinite(f.bse[name]) and f.bse[name] < 10:
                r[f"interaction_facility_x_{col}"] = nb_term(f, name)
            else:
                r[f"interaction_facility_x_{col}"] = {"error": "not estimable (separation)",
                                                      "coef": float(f.params[name]), "se": float(f.bse[name])}
            r[f"cells_{col}"] = {f"{col}={a},facility={b}": {"windows": len(g), "crossings": int(g.y.sum())}
                                 for (a, b), g in d.groupby([col, "facility"])}
        out[f"margin_{margin}s"] = r
    return out


# ---------------------------------------------------------------- L3

def draw(spec: dict, model: str, size, rng) -> np.ndarray:
    s = spec.get(model, spec) if isinstance(spec, dict) and model in spec else spec
    if "uniform" in s:
        return rng.uniform(*s["uniform"], size)
    if "beta" in s:
        return rng.beta(*s["beta"], size)
    if "measured" in s:  # [k, n] -> Jeffreys beta
        k, n = s["measured"]
        return rng.beta(k + 0.5, n - k + 0.5, size)
    if "fixed" in s:
        return np.full(size, float(s["fixed"]))
    raise ValueError(f"unknown distribution {s}")


def country_arrays(segments: pd.DataFrame, windows: pd.DataFrame) -> tuple[list, list]:
    w = windows.groupby("video_key").agg(n=("clip_id", "size"), none=("no_facility", "sum"))
    s = segments.set_index("video_key").join(w).fillna({"n": 0, "none": 0}).reset_index()
    names, arrays = [], []
    for c, g in s.groupby("country"):
        names.append(c)
        arrays.append(g[["compliant", "jaywalking", "n", "none", "hours"]].to_numpy(float))
    return names, arrays


def estimates(t: pd.DataFrame) -> dict:
    """Country ratio per 10 points (plain, controls), logit-logit slope, decomposition shares."""
    out = {}
    f = smf.negativebinomial("unmarked ~ s", t, exposure=t.hours).fit(disp=0, maxiter=2000)
    obs = math.exp(0.1 * f.params["s"])
    out["ratio_plain"] = obs
    tc = t.dropna(subset=["log_gdp", "urban_pct", "traffic_mortality"])
    f = smf.negativebinomial(f"unmarked ~ s + {CONTROLS}", tc, exposure=tc.hours).fit(disp=0, maxiter=2000)
    out["ratio_controls"] = math.exp(0.1 * f.params["s"])
    d = t[(t.s > 0) & (t.s < 1) & (t.judged > 0)].copy()
    d["logit_s"] = np.log(d.s / (1 - d.s))
    d["u"] = d.unmarked / d.judged
    g = smf.glm("u ~ logit_s", d, family=sm.families.Binomial(), var_weights=d.judged).fit(scale="X2")
    out["logit_logit_slope"] = float(g.params["logit_s"])
    med = float(np.median(t.psi))
    dd = t.assign(random=t.judged * t.s, constant=t.judged * t.s / (t.s + med * (1 - t.s)))
    for k in ("random", "constant"):
        f = smf.negativebinomial(f"{k} ~ s", dd, exposure=dd.hours).fit(disp=0, maxiter=2000)
        out[f"share_{k}"] = math.log(math.exp(0.1 * f.params["s"])) / math.log(obs)
    return out


def table(names, tot: np.ndarray, info: pd.DataFrame) -> pd.DataFrame:
    c, j, n, none, h = tot.T
    t = pd.DataFrame({"country": names, "marked": c, "unmarked": j, "windows": n, "none": none, "hours": h})
    t["judged"] = t.marked + t.unmarked
    t["s"] = t.none / t.windows
    t["psi"] = psi(t.marked, t.unmarked, t.windows - t.none, t.none)
    return t.merge(info[["country", "log_gdp", "urban_pct", "traffic_mortality"]], on="country", how="left")


def l3(segments, windows, info, model: str, config: dict, boot: int) -> tuple[dict, pd.DataFrame]:
    names, arrays = country_arrays(segments, windows)
    point_tot = np.array([a.sum(axis=0) for a in arrays])
    rng = np.random.default_rng(SEED + 3)
    k = len(names)
    rows = []
    scenarios = ("sampling_only", "bias_only_systematic", "systematic", "per_country")
    for scen in scenarios:
        for i in range(boot):
            if scen in ("sampling_only", "systematic", "per_country"):
                tot = np.array([rng.multinomial(len(a), np.full(len(a), 1 / len(a))) @ a for a in arrays])
            else:
                tot = point_tot.copy()
            if scen == "sampling_only":
                f = m = np.zeros(k)
                r = np.ones(k)
            elif scen == "per_country":
                f, m, r = (draw(config[p], model, k, rng) for p in ("f", "m", "r"))
            else:
                f, m, r = (np.repeat(draw(config[p], model, 1, rng), k) for p in ("f", "m", "r"))
            c, j = tot[:, 0], tot[:, 1]
            tot2 = tot.copy()
            tot2[:, 1] = (j + f * c) * r
            tot2[:, 0] = (1 - f) * c
            tot2[:, 3] = (1 - m) * tot[:, 3]
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    e = estimates(table(names, tot2, info))
            except Exception:  # noqa: BLE001
                continue
            rows.append({"scenario": scen, "draw": i, "f_mean": float(np.mean(f)), "m_mean": float(np.mean(m)),
                         "r_mean": float(np.mean(r)), **e})
    draws = pd.DataFrame(rows)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        point = estimates(table(names, point_tot, info))
    out = {"point_no_correction": {k2: round(v, 4) for k2, v in point.items()}, "draws_per_scenario": boot}
    for scen in scenarios:
        g = draws[draws.scenario == scen]
        out[scen] = {"replicates": len(g)}
        for col in ("ratio_plain", "ratio_controls", "logit_logit_slope", "share_random", "share_constant"):
            out[scen][col] = {"median": round(float(g[col].median()), 4),
                              "ci95": [round(x, 4) for x in ci(g[col].to_numpy())]}
        out[scen]["ratio_plain_share_ci_low_above_1"] = bool(ci(g.ratio_plain.to_numpy())[0] > 1)
        out[scen]["ratio_controls_share_ci_low_above_1"] = bool(ci(g.ratio_controls.to_numpy())[0] > 1)
    return out, draws


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--windows", type=Path, default=Path("results/audit_windows.csv"))
    parser.add_argument("--summaries", nargs="+", type=Path,
                        default=sorted(Path("paper_data/stats").glob("summary_*.json")))
    parser.add_argument("--release", type=Path, default=HOME / "release_4tu")
    parser.add_argument("--fps", type=Path, default=Path("work/countries/segment_fps.csv"))
    parser.add_argument("--bias-config", type=Path, help="JSON with distributions of f, m, r (default: assumed)")
    parser.add_argument("--boot", type=int, default=1000)
    parser.add_argument("--parts", nargs="+", default=["L1", "L2", "L3"])
    parser.add_argument("--output-dir", type=Path, default=Path("work/localities"))
    args = parser.parse_args()
    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "L_secondary.json"
    report = json.loads(out_json.read_text()) if out_json.is_file() else {}
    fps = pd.read_csv(args.fps).set_index("video_key").fps
    config = json.loads(args.bias_config.read_text()) if args.bias_config else ASSUMED
    (out_dir / "L3_bias_config_used.json").write_text(json.dumps(config, indent=1), encoding="utf-8")

    def save():
        out_json.write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")

    if "L1" in args.parts:
        x = crossing_types(args.release, fps)
        report["L1"], by = l1(x)
        by.round(4).to_csv(out_dir / "L1_countries.csv", index=False)
        save()
        print("L1", json.dumps(report["L1"]["country_fe_logit_vs_marking_no_light"]), flush=True)
    segments = load_segments(args.summaries)
    info = country_info()
    crossings = None
    for model in MODELS:
        windows = load_windows(args.windows, model)
        if "L2" in args.parts:
            if crossings is None:
                crossings = drop_excluded(pd.read_csv(args.release / "crossings.csv",
                                                      usecols=["video_key", "start_second", "transition_start_frame",
                                                               "jaywalking_label"]))
                crossings["second"] = crossings.start_second + crossings.transition_start_frame / \
                    crossings.video_key.map(fps).fillna(30.0)
            report.setdefault("L2", {})[model] = l2(windows, crossings)
            save()
            print("L2", model, "done", flush=True)
        if "L3" in args.parts:
            report.setdefault("L3", {})[model], draws = l3(segments, windows, info, model, config, args.boot)
            report["L3"]["config"] = config
            draws.round(5).to_csv(out_dir / f"L3_draws_{model}.csv", index=False)
            save()
            print("L3", model, "done", flush=True)
    save()


if __name__ == "__main__":
    main()
