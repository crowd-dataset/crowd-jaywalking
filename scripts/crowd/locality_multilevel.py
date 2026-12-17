"""Localities as the unit: a multilevel model with the audit's sampling error modelled.

Every locality (city or town of mapping.csv) with counted footage, nested in its country. Two parts are fitted
jointly with NUTS (numpyro, four chains):

  Audit (measurement) part, per audited segment s of locality l in country c:
      none_s ~ Binomial(windows_s, inv_logit(m0 + a_c + e_l + g_s))
      a_c ~ N(0, sa), e_l ~ N(0, se), g_s ~ N(0, sg)          (3 windows per segment are not independent)
  The locality's share of windows without a facility, averaged over its segments (logistic-normal approximation),
      pi_l = inv_logit((m0 + a_c + e_l) / sqrt(1 + 0.346 sg^2)),  pi_c = the same without e_l (country's level).
  Localities without audit windows have pi_l from the model (country level plus a draw of e_l).

  Outcome part (primary), unmarked among judged crossings (unmarked + at a marking) of locality l:
      unmarked_l ~ Binomial(judged_l, inv_logit(alpha + bB (pi_c - 0.3) + bW (pi_l - pi_c) + u_c + v_l))
      u_c ~ N(0, su), v_l ~ N(0, sv)
  Secondary: unmarked_l ~ Poisson(hours_l exp(alpha + bB (...) + bW (...) + u_c + v_l)), a Poisson-lognormal
  model (the multilevel form of the negative binomial: v_l takes the extra-Poisson variation).

bB (between countries) and bW (within country, between localities) are reported as odds (rate) ratios per 10
points of pi: exp(0.1 b). Predictors: share without a facility (`none`, the main one) and share with demand and
no facility (`needs`). Both audit models (Qwen3.8-27B, Gemma 4 31B).

Variance split on the link scale: the null model (outcome only, no provision) gives the country and locality
variances (and the latent logistic residual pi^2/3 for the binomial model); the provision model gives the variance
of the between and within linear predictors and the residual variances; "taken by provision" = proportional
reduction of the country and locality variances, and the share of each level's variance carried by provision in
the provision model.

Checks: R-hat and effective sample size of every parameter (random effects included); prior sensitivity (wide and
tight priors); audited localities only; a frequentist cross-check (binomial GEE with an exchangeable correlation
within country, observed shares split into country mean and deviation, i.e. no measurement model).

J3: shrunken locality estimates (unmarked share, pi, the ratio of the locality's share to its country's prediction)
for localities with >= 3 h or >= 30 judged crossings.

    uv run --no-project -p 3.12 --with 'pandas>=3' --with statsmodels --with scipy --with numpyro --with jax \
        python scripts/crowd/locality_multilevel.py --output-dir work/localities
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=4")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import numpyro  # noqa: E402
import numpyro.distributions as dist  # noqa: E402
import pandas as pd  # noqa: E402
import statsmodels.api as sm  # noqa: E402
import statsmodels.formula.api as smf  # noqa: E402
from numpyro.diagnostics import summary  # noqa: E402
from numpyro.infer import MCMC, NUTS  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

from channelling import MODELS, load_segments, load_windows  # noqa: E402

jax.config.update("jax_enable_x64", True)
SEED = 0
C2 = 0.346  # (16 sqrt(3) / (15 pi))^2, logistic-normal mean approximation
CENTRE = 0.3
PRIORS = {
    "default": {"intercept": 2.5, "slope": 10.0, "sigma": 1.0},
    "wide": {"intercept": 5.0, "slope": 30.0, "sigma": 2.5},
    "tight": {"intercept": 1.5, "slope": 3.0, "sigma": 0.5},
}


# ---------------------------------------------------------------- data

def build(segments: pd.DataFrame, windows: pd.DataFrame, predictor: str, audited_only: bool = False) -> dict:
    """Index arrays for localities (with footage), countries and audited segments."""
    keys = ["country", "locality"]
    loc = segments.groupby(keys).agg(hours=("hours", "sum"), unmarked=("jaywalking", "sum"),
                                     marked=("compliant", "sum")).reset_index()
    column = {"none": "no_facility", "needs": "needs_crossing"}[predictor]
    seg = windows.groupby(["video_key", "country", "locality"]).agg(n=("clip_id", "size"),
                                                                    k=(column, "sum")).reset_index()
    if audited_only:
        keep = seg[["country", "locality"]].drop_duplicates()
        loc = loc.merge(keep, on=["country", "locality"])
    loc["judged"] = loc.unmarked + loc.marked
    loc = loc.sort_values(["country", "locality"]).reset_index(drop=True)
    countries = sorted(loc.country.unique())
    cidx = {c: i for i, c in enumerate(countries)}
    lidx = {(r.country, r.locality): i for i, r in enumerate(loc.itertuples())}
    seg = seg[[(c, place) in lidx for c, place in zip(seg.country, seg.locality)]].reset_index(drop=True)
    audit = seg.groupby(["country", "locality"]).agg(windows=("n", "sum"), k=("k", "sum"))
    loc = loc.join(audit, on=["country", "locality"]).fillna({"windows": 0, "k": 0})
    return {"loc": loc, "countries": countries,
            "loc_country": jnp.array(loc.country.map(cidx).to_numpy()),
            "seg_loc": jnp.array([lidx[(c, place)] for c, place in zip(seg.country, seg.locality)]),
            "seg_n": jnp.array(seg.n.to_numpy(float)), "seg_k": jnp.array(seg.k.to_numpy(float)),
            "y": jnp.array(loc.unmarked.to_numpy(float)), "n": jnp.array(loc.judged.to_numpy(float)),
            "log_hours": jnp.array(np.log(loc.hours.to_numpy(float))),
            "n_countries": len(countries), "n_localities": len(loc), "n_segments": len(seg)}


# ---------------------------------------------------------------- models

def model(d: dict, outcome: str = "binomial", provision: bool = True, prior: str = "default",
          fixed: dict | None = None, rates: dict | None = None) -> None:
    """outcome "none" fits the audit part alone; fixed = {"pi_c", "pi_l"} replaces the audit part (two-stage).
    rates = {"se", "sp"} (scalars or one value per audited segment): the audit model's sensitivity and specificity
    for "no facility"; the windows' binomial then has p = Se s + (1 - Sp) (1 - s) with s the true share. Without
    rates, or with Se = Sp = 1, the audit part is the one above, unchanged."""
    p = PRIORS[prior]
    nc, nl = d["n_countries"], d["n_localities"]
    cc = d["loc_country"]
    alpha = numpyro.sample("alpha", dist.Normal(-2.0 if outcome == "binomial" else 0.0, p["intercept"]))
    su = numpyro.sample("su", dist.HalfNormal(p["sigma"]))
    sv = numpyro.sample("sv", dist.HalfNormal(p["sigma"]))
    zu = numpyro.sample("zu", dist.Normal(0, 1).expand([nc]))
    zv = numpyro.sample("zv", dist.Normal(0, 1).expand([nl]))
    eta = alpha + su * zu[cc] + sv * zv
    if fixed is not None:
        b_between = numpyro.sample("b_between", dist.Normal(0, p["slope"]))
        b_within = numpyro.sample("b_within", dist.Normal(0, p["slope"]))
        eta = eta + b_between * (fixed["pi_c"][cc] - CENTRE) + b_within * (fixed["pi_l"] - fixed["pi_c"][cc])
    elif provision:
        m0 = numpyro.sample("m0", dist.Normal(0, p["intercept"]))
        sa = numpyro.sample("sa", dist.HalfNormal(p["sigma"]))
        se = numpyro.sample("se", dist.HalfNormal(p["sigma"]))
        sg = numpyro.sample("sg", dist.HalfNormal(p["sigma"]))
        za = numpyro.sample("za", dist.Normal(0, 1).expand([nc]))
        ze = numpyro.sample("ze", dist.Normal(0, 1).expand([nl]))
        zg = numpyro.sample("zg", dist.Normal(0, 1).expand([d["n_segments"]]))
        country_level = m0 + sa * za
        loc_level = country_level[cc] + se * ze
        sl = d["seg_loc"]
        if misclassified(rates):
            true = jax.nn.sigmoid(loc_level[sl] + sg * zg)
            seen = rates["se"] * true + (1 - rates["sp"]) * (1 - true)
            numpyro.sample("audit", dist.Binomial(d["seg_n"], probs=seen), obs=d["seg_k"])
        else:
            numpyro.sample("audit", dist.Binomial(d["seg_n"], logits=loc_level[sl] + sg * zg), obs=d["seg_k"])
        scale = jnp.sqrt(1 + C2 * sg ** 2)
        pi_c = jax.nn.sigmoid(country_level / scale)
        pi_l = jax.nn.sigmoid(loc_level / scale)
        b_between = numpyro.sample("b_between", dist.Normal(0, p["slope"]))
        b_within = numpyro.sample("b_within", dist.Normal(0, p["slope"]))
        eta = eta + b_between * (pi_c[cc] - CENTRE) + b_within * (pi_l - pi_c[cc])
    if outcome == "none":
        return
    if outcome == "binomial":
        numpyro.sample("y", dist.Binomial(d["n"], logits=eta), obs=d["y"])
    else:
        numpyro.sample("y", dist.Poisson(jnp.exp(eta + d["log_hours"])), obs=d["y"])


def misclassified(rates: dict | None) -> bool:
    """True when rates are given and Se or Sp differs from 1 somewhere."""
    return rates is not None and bool(np.any(np.asarray(rates["se"]) != 1) or np.any(np.asarray(rates["sp"]) != 1))


def fit(d: dict, seed: int, warmup: int, draws: int, **kwargs):
    kernel = NUTS(model, target_accept_prob=0.9)
    mcmc = MCMC(kernel, num_warmup=warmup, num_samples=draws, num_chains=4, chain_method="parallel",
                progress_bar=False)
    start = time.time()
    mcmc.run(jax.random.PRNGKey(seed), d, extra_fields=("diverging",), **kwargs)
    jax.block_until_ready(mcmc.get_samples())
    return mcmc, time.time() - start


# ---------------------------------------------------------------- summaries

def diagnostics(mcmc) -> dict:
    s = summary(mcmc.get_samples(group_by_chain=True))
    rhat = {k: float(np.nanmax(v["r_hat"])) for k, v in s.items()}
    ess = {k: float(np.nanmin(v["n_eff"])) for k, v in s.items()}
    return {"max_rhat": round(max(rhat.values()), 4), "max_rhat_parameter": max(rhat, key=rhat.get),
            "min_ess_bulk": round(min(ess.values()), 1), "min_ess_parameter": min(ess, key=ess.get),
            "divergences": int(mcmc.get_extra_fields()["diverging"].sum()),
            "rhat_main": {k: round(rhat[k], 4) for k in rhat if not k.startswith("z")},
            "ess_main": {k: round(ess[k], 1) for k in ess if not k.startswith("z")}}


def interval(x: np.ndarray, digits: int = 4) -> dict:
    return {"median": round(float(np.median(x)), digits),
            "ci95": [round(float(np.percentile(x, 2.5)), digits), round(float(np.percentile(x, 97.5)), digits)]}


def ratio(b: np.ndarray) -> dict:
    out = interval(np.exp(0.1 * b))
    out["p_below_1"] = round(float((b < 0).mean()), 4)
    return out


def derived(d: dict, s: dict) -> dict:
    """Locality and country quantities per draw (numpy)."""
    cc = np.asarray(d["loc_country"])
    scale = np.sqrt(1 + C2 * s["sg"] ** 2)[:, None]
    country_level = s["m0"][:, None] + s["sa"][:, None] * s["za"]
    loc_level = country_level[:, cc] + s["se"][:, None] * s["ze"]
    pi_c, pi_l = 1 / (1 + np.exp(-country_level / scale)), 1 / (1 + np.exp(-loc_level / scale))
    between = s["b_between"][:, None] * (pi_c - CENTRE)
    within = s["b_within"][:, None] * (pi_l - pi_c[:, cc])
    u = s["su"][:, None] * s["zu"]
    v = s["sv"][:, None] * s["zv"]
    country_pred = s["alpha"][:, None] + between[:, cc] + u[:, cc]
    return {"pi_c": pi_c, "pi_l": pi_l, "between": between, "within": within, "u": u, "v": v,
            "country_pred": country_pred, "eta": country_pred + within + v}


def variance_split(d: dict, s: dict, null: dict | None, outcome: str) -> dict:
    x = derived(d, s)
    var_b = x["between"].var(axis=1)  # across countries
    var_w = x["within"].var(axis=1)  # across localities
    su2, sv2 = s["su"] ** 2, s["sv"] ** 2
    out = {"var_between_provision": interval(var_b), "var_within_provision": interval(var_w),
           "var_country_residual": interval(su2), "var_locality_residual": interval(sv2),
           "share_of_country_level_taken_by_provision": interval(var_b / (var_b + su2)),
           "share_of_locality_level_taken_by_provision": interval(var_w / (var_w + sv2))}
    if null is not None:
        su0, sv0 = null["su"] ** 2, null["sv"] ** 2
        latent = math.pi ** 2 / 3 if outcome == "binomial" else 0.0
        out["null_var_country"] = interval(su0)
        out["null_var_locality"] = interval(sv0)
        out["null_share_country"] = interval(su0 / (su0 + sv0))
        if latent:
            out["null_icc_country_latent"] = interval(su0 / (su0 + sv0 + latent))
            out["null_icc_locality_latent"] = interval(sv0 / (su0 + sv0 + latent))
        out["prv_country_medians"] = round(1 - float(np.median(su2)) / float(np.median(su0)), 4)
        out["prv_locality_medians"] = round(1 - float(np.median(sv2)) / float(np.median(sv0)), 4)
    return out


def locality_table(d: dict, s: dict, outcome: str) -> pd.DataFrame:
    x = derived(d, s)
    loc = d["loc"].copy()
    link = (lambda e: 1 / (1 + np.exp(-e))) if outcome == "binomial" else np.exp
    share, pred = link(x["eta"]), link(x["country_pred"])
    q = [2.5, 50, 97.5]
    for name, values in (("unmarked_share" if outcome == "binomial" else "rate_per_h", share),
                         ("pi", x["pi_l"]), ("ratio_to_country_prediction", share / pred)):
        lo, mid, hi = np.percentile(values, q, axis=0)
        loc[name] = mid
        loc[name + "_low"] = lo
        loc[name + "_high"] = hi
    loc["observed_s"] = loc.k / loc.windows.replace(0, np.nan)
    loc["observed_u"] = loc.unmarked / loc.judged.replace(0, np.nan)
    return loc


def frequentist(segments: pd.DataFrame, windows: pd.DataFrame, predictor: str) -> dict:
    """Binomial GEE, exchangeable within country, observed shares (no measurement model)."""
    column = {"none": "no_facility", "needs": "needs_crossing"}[predictor]
    a = windows.groupby(["country", "locality"]).agg(w=("clip_id", "size"), k=(column, "sum")).reset_index()
    c = segments.groupby(["country", "locality"]).agg(unmarked=("jaywalking", "sum"),
                                                      marked=("compliant", "sum"),
                                                      hours=("hours", "sum")).reset_index()
    t = a.merge(c, on=["country", "locality"])
    t["judged"] = t.unmarked + t.marked
    t["s"] = t.k / t.w
    cw = t.groupby("country").apply(lambda g: np.average(g.s, weights=g.w), include_groups=False)
    t["s_between"] = t.country.map(cw) - CENTRE
    t["s_within"] = t.s - t.country.map(cw)
    out = {}
    b = t[t.judged > 0].copy()
    b["u"] = b.unmarked / b.judged
    f = smf.gee("u ~ s_between + s_within", groups="country", data=b, family=sm.families.Binomial(),
                cov_struct=sm.cov_struct.Exchangeable(), weights=b.judged).fit()
    out["binomial_gee"] = {k: term(f, k) for k in ("s_between", "s_within")}
    out["binomial_gee"]["localities"], out["binomial_gee"]["countries"] = len(b), int(b.country.nunique())
    f = smf.gee("unmarked ~ s_between + s_within", groups="country", data=t, offset=np.log(t.hours),
                family=sm.families.Poisson(), cov_struct=sm.cov_struct.Exchangeable()).fit()
    out["poisson_gee"] = {k: term(f, k) for k in ("s_between", "s_within")}
    out["poisson_gee"]["localities"] = len(t)
    from country_effects import fe_sample, left_out_text  # countries without information left out of this fit
    bf, left = fe_sample(b)
    f = smf.glm("u ~ s_within + C(country)", data=bf, family=sm.families.Binomial(), var_weights=bf.judged).fit(
        scale="X2", cov_type="cluster", cov_kwds={"groups": pd.factorize(bf.country)[0]})
    out["quasibinomial_country_fe_within"] = term(f, "s_within")
    out["quasibinomial_country_fe_within"].update(localities=len(bf), localities_analysed=len(b),
                                                  countries=int(bf.country.nunique()),
                                                  left_out=left_out_text(left))
    return out


def term(f, name: str) -> dict:
    lo, hi = f.conf_int().loc[name]
    return {"ratio_per_10_points": round(math.exp(0.1 * f.params[name]), 4),
            "ci95": [round(math.exp(0.1 * lo), 4), round(math.exp(0.1 * hi), 4)],
            "p": float(f"{f.pvalues[name]:.4g}")}


def two_stage(segments, windows, predictor, args) -> dict:
    """Regression calibration without feedback: posterior means of pi from the audit part alone, then the outcome."""
    d = build(segments, windows, predictor)
    mcmc, _ = fit(d, SEED, args.warmup, args.draws, outcome="none", provision=True)
    s = {k: np.asarray(v) for k, v in mcmc.get_samples().items()}
    cc = np.asarray(d["loc_country"])
    scale = np.sqrt(1 + C2 * s["sg"] ** 2)[:, None]
    country_level = s["m0"][:, None] + s["sa"][:, None] * s["za"]
    loc_level = country_level[:, cc] + s["se"][:, None] * s["ze"]
    pi_c = (1 / (1 + np.exp(-country_level / scale))).mean(axis=0)
    pi_l = (1 / (1 + np.exp(-loc_level / scale))).mean(axis=0)
    audit_diag = diagnostics(mcmc)
    fixed = {"pi_c": jnp.array(pi_c), "pi_l": jnp.array(pi_l)}
    mcmc, seconds = fit(d, SEED, args.warmup, args.draws, outcome="binomial", provision=False, fixed=fixed)
    o = {k: np.asarray(v) for k, v in mcmc.get_samples().items()}
    audited = (d["loc"].windows > 0).to_numpy()
    dev = pi_l - pi_c[cc]
    return {"between_per_10_points": ratio(o["b_between"]), "within_per_10_points": ratio(o["b_within"]),
            "sigma": {k: interval(o[k]) for k in ("su", "sv")}, "diagnostics_audit_part": audit_diag,
            "diagnostics": diagnostics(mcmc), "seconds": round(seconds, 1),
            "sd_within_deviation_audited": round(float(dev[audited].std()), 4),
            "sd_within_deviation_unaudited": round(float(dev[~audited].std()), 4),
            "note": "intervals do not carry the audit part's uncertainty (posterior means plugged in)"}


# ---------------------------------------------------------------- main

def run(segments, windows, predictor, outcome, prior, audited_only, args, null=None) -> tuple[dict, dict, dict]:
    d = build(segments, windows, predictor, audited_only)
    mcmc, seconds = fit(d, SEED, args.warmup, args.draws, outcome=outcome, provision=True, prior=prior)
    s = {k: np.asarray(v) for k, v in mcmc.get_samples().items()}
    res = {"localities": d["n_localities"], "countries": d["n_countries"], "audited_segments": d["n_segments"],
           "audited_localities": int((d["loc"].windows > 0).sum()),
           "localities_with_judged": int((d["loc"].judged > 0).sum()), "seconds": round(seconds, 1),
           "between_per_10_points": ratio(s["b_between"]), "within_per_10_points": ratio(s["b_within"]),
           "sigma": {k: interval(s[k]) for k in ("su", "sv", "sa", "se", "sg")},
           "diagnostics": diagnostics(mcmc)}
    res["variance"] = variance_split(d, s, null, outcome)
    return res, d, s


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--windows", type=Path, default=Path("results/audit_windows.csv"))
    parser.add_argument("--summaries", nargs="+", type=Path,
                        default=sorted(Path("run_summaries").glob("summary_*.json")))
    parser.add_argument("--output-dir", type=Path, default=Path("work/localities"))
    parser.add_argument("--warmup", type=int, default=1000)
    parser.add_argument("--draws", type=int, default=1000)
    parser.add_argument("--parts", nargs="+",
                        default=["null", "primary", "needs", "poisson", "audited", "two_stage", "priors"])
    args = parser.parse_args()
    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "J_multilevel.json"
    report = json.loads(out_json.read_text()) if out_json.is_file() else {}
    report["settings"] = {"seed": SEED, "chains": 4, "warmup": args.warmup, "draws": args.draws,
                          "target_accept": 0.9, "priors": PRIORS, "centre_of_between": CENTRE,
                          "numpyro": numpyro.__version__, "jax": jax.__version__}
    segments = load_segments(args.summaries)
    report["data"] = {"segments": len(segments), "hours": round(float(segments.hours.sum()), 2),
                      "unmarked": int(segments.jaywalking.sum()), "marked": int(segments.compliant.sum()),
                      "localities_with_footage": int(segments.groupby(["country", "locality"]).ngroups)}

    def save():
        out_json.write_text(json.dumps(report, indent=1), encoding="utf-8")

    nulls = {}
    for outcome in ("binomial", "poisson"):
        if "null" not in args.parts and f"null_{outcome}" in report:
            continue
        d = build(segments, load_windows(args.windows, "qwen"), "none")
        mcmc, seconds = fit(d, SEED, args.warmup, args.draws, outcome=outcome, provision=False)
        s = {k: np.asarray(v) for k, v in mcmc.get_samples().items()}
        nulls[outcome] = {"su": s["su"], "sv": s["sv"]}
        np.savez(out_dir / f"J_null_{outcome}_draws.npz", su=s["su"], sv=s["sv"])
        report[f"null_{outcome}"] = {"sigma": {k: interval(s[k]) for k in ("su", "sv")},
                                     "seconds": round(seconds, 1), "diagnostics": diagnostics(mcmc)}
        save()
        print("null", outcome, report[f"null_{outcome}"]["sigma"], flush=True)
    for outcome in ("binomial", "poisson"):
        if outcome not in nulls:
            z = np.load(out_dir / f"J_null_{outcome}_draws.npz")
            nulls[outcome] = {"su": z["su"], "sv": z["sv"]}

    specs = []
    for m in MODELS:
        if "primary" in args.parts:
            specs.append((m, "none", "binomial", "default", False, "primary"))
        if "needs" in args.parts:
            specs.append((m, "needs", "binomial", "default", False, "needs"))
        if "poisson" in args.parts:
            specs.append((m, "none", "poisson", "default", False, "poisson"))
        if "audited" in args.parts:
            specs.append((m, "none", "binomial", "default", True, "audited_only"))
        if "two_stage" in args.parts:
            specs.append((m, "none", "binomial", "default", False, "two_stage"))
        if "priors" in args.parts:
            specs += [(m, "none", "binomial", "wide", False, "prior_wide"),
                      (m, "none", "binomial", "tight", False, "prior_tight")]
    cache = {}
    for m, predictor, outcome, prior, audited_only, name in specs:
        if m not in cache:
            cache[m] = load_windows(args.windows, m)
        windows = cache[m]
        if name == "two_stage":
            report.setdefault(m, {})[name] = two_stage(segments, windows, predictor, args)
            save()
            print(m, name, report[m][name]["within_per_10_points"], flush=True)
            continue
        res, d, s = run(segments, windows, predictor, outcome, prior, audited_only, args, nulls[outcome])
        res["spec"] = {"audit_model": m, "predictor": predictor, "outcome": outcome, "prior": prior,
                       "audited_only": audited_only}
        report.setdefault(m, {})[name] = res
        if name in ("primary", "poisson"):
            t = locality_table(d, s, outcome)
            t.round(5).to_csv(out_dir / f"J_localities_{name}_{m}.csv", index=False)
            big = t[(t.hours >= 3) | (t.judged >= 30)]
            big.round(5).to_csv(out_dir / f"J3_localities_{name}_{m}.csv", index=False)
            res["j3_localities"] = len(big)
            res["j3_ratio_interval_excludes_1"] = {
                "above": int((big.ratio_to_country_prediction_low > 1).sum()),
                "below": int((big.ratio_to_country_prediction_high < 1).sum())}
        if name == "primary":
            report[m]["frequentist_none"] = frequentist(segments, windows, "none")
            report[m]["frequentist_needs"] = frequentist(segments, windows, "needs")
        save()
        print(m, name, res["between_per_10_points"], res["within_per_10_points"],
              res["diagnostics"]["max_rhat"], res["diagnostics"]["min_ess_bulk"], res["seconds"], flush=True)
    save()


if __name__ == "__main__":
    main()
