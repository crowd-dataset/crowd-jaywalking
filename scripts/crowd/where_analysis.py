"""Where unmarked crossings happen, by country: analysis of the model-coded sample (spike/where_main_job.sh).

Every number here is MODEL-CODED, NOT HAND-CHECKED (two vision-language models read the context frames of each
sampled crossing; spike/where_prompt.py, frozen wording). Written and tested on made-up answers before the
sample's answers were opened; the specification follows the protocol of the sample.

Data
- answers_table.csv of the main job: one row per item, model and wording (item s0001.. = the sample's crossings,
  jaad_* = JAAD's test half; wording "audit" = the street audit's unchanged prompt on 300 sampled crossings).
- main_sample_items.csv (item_id -> crossing_id) and sample.csv (country, video, World Bank income group, sampling
  weight N_c / n_c) of scripts/crowd/where_sample.py.
- Provision, x: the country measure of the primary analysis, from the primary audit model's country table
  (work/countries/A1_countries_qwen.csv): share of audited street windows WITH a crossing facility,
  1 - s = 1 - none / windows; standardised (mean 0, SD 1) over the countries in each outcome's data. Second x:
  World Bank income group as a linear trend (Low 0, Lower middle 1, Upper middle 2, High 3).

Outcomes (primary model's codes, Qwen3.8-27B)
- at_junction: junction == at_junction, among crossings with crossed car_road or side_road and junction
  at_junction or between_junctions (a lower bound: the frames show a junction at the place of the crossing).
- not_a_road: crossed == not_a_road, among crossings with crossed car_road, side_road or not_a_road.
Lanes are not analysed (both lane items answered "2" for almost everyone on JAAD; a second round of lane wordings
reached no kappa of 0.4): lanes_crossed and number_of_lanes appear only as distributions labelled not measured.

Tests, for each x: mixed logistic regression with a country random intercept (maximum likelihood, adaptive-free
Gauss-Hermite quadrature with 25 nodes), odds ratio per SD of provision (per income group step), Wald P; Holm over
the two outcomes for each x. 95% intervals by a two-stage bootstrap: countries with replacement, then videos with
replacement within each drawn country (DRAWS draws, PCG64 seed SEED); the same draws give the intervals of the
weighted shares by income group. Checks: the country-level regression of the country share on x weighted by n
(percentage points per SD, HC1 errors) and Spearman's rho. Sensitivities (Wald intervals only, outside Holm): the
second model's codes; provision from the second audit model (A1_countries_gemma.csv); logit of provision.

Descriptive: agreement of the two models per item (Cohen's kappa, bootstrap interval with the same draws);
"cannot tell" by income group and by country; road_type shares by income group (no test); the audit's unchanged
prompt against this request on the same crossings (road_type; number_of_lanes as a distribution; primary model).
JAAD's test half (street videos, people who cross): junction kappa (and lanes kappa) by the rule of the development
half, with a bootstrap over people (2,000 draws, seed 20261210), junction sensitivity and specificity, crossed =
not_a_road against parking lots and garages, the audit's zebra_crossing_visible against designated.

Figure where_country_shares (png and html with Plotly embedded): country shares against provision, sized by n,
coloured by income group.

    uv run --no-project -p 3.12 --with pandas --with statsmodels --with scipy --with matplotlib --with plotly \
        python scripts/crowd/where_analysis.py --answers ANSWERS_TABLE --output-dir OUT
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, stats

sys.path.insert(0, str(Path(__file__).resolve().parent))

from full_precision import keep, write_rows  # noqa: E402
from where_dev_tables import jaad_junction, jaad_lanes, kappa, model_junction, model_lanes  # noqa: E402
from figure_files import save_matplotlib  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "work/where_sample"
PRIMARY, SECOND = "qwen3.8-27b", "gemma4-31b"
WORDING = "plain"
NOTE = "model-coded, not hand-checked"
LANES_NOTE = "not measured (JAAD kappa about 0.05)"
SEED, DRAWS, JAAD_SEED = 20261210, 2000, 20261210
INCOME = ["Low income", "Lower middle income", "Upper middle income", "High income"]
ROAD = ("car_road", "side_road")
ITEMS = ["road_type", "zebra_crossing_visible", "traffic_signal_visible", "number_of_lanes", "median",
         "pedestrian_fencing", "crossed", "junction", "lanes_crossed"]
GH_T, GH_W = np.polynomial.hermite.hermgauss(25)


# ---------------------------------------------------------------- mixed logistic regression (random intercept)

def _negloglik(theta, y, X, order, starts):
    beta, log_sigma = theta[:-1], theta[-1]
    eta = (X @ beta)[order][:, None] + np.sqrt(2) * np.exp(log_sigma) * GH_T[None, :]
    yy = y[order][:, None]
    ll = yy * eta - np.logaddexp(0, eta)
    per_group = np.add.reduceat(ll, starts, axis=0) + np.log(GH_W / np.sqrt(np.pi))[None, :]
    m = per_group.max(axis=1, keepdims=True)
    return -float(np.sum(m[:, 0] + np.log(np.exp(per_group - m).sum(axis=1))))


def _hessian(f, x, h=1e-4):
    k = len(x)
    H = np.zeros((k, k))
    for i in range(k):
        for j in range(i, k):
            e_i, e_j = np.eye(k)[i] * h, np.eye(k)[j] * h
            value = f(x + e_i + e_j) - f(x + e_i - e_j) - f(x - e_i + e_j) + f(x - e_i - e_j)
            H[i, j] = H[j, i] = value / (4 * h * h)
    return H


def fit_mixed(y, x, group, start=None, se=True) -> dict:
    """Logistic regression y ~ 1 + x with a normal random intercept per group, by maximum likelihood."""
    y, x = np.asarray(y, float), np.asarray(x, float)
    codes, group = np.unique(np.asarray(group), return_inverse=True)
    order = np.argsort(group, kind="stable")
    starts = np.flatnonzero(np.r_[True, np.diff(group[order]) != 0])
    X = np.column_stack([np.ones_like(x), x])
    f = lambda t: _negloglik(t, y, X, order, starts)  # noqa: E731
    theta0 = np.array([0.0, 0.0, np.log(0.5)]) if start is None else np.asarray(start, float)
    res = optimize.minimize(f, theta0, method="L-BFGS-B", bounds=[(None, None), (None, None), (-7, 3)])
    out = {"b0": res.x[0], "b1": res.x[1], "sigma": float(np.exp(res.x[2])), "theta": res.x, "converged": res.success,
           "n": len(y), "groups": len(codes)}
    if se:
        cov = np.linalg.pinv(_hessian(f, res.x))
        out["se_b1"] = float(np.sqrt(max(cov[1, 1], 0)))
        out["p"] = float(2 * stats.norm.sf(abs(res.x[1]) / out["se_b1"])) if out["se_b1"] > 0 else float("nan")
    return out


def holm(p: list[float]) -> list[float]:
    order = np.argsort(p)
    adjusted, running = [0.0] * len(p), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adjusted[i] = running
    return adjusted


# ---------------------------------------------------------------- bootstrap over countries, then videos

def cluster_draws(frame: pd.DataFrame, draws: int, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Row indices and new country ids of each draw: countries with replacement, then videos within them."""
    rng = np.random.Generator(np.random.PCG64(seed))
    countries = sorted(frame["country"].unique())
    videos = {c: {v: g.index.to_numpy() for v, g in frame[frame["country"] == c].groupby("video_key")}
              for c in countries}
    out = []
    for _ in range(draws):
        rows, ids = [], []
        for k, c in enumerate(rng.choice(countries, len(countries), replace=True)):
            keys = list(videos[c])
            for v in rng.choice(len(keys), len(keys), replace=True):
                idx = videos[c][keys[v]]
                rows.append(idx)
                ids.append(np.full(len(idx), k))
        out.append((np.concatenate(rows), np.concatenate(ids)))
    return out


def weighted_share(y, w) -> float:
    w = np.asarray(w, float)
    return float(np.sum(np.asarray(y, float) * w) / np.sum(w)) if np.sum(w) > 0 else float("nan")


def percentile(values) -> tuple[float, float]:
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    return (float("nan"), float("nan")) if len(v) == 0 else tuple(float(q) for q in np.percentile(v, [2.5, 97.5]))


# ---------------------------------------------------------------- data

def load(answers: Path, items: Path, sample: Path) -> pd.DataFrame:
    table = pd.read_csv(answers, dtype=str, keep_default_na=False)
    key = pd.read_csv(items, dtype=str, keep_default_na=False)[["item_id", "crossing_id"]]
    smp = pd.read_csv(sample, dtype={"weight": float}, keep_default_na=False)
    from exclusions import where_sample
    final = where_sample(smp)  # with the rules of the final data in force: final unmarked crossings, final weights
    gone = set(smp["crossing_id"]) - set(final["crossing_id"])  # sampled crossings that are no longer unmarked
    final = final[["crossing_id", "country", "wb_income_group", "video_key", "weight", "N_c", "n_c"]]
    table = table.merge(key, on="item_id", how="left")
    return table[~table["crossing_id"].isin(gone)].merge(final, on="crossing_id", how="left")


def provision(path: Path) -> pd.Series:
    c = pd.read_csv(path)
    return pd.Series((1 - c["none"] / c["windows"]).to_numpy(), index=c["country"].to_numpy())


def outcomes(codes: pd.DataFrame) -> dict[str, pd.DataFrame]:
    road = codes[codes["crossed"].isin(ROAD) & codes["junction"].isin(["at_junction", "between_junctions"])]
    definite = codes[codes["crossed"].isin(ROAD + ("not_a_road",))]
    return {"at_junction": road.assign(y=(road["junction"] == "at_junction").astype(float)),
            "not_a_road": definite.assign(y=(definite["crossed"] == "not_a_road").astype(float))}


def add_x(frame: pd.DataFrame, prov: pd.Series, logit: bool = False) -> pd.DataFrame:
    p = frame["country"].map(prov).astype(float)
    if p.isna().any():
        raise ValueError(f"no provision for {sorted(frame.loc[p.isna(), 'country'].unique())}")
    if logit:
        p = np.log(p.clip(1e-3, 1 - 1e-3) / (1 - p.clip(1e-3, 1 - 1e-3)))
    countries = frame.drop_duplicates("country")["country"]
    values = countries.map(prov).astype(float)
    if logit:
        values = np.log(values.clip(1e-3, 1 - 1e-3) / (1 - values.clip(1e-3, 1 - 1e-3)))
    mean, sd = values.mean(), values.std(ddof=0)
    return frame.assign(provision_z=(p - mean) / sd, income_score=frame["wb_income_group"].map(
        {g: i for i, g in enumerate(INCOME)}).astype(float), provision_mean=mean, provision_sd=sd)


def country_table(frame: pd.DataFrame, prov: pd.Series) -> pd.DataFrame:
    g = frame.groupby("country").agg(n=("y", "size"), events=("y", "sum"), share=("y", "mean"),
                                     wb_income_group=("wb_income_group", "first"),
                                     provision_z=("provision_z", "first"), income_score=("income_score", "first"))
    return g.assign(provision=g.index.map(prov)).reset_index()


def country_checks(ct: pd.DataFrame, xname: str) -> dict:
    import statsmodels.api as sm

    fit = sm.WLS(ct["share"], sm.add_constant(ct[xname]), weights=ct["n"]).fit(cov_type="HC1")
    low, high = fit.conf_int().loc[xname]
    rho, p_rho = stats.spearmanr(ct[xname], ct["share"])
    return {"wls_points_per_unit": keep(100 * fit.params[xname], 2), "wls_low": keep(100 * low, 2),
            "wls_high": keep(100 * high, 2), "wls_p": float(fit.pvalues[xname]), "n_countries": len(ct),
            "spearman_rho": keep(float(rho), 3), "spearman_p": float(p_rho)}


def test_x(frame: pd.DataFrame, xname: str, draws) -> dict:
    full = fit_mixed(frame["y"], frame[xname], frame["country"])
    boot = []
    y, x = frame["y"].to_numpy(), frame[xname].to_numpy()
    for rows, ids in draws:
        b = fit_mixed(y[rows], x[rows], ids, start=full["theta"], se=False)
        boot.append(b["b1"])
    low, high = percentile(boot)
    boot = np.asarray(boot)
    return {"n": full["n"], "countries": full["groups"], "log_or": keep(full["b1"], 4),
            "odds_ratio": keep(float(np.exp(full["b1"])), 3), "or_low": keep(float(np.exp(low)), 3),
            "or_high": keep(float(np.exp(high)), 3),
            "wald_or_low": keep(float(np.exp(full["b1"] - 1.96 * full["se_b1"])), 3),
            "wald_or_high": keep(float(np.exp(full["b1"] + 1.96 * full["se_b1"])), 3), "p_wald": full["p"],
            "p_bootstrap": float(min(1.0, 2 * min(np.mean(boot <= 0), np.mean(boot >= 0)))),
            "sigma_country": keep(full["sigma"], 3), "converged": bool(full["converged"])}


def shares_by_income(frame: pd.DataFrame, draws) -> list[dict]:
    rows = []
    y, w, g = frame["y"].to_numpy(), frame["weight"].to_numpy(), frame["wb_income_group"].to_numpy()
    for group in INCOME + ["all"]:
        mask = np.ones(len(y), bool) if group == "all" else g == group
        est = weighted_share(y[mask], w[mask])
        boot = [weighted_share(y[r][(m := (np.ones(len(r), bool) if group == "all" else g[r] == group))], w[r][m])
                for r, _ in draws]
        low, high = percentile(boot)
        rows.append({"income_group": group, "n": int(mask.sum()), "countries": int(frame[mask]["country"].nunique()),
                     "weighted_share": keep(est, 4), "low": keep(low, 4), "high": keep(high, 4),
                     "unweighted_share": keep(float(y[mask].mean()), 4) if mask.any() else float("nan"),
                     "coding": NOTE})
    return rows


# ---------------------------------------------------------------- descriptive parts

def agreement(sample: pd.DataFrame, draws: int, seed: int) -> list[dict]:
    """Cohen's kappa of the two models per item on the crossings both answered; bootstrap as for the tests."""
    a = sample[sample["model"] == PRIMARY].set_index("item_id")
    b = sample[sample["model"] == SECOND].set_index("item_id")
    both = a.index.intersection(b.index)
    a, b = a.loc[both].reset_index(), b.loc[both].reset_index()
    boot_rows = [r for r, _ in cluster_draws(a, draws, seed)]
    rows = []
    for item in ITEMS:
        x, y = a[item].to_numpy(), b[item].to_numpy()
        low, high = percentile([kappa(list(x[r]), list(y[r])) for r in boot_rows])
        rows.append({"item": item, "n": len(x), "agreement": keep(float(np.mean(x == y)), 3),
                     "kappa": keep(kappa(list(x), list(y)), 3), "low": keep(low, 3), "high": keep(high, 3),
                     "coding": NOTE})
    return rows


def cannot_tell(codes: pd.DataFrame, by: str) -> list[dict]:
    rows = []
    on_road = codes["crossed"].isin(ROAD)
    for key, g in codes.groupby(by):
        r = g[on_road.loc[g.index]]
        rows.append({by: key, "n": len(g), "crossed_cannot_tell": keep(weighted_share(
            g["crossed"] == "cannot_tell", g["weight"]), 4), "n_on_road": len(r),
            "junction_cannot_tell_on_road": keep(weighted_share(r["junction"] == "cannot_tell", r["weight"]), 4)
            if len(r) else float("nan"), "coding": NOTE})
    return rows


def road_types(codes: pd.DataFrame) -> list[dict]:
    rows = []
    for group in INCOME + ["all"]:
        g = codes if group == "all" else codes[codes["wb_income_group"] == group]
        total = g["weight"].sum()
        for value, h in g.groupby("road_type"):
            rows.append({"income_group": group, "road_type": value, "n": len(h),
                         "weighted_share": keep(h["weight"].sum() / total, 4), "coding": NOTE})
    return rows


def between_prompts(table: pd.DataFrame) -> list[dict]:
    """The audit's unchanged prompt against this request on the same crossings (primary model): road_type agreement;
    the lane item only as a distribution (not measured)."""
    audit = table[(table["model"] == PRIMARY) & (table["wording"] == "audit") & (table["error"] == "")]
    here = table[(table["model"] == PRIMARY) & (table["wording"] == WORDING)].set_index("item_id")
    audit = audit[audit["item_id"].isin(here.index)].set_index("item_id")
    here = here.loc[audit.index]
    x, y = audit["road_type"].tolist(), here["road_type"].tolist()
    rows = [{"item": "road_type", "n": len(x), "agreement": keep(float(np.mean(np.array(x) == np.array(y))), 3)
             if x else float("nan"), "kappa": keep(kappa(x, y), 3) if x else float("nan"), "coding": NOTE}]
    for name, frame in (("audit prompt", audit), ("this request", here)):
        counts = frame["number_of_lanes"].value_counts()
        rows.append({"item": f"number_of_lanes distribution, {name}", "n": len(frame),
                     "distribution": "; ".join(f"{k} {v}" for k, v in sorted(counts.items())),
                     "coding": f"{NOTE}; {LANES_NOTE}"})
    return rows


def lane_distributions(codes: pd.DataFrame) -> list[dict]:
    """Lane items of the request, shares only: they are not measured (both models answer "2" for almost everyone)."""
    rows = []
    for item in ("lanes_crossed", "number_of_lanes"):
        for group in INCOME + ["all"]:
            g = codes if group == "all" else codes[codes["wb_income_group"] == group]
            for value, h in g.groupby(item):
                rows.append({"item": item, "income_group": group, "value": value, "n": len(h),
                             "weighted_share": keep(h["weight"].sum() / g["weight"].sum(), 4),
                             "coding": f"{NOTE}; {LANES_NOTE}"})
    return rows


def truthy(value: str) -> bool:
    return str(value).strip().lower() in ("true", "1", "yes")


def share(values: list[bool]) -> float:
    return keep(float(np.mean(values)), 3) if values else float("nan")


def jaad_test(table: pd.DataFrame, jaad_items: Path) -> list[dict]:
    """The rule of the development half, on the test half: street videos, people who cross."""
    labels = pd.read_csv(jaad_items, dtype=str, keep_default_na=False)
    labels = labels[labels["half"] == "test"]
    rows = []
    for model in (PRIMARY, SECOND):
        t = table[(table["model"] == model) & (table["wording"] == WORDING)]
        t = t.merge(labels, on="item_id", suffixes=("", "_jaad"))
        street = t[t["road_type_jaad"] == "street"].reset_index(drop=True)
        pj = (street["intersection"].map(jaad_junction).tolist(), street["junction"].map(model_junction).tolist())
        pl = (street["num_lanes"].map(jaad_lanes).tolist(), street["lanes_crossed"].map(model_lanes).tolist())
        draws = np.random.Generator(np.random.PCG64(JAAD_SEED)).integers(0, len(street), (DRAWS, len(street)))
        kj_b = [kappa([pj[0][i] for i in d], [pj[1][i] for i in d]) for d in draws]
        kl_b = [kappa([pl[0][i] for i in d], [pl[1][i] for i in d]) for d in draws]
        kj, kl = kappa(*pj), kappa(*pl)
        park = t[t["road_type_jaad"].isin(["parking_lot", "garage"])]
        zebra_true = (t["designated"] == "D").tolist()
        zebra_pred = t["zebra_crossing_visible"].map(truthy).tolist()
        rows.append({"model": model, "wording": WORDING, "n_street": len(street),
                     "kappa_junction": keep(kj, 3), "junction_low": keep(percentile(kj_b)[0], 3),
                     "junction_high": keep(percentile(kj_b)[1], 3), "kappa_lanes": keep(kl, 3),
                     "lanes_low": keep(percentile(kl_b)[0], 3), "lanes_high": keep(percentile(kl_b)[1], 3),
                     "kappa_mean": keep((kj + kl) / 2, 3),
                     "junction_sensitivity": share([p == "at_junction" for j, p in zip(*pj)
                                                    if j == "at_junction"]),
                     "jaad_yes_given_at_junction": share([j == "at_junction" for j, p in zip(*pj)
                                                          if p == "at_junction"]),
                     "junction_specificity": share([p == "between_junctions" for j, p in zip(*pj)
                                                    if j == "between_junctions"]),
                     "n_jaad_yes": sum(j == "at_junction" for j in pj[0]),
                     "n_jaad_no": sum(j == "between_junctions" for j in pj[0]),
                     "n_park": len(park), "sens_not_a_road": keep(float((park["crossed"] == "not_a_road").mean()), 3)
                     if len(park) else float("nan"),
                     "spec_not_a_road": keep(float((street["crossed"] != "not_a_road").mean()), 3),
                     "kappa_zebra_designated": keep(kappa(zebra_true, zebra_pred), 3), "coding": NOTE})
    return rows


# ---------------------------------------------------------------- figure

def figure(cts: dict[str, pd.DataFrame], out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    colours = dict(zip(INCOME, ["#D55E00", "#E69F00", "#56B4E9", "#0072B2"]))  # Okabe-Ito
    titles = {"at_junction": "Share at a junction (crossings on a road)",
              "not_a_road": "Share not on a road (car park, yard, square)"}
    fig, axes = plt.subplots(1, 2, figsize=(180 / 25.4, 80 / 25.4))
    html = make_subplots(rows=1, cols=2, subplot_titles=[titles[k] for k in cts])
    for k, (name, ct) in enumerate(cts.items()):
        ax = axes[k]
        for group in INCOME:
            g = ct[ct["wb_income_group"] == group]
            ax.scatter(100 * g["provision"], 100 * g["share"], s=g["n"] * 1.2, color=colours[group], alpha=0.75,
                       edgecolor="white", linewidth=0.4, label=group)
            html.add_trace(go.Scatter(x=100 * g["provision"], y=100 * g["share"], mode="markers", name=group,
                                      legendgroup=group, showlegend=k == 0, text=g["country"],
                                      customdata=np.column_stack([g["n"], g["events"]]),
                                      hovertemplate="%{text}<br>provision %{x:.1f}%<br>share %{y:.1f}%"
                                                    "<br>%{customdata[1]} of %{customdata[0]}<extra></extra>",
                                      marker=dict(size=np.sqrt(g["n"]) * 2.2, color=colours[group], opacity=0.75,
                                                  line=dict(color="white", width=0.5))), row=1, col=k + 1)
        ax.set_title(titles[name], fontsize=8)
        ax.set_xlabel("Audited street windows with a crossing facility (%)", fontsize=7)
        ax.set_ylabel("Share of sampled unmarked crossings (%)", fontsize=7)
        ax.tick_params(labelsize=7)
        ax.spines[["top", "right"]].set_visible(False)
        html.update_xaxes(title_text="Audited street windows with a crossing facility (%)", row=1, col=k + 1)
        html.update_yaxes(title_text="Share of sampled unmarked crossings (%)", row=1, col=k + 1)
    legend = axes[0].legend(fontsize=6, frameon=False)
    for handle in legend.legend_handles:
        handle.set_sizes([20])
    fig.suptitle(f"Countries; point size = sampled crossings; {NOTE}", fontsize=7)
    fig.tight_layout()
    save_matplotlib(fig, out / "where_country_shares.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    html.update_layout(title=f"Where unmarked crossings happen, by country ({NOTE})", template="simple_white",
                       font=dict(family="Arial, sans-serif", size=11))
    html.write_html(out / "where_country_shares.html", include_plotlyjs=True)


# ---------------------------------------------------------------- main

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--answers", type=Path, required=True)
    parser.add_argument("--items", type=Path, default=D / "main_sample_items.csv")
    parser.add_argument("--sample", type=Path, default=D / "sample.csv")
    parser.add_argument("--countries", type=Path, default=ROOT / "work/countries/A1_countries_qwen.csv")
    parser.add_argument("--countries-second", type=Path,
                        default=ROOT / "work/countries/A1_countries_gemma.csv")
    parser.add_argument("--jaad", type=Path, default=D / "jaad/jaad_items.csv")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=DRAWS)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--full-precision-dir", type=Path,
                        help="also write the tables the manuscript reads, unrounded, into this "
                             "folder (the results root's full_precision/, not copied into docs/)")
    args = parser.parse_args()
    out, full = args.output_dir, args.full_precision_dir
    out.mkdir(parents=True, exist_ok=True)

    table = load(args.answers, args.items, args.sample)
    valid = table["error"] == ""
    sample = table[valid & table["item_id"].str.startswith("s") & (table["wording"] == WORDING)].reset_index(drop=True)
    prov, prov2 = provision(args.countries), provision(args.countries_second)
    result = {"coding": NOTE, "wording": WORDING, "seed": args.seed, "draws": args.draws,
              "provision_file": str(args.countries.relative_to(ROOT)) if args.countries.is_relative_to(ROOT)
              else str(args.countries),
              "provision": "share of audited street windows with a crossing facility (1 - none / windows), "
                           "standardised over the countries of each outcome",
              "n_items": {m: int((sample["model"] == m).sum()) for m in (PRIMARY, SECOND)}}

    primary = sample[sample["model"] == PRIMARY].reset_index(drop=True)
    sets = {name: add_x(f.reset_index(drop=True), prov) for name, f in outcomes(primary).items()}
    tests, cts, income_rows = [], {}, []
    for name, frame in sets.items():
        draws = cluster_draws(frame, args.draws, args.seed)
        ct = country_table(frame, prov)
        cts[name] = ct
        ct.assign(coding=NOTE).to_csv(out / f"country_{name}.csv", index=False)
        for xname in ("provision_z", "income_score"):
            row = {"outcome": name, "x": xname, **test_x(frame, xname, draws), **country_checks(ct, xname)}
            tests.append(row)
        income_rows += [{"outcome": name, **r} for r in shares_by_income(frame, draws)]
        result.setdefault("provision_scale", {})[name] = {"mean": float(frame["provision_mean"].iloc[0]),
                                                          "sd": float(frame["provision_sd"].iloc[0])}
    for xname in ("provision_z", "income_score"):
        rows = [r for r in tests if r["x"] == xname]
        for r, p in zip(rows, holm([r["p_wald"] for r in rows])):
            r["p_holm"] = p
    for r in tests:
        r["coding"] = NOTE
    pd.DataFrame(tests).to_csv(out / "tests.csv", index=False)
    pd.DataFrame(income_rows).to_csv(out / "shares_by_income.csv", index=False)
    write_rows(full, "tests.csv", tests)
    write_rows(full, "shares_by_income.csv", income_rows)
    result["tests"], result["shares_by_income"] = tests, income_rows

    sens = []
    second = sample[sample["model"] == SECOND].reset_index(drop=True)
    for label, codes, pv, logit in (("second coder", second, prov, False), ("provision from the second audit",
                                                                            primary, prov2, False),
                                    ("logit provision", primary, prov, True)):
        for name, f in outcomes(codes).items():
            frame = add_x(f.reset_index(drop=True), pv, logit)
            fit = fit_mixed(frame["y"], frame["provision_z"], frame["country"])
            sens.append({"sensitivity": label, "outcome": name, "n": fit["n"], "countries": fit["groups"],
                         "odds_ratio": keep(float(np.exp(fit["b1"])), 3),
                         "wald_low": keep(float(np.exp(fit["b1"] - 1.96 * fit["se_b1"])), 3),
                         "wald_high": keep(float(np.exp(fit["b1"] + 1.96 * fit["se_b1"])), 3), "p_wald": fit["p"],
                         "coding": NOTE})
    pd.DataFrame(sens).to_csv(out / "sensitivity.csv", index=False)
    write_rows(full, "sensitivity.csv", sens)
    result["sensitivity"] = sens

    result["agreement"] = agreement(sample, args.draws, args.seed)
    pd.DataFrame(result["agreement"]).to_csv(out / "agreement.csv", index=False)
    write_rows(full, "agreement.csv", result["agreement"])
    result["cannot_tell_by_income"] = cannot_tell(primary, "wb_income_group")
    pd.DataFrame(result["cannot_tell_by_income"]).to_csv(out / "cannot_tell_by_income.csv", index=False)
    pd.DataFrame(cannot_tell(primary, "country")).to_csv(out / "cannot_tell_by_country.csv", index=False)
    result["road_type_by_income"] = road_types(primary)
    pd.DataFrame(result["road_type_by_income"]).to_csv(out / "road_type_by_income.csv", index=False)
    result["between_prompts"] = between_prompts(table[table["item_id"].str.startswith("s")])
    pd.DataFrame(result["between_prompts"]).to_csv(out / "between_prompts.csv", index=False)
    result["lanes_not_measured"] = lane_distributions(primary)
    pd.DataFrame(result["lanes_not_measured"]).to_csv(out / "lanes_distribution_not_measured.csv", index=False)
    result["jaad_test"] = jaad_test(table[table["item_id"].str.startswith("jaad")], args.jaad)
    pd.DataFrame(result["jaad_test"]).to_csv(out / "jaad_test.csv", index=False)
    write_rows(full, "jaad_test.csv", result["jaad_test"])
    figure(cts, out)
    (out / "where_analysis.json").write_text(json.dumps(result, indent=1, default=float), encoding="utf-8")
    for r in tests:
        print(f"{r['outcome']:<12} {r['x']:<13} n {r['n']:>5} countries {r['countries']:>2} OR {r['odds_ratio']} "
              f"({r['or_low']} to {r['or_high']}) P {r['p_wald']:.3g} Holm {r['p_holm']:.3g}")
    print(f"written to {out} ({NOTE})")


if __name__ == "__main__":
    main()
