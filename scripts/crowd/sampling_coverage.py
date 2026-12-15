"""What the footage covers: coverage, road-mix standardisation, rank intervals, footage year.

  K1 coverage per country: hours, segments, localities, share of hours in the largest locality, effective number
     of localities (1 / sum of squared hour shares), channels (uploaders) and the largest channel's share of hours,
     upload years of the counted footage (median, range, weighted by hours), and the population of the sampled
     localities as a share of the country's urban population (rough: mapping.csv population_locality summed over
     the distinct localities with footage, divided by population_country x urban share of country_controls.csv;
     overlapping metropolitan and city figures are not de-duplicated, so values above 1 are possible).
  K2 road-mix standardisation: each audited segment takes the stratum most of its audit windows are in (motorway;
     urban, 4+ lanes; urban, narrower; other non-motorway). Country values (unmarked share u, audited share s, rate
     per hour, psi) are recomputed on the audited segments with each stratum weighted to the pooled stratum mix of
     all countries' windows (direct standardisation; a stratum absent in a country is dropped and the weights of
     the rest renormalised). Spearman between raw (same audited segments) and standardised values; countries that
     move by more than ten ranks. Both audit models.
  K3 rank intervals: 95% bootstrap intervals (2,000 resamples of each country's segments, seed 0) of each
     country's rank for the unmarked rate per hour and the unmarked share (rank 1 = highest). Audit-independent.
  K4 footage year: the median upload year added to the country negative binomial (s; s + log GDP, urban share,
     road deaths) and to the city GEE (cities with >= 9 windows); street ratio per 10 points with and without it.
  K5 package versions of the environment used for the locality analyses (written as requirements file).

    uv run --no-project -p 3.12 --with 'pandas>=3' --with statsmodels --with scipy --with numpyro --with jax \
        --with matplotlib --with plotly --with kaleido --with openpyxl --with pdfplumber --with pyreadstat \
        --with requests python scripts/crowd/sampling_coverage.py --output-dir work/localities
  (the extra packages only so that K5 records the versions the country, locality and facility-type analyses used)
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))

from channelling import MODELS, SEED, country_info, load_segments, load_windows, psi, unit_table  # noqa: E402
from street_robustness import CONTROLS, gee, nb  # noqa: E402

STRATA = ["motorway", "urban_wide", "urban_narrow", "other"]


def video_id(key: pd.Series) -> pd.Series:
    return key.str.extract(r"^crowd_(.+)_s\d+_e\d+$")[0]


def mapping_videos(mapping: Path) -> pd.DataFrame:
    """One row per (video, locality): upload year and channel."""
    m = pd.read_csv(mapping, usecols=["country", "locality", "videos", "upload_date", "channel"])
    rows = []
    for r in m.itertuples():
        vids = str(r.videos).strip("[]").split(",")
        dates = str(r.upload_date).strip("[]").split(",")
        chans = str(r.channel).strip("[]").split(",")
        for i, v in enumerate(vids):
            year = int(dates[i][-4:]) if i < len(dates) and dates[i][-4:].isdigit() else np.nan
            rows.append({"country": r.country, "video_id": v.strip(), "year": year,
                         "channel": chans[i].strip() if i < len(chans) else np.nan})
    return pd.DataFrame(rows).drop_duplicates(["country", "video_id"])


def weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    order = np.argsort(values)
    v, w = values[order], weights[order]
    c = np.cumsum(w) / w.sum()
    return float(v[np.searchsorted(c, 0.5)])


def k1(segments: pd.DataFrame, videos: pd.DataFrame, mapping: Path, info: pd.DataFrame) -> pd.DataFrame:
    s = segments.copy()
    s["video_id"] = video_id(s.video_key)
    s = s.merge(videos, on=["country", "video_id"], how="left")
    pop = pd.read_csv(mapping, usecols=["id", "country", "locality", "state", "population_locality",
                                        "population_country"])
    rows = []
    for country, g in s.groupby("country"):
        loc_hours = g.groupby("locality").hours.sum()
        share = loc_hours / loc_hours.sum()
        ch = g.groupby("channel").hours.sum()
        y = g.dropna(subset=["year"])
        p = pop[(pop.country == country) & pop.locality.isin(loc_hours.index)].drop_duplicates(
            ["locality", "state"])
        urban = info.set_index("country").urban_pct.get(country, np.nan) / 100
        country_pop = pop[pop.country == country].population_country.max()
        rows.append({"country": country, "hours": g.hours.sum(), "segments": len(g), "localities": len(loc_hours),
                     "largest_locality": share.idxmax(), "largest_locality_share": share.max(),
                     "effective_localities": 1 / (share ** 2).sum(),
                     "channels": int(g.channel.nunique()), "largest_channel_share": ch.max() / ch.sum(),
                     "effective_channels": 1 / ((ch / ch.sum()) ** 2).sum(),
                     "year_median": weighted_median(y.year.to_numpy(), y.hours.to_numpy()) if len(y) else np.nan,
                     "year_min": y.year.min(), "year_max": y.year.max(),
                     "hours_with_year_share": y.hours.sum() / g.hours.sum(),
                     "sampled_population": p.population_locality.sum(),
                     "sampled_share_of_urban_population": p.population_locality.sum() / (country_pop * urban)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- K2

def stratum(w: pd.DataFrame) -> pd.Series:
    return np.select([w.motorway, w.urban & w.wide_road, w.urban], STRATA[:3], STRATA[3])


def k2(segments: pd.DataFrame, windows: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    w = windows.copy()
    w["stratum"] = stratum(w)
    pooled = w.groupby("country").stratum.value_counts(normalize=True).unstack(fill_value=0).mean()
    seg_stratum = w.groupby("video_key").stratum.agg(lambda x: x.value_counts().index[0])
    a = w.groupby("video_key").agg(n=("clip_id", "size"), none=("no_facility", "sum"))
    s = segments.set_index("video_key").join(a, how="inner")
    s["stratum"] = seg_stratum
    rows = []
    for country, g in s.groupby("country"):
        by = g.groupby("stratum").agg(h=("hours", "sum"), j=("jaywalking", "sum"), c=("compliant", "sum"),
                                      n=("n", "sum"), none=("none", "sum"))
        wt = pooled.reindex(by.index)
        wt = wt / wt.sum()
        j, c, h, n, none = (by[x].sum() for x in ("j", "c", "h", "n", "none"))
        rate_j, rate_c = (wt * by.j / by.h).sum(), (wt * by.c / by.h).sum()
        s_std = (wt * by.none / by.n).sum()
        rows.append({"country": country, "audited_segments": len(g), "strata_present": len(by),
                     "u_raw": j / (j + c) if j + c else np.nan, "s_raw": none / n, "rate_raw": j / h,
                     "psi_raw": psi(c, j, n - none, none),
                     "u_std": rate_j / (rate_j + rate_c) if rate_j + rate_c else np.nan, "s_std": s_std,
                     "rate_std": rate_j,
                     # psi from standardised per-hour crossings and standardised window shares (per 100 windows)
                     "psi_std": psi(100 * rate_c * h / len(g), 100 * rate_j * h / len(g), 100 * (1 - s_std),
                                    100 * s_std),
                     **{f"mix_{k}": float((g.stratum == k).mean()) for k in STRATA}})
    t = pd.DataFrame(rows)
    out = {"pooled_mix": pooled.round(4).to_dict(), "countries": len(t),
           "countries_missing_a_stratum": int((t.strata_present < len(STRATA)).sum())}
    for v in ("u", "s", "rate", "psi"):
        raw, std = t[f"{v}_raw"], t[f"{v}_std"]
        rho, p = stats.spearmanr(raw, std, nan_policy="omit")
        r_raw, r_std = raw.rank(ascending=False), std.rank(ascending=False)
        t[f"{v}_rank_raw"], t[f"{v}_rank_std"] = r_raw, r_std
        moved = t[(r_raw - r_std).abs() > 10]
        out[v] = {"spearman_raw_std": round(float(rho), 4), "p": float(f"{p:.3g}"),
                  "max_rank_change": int((r_raw - r_std).abs().max()),
                  "moved_more_than_10_ranks": [{"country": r.country, "rank_raw": int(getattr(r, f"{v}_rank_raw")),
                                                "rank_std": int(getattr(r, f"{v}_rank_std"))}
                                               for r in moved.itertuples()]}
    return out, t


# ---------------------------------------------------------------- K3

def k3(segments: pd.DataFrame, boot: int = 2000) -> tuple[dict, pd.DataFrame]:
    rng = np.random.default_rng(SEED)
    countries = sorted(segments.country.unique())
    rate = np.empty((boot, len(countries)))
    share = np.empty((boot, len(countries)))
    for i, c in enumerate(countries):
        x = segments[segments.country == c][["jaywalking", "compliant", "hours"]].to_numpy(float)
        w = rng.multinomial(len(x), np.full(len(x), 1 / len(x)), size=boot)
        tot = w @ x
        rate[:, i] = tot[:, 0] / tot[:, 2]
        with np.errstate(invalid="ignore"):
            share[:, i] = tot[:, 0] / (tot[:, 0] + tot[:, 1])
    t = segments.groupby("country").agg(j=("jaywalking", "sum"), c=("compliant", "sum"), h=("hours", "sum"))
    t["rate"], t["share"] = t.j / t.h, t.j / (t.j + t.c)
    out = {}
    for name, m in (("rate", rate), ("share", share)):
        ranks = pd.DataFrame(m, columns=countries).rank(axis=1, ascending=False, method="average").to_numpy()
        t[f"{name}_rank"] = t[name].rank(ascending=False)
        t[f"{name}_rank_low"] = np.percentile(ranks, 2.5, axis=0)
        t[f"{name}_rank_high"] = np.percentile(ranks, 97.5, axis=0)
        width = t[f"{name}_rank_high"] - t[f"{name}_rank_low"]
        out[name] = {"median_interval_width": float(width.median()), "max_width": float(width.max()),
                     "widest": t[width == width.max()].index.tolist(),
                     "top5_interval": {k: [float(t.loc[k, f"{name}_rank_low"]), float(t.loc[k, f"{name}_rank_high"])]
                                       for k in t[name].sort_values(ascending=False).index[:5]},
                     "countries_with_interval_wider_than_10": int((width > 10).sum())}
    return out, t.reset_index()


# ---------------------------------------------------------------- K4

def k4(segments, windows, info, years: pd.Series, city_years: pd.Series) -> dict:
    t = unit_table(segments, windows, ["country"]).merge(info, on="country", how="left")
    t["year"] = t.country.map(years)
    tc = t.dropna(subset=["log_gdp", "urban_pct", "traffic_mortality"])
    c = unit_table(segments, windows, ["country", "locality"])
    c = c[c.windows >= 9].copy()
    c["year"] = [city_years.get((a, b), np.nan) for a, b in zip(c.country, c.locality)]
    c = c.dropna(subset=["year"])
    out = {"country_plain": nb("unmarked ~ s", t)[1], "country_plain_year": nb("unmarked ~ s + year", t)[1],
           "country_year_term_per_year": per_year(nb("unmarked ~ s + year", t)[0]),
           "country_controls": nb(f"unmarked ~ s + {CONTROLS}", tc)[1],
           "country_controls_year": nb(f"unmarked ~ s + {CONTROLS} + year", tc)[1],
           "city_gee": gee("unmarked ~ s", c), "city_gee_year": gee("unmarked ~ s + year", c),
           "city_year_term_per_year": per_year(smf.gee("unmarked ~ s + year", "country", c,
                                                       family=sm.families.NegativeBinomial(alpha=1.0),
                                                       cov_struct=sm.cov_struct.Exchangeable(),
                                                       exposure=c.hours).fit()),
           "spearman_year_s_countries": round(float(stats.spearmanr(t.year, t.s)[0]), 3),
           "spearman_year_rate_countries": round(float(stats.spearmanr(t.year, t.rate)[0]), 3),
           "cities": len(c)}
    return out


def per_year(fit) -> dict:
    lo, hi = fit.conf_int().loc["year"]
    return {"ratio_per_year": round(math.exp(fit.params["year"]), 4),
            "ci95": [round(math.exp(lo), 4), round(math.exp(hi), 4)], "p": float(f"{fit.pvalues['year']:.4g}")}


def k5(out_dir: Path) -> None:
    names = ["numpy", "pandas", "scipy", "statsmodels", "patsy", "numpyro", "jax", "jaxlib", "matplotlib", "plotly",
             "kaleido", "openpyxl", "pdfplumber", "pyreadstat", "requests"]
    lines = [f"# python {platform.python_version()} ({platform.platform()}); environment of the locality analyses, "
             "resolved by uv run --no-project -p 3.12 --with ... on 2026-12-07"]
    for n in names:
        try:
            lines.append(f"{n}=={importlib.metadata.version(n)}")
        except importlib.metadata.PackageNotFoundError:
            lines.append(f"# {n} not installed in this environment")
    (out_dir / "requirements_2C.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--windows", type=Path, default=Path("results/audit_windows.csv"))
    parser.add_argument("--summaries", nargs="+", type=Path,
                        default=sorted(Path("paper_data/stats").glob("summary_*.json")))
    parser.add_argument("--mapping", type=Path, default=Path("mapping.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("work/localities"))
    args = parser.parse_args()
    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    segments = load_segments(args.summaries)
    info = country_info()
    videos = mapping_videos(args.mapping)
    report = {}

    cov = k1(segments, videos, args.mapping, info)
    cov.round(4).to_csv(out_dir / "K1_coverage.csv", index=False)
    seg_year = segments.assign(video_id=video_id(segments.video_key))
    seg_year = seg_year.merge(videos, on=["country", "video_id"], how="left")
    year_share = float(seg_year.dropna(subset=["year"]).hours.sum() / seg_year.hours.sum())
    report["K1"] = {"countries": len(cov), "hours_with_upload_year_share": round(year_share, 4),
                    "single_locality_majority_countries": int((cov.largest_locality_share > 0.5).sum()),
                    "median_largest_locality_share": round(float(cov.largest_locality_share.median()), 3),
                    "median_effective_localities": round(float(cov.effective_localities.median()), 2),
                    "median_largest_channel_share": round(float(cov.largest_channel_share.median()), 3),
                    "countries_largest_channel_over_half": int((cov.largest_channel_share > 0.5).sum()),
                    "year_median_range": [float(cov.year_median.min()), float(cov.year_median.max())],
                    "median_sampled_share_of_urban_population": round(
                        float(cov.sampled_share_of_urban_population.median()), 3)}
    k3_out, ranks = k3(segments)
    ranks.round(4).to_csv(out_dir / "K3_rank_intervals.csv", index=False)
    report["K3"] = k3_out
    years = cov.set_index("country").year_median
    cy = seg_year.dropna(subset=["year"]).groupby(["country", "locality"]).apply(
        lambda g: weighted_median(g.year.to_numpy(), g.hours.to_numpy()), include_groups=False)
    for model in MODELS:
        windows = load_windows(args.windows, model)
        k2_out, std = k2(segments, windows)
        std.round(5).to_csv(out_dir / f"K2_standardised_{model}.csv", index=False)
        report.setdefault("K2", {})[model] = k2_out
        report.setdefault("K4", {})[model] = k4(segments, windows, info, years, cy)
        print(model, "done", flush=True)
    k5(out_dir)
    (out_dir / "K_sampling.json").write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    print(json.dumps(report["K1"], indent=1))


if __name__ == "__main__":
    main()
