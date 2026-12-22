"""OpenStreetMap crossing provision against the video audit on the filmed localities, and the city map slope where
the two agree.

The map measure is x = log((marked + signalised crossing nodes + 0.5) / km of road) in the 5 km circle around the
locality point (osm_provision_models.py); the audit measure is the logit of the share of audit windows with a
crossing facility, a = log((N - K + 0.5) / (K + 0.5)), per audit model. Windows carry no position (the videos have
no location track; only the locality point is known), so map and audit are matched by locality, not by road segment.

  between countries   Spearman of the country map measure (D_countries table) with the country audit share with a
                      facility; interval from 2,000 bootstrap resamples of countries (seed 0).
  within countries    localities with >= 9 audit windows in countries with >= 2 of them: Pearson and Spearman
                      correlation of x and a after removing each country's mean; interval from resampling countries.
  agreement           a locality "agrees" when x and a lie on the same side of their country's mean; the city map
                      slope (logit u on x, country fixed effects, quasi-binomial, errors clustered by country) on the
                      localities with >= 9 windows, on those that agree and on those that do not. The split uses the
                      audit, whose exposure s is itself related to u, so the subsets are descriptive (exploratory).

Planned robustness analysis (internal review, map measure); the agreement split is exploratory. Association only.

    uv run --no-project -p 3.12 --with 'pandas>=3' --with statsmodels --with scipy \\
        python scripts/crowd/map_audit_agreement.py --osm OSM --localities 'J_localities_primary_{audit}.csv' \\
        --country-table 'map/D_countries_{audit}.csv' --output-dir OUT
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))

from country_effects import fe_sample  # noqa: E402
from osm_provision_models import keep_multi, locality_table, qb, result, with_x  # noqa: E402

AUDITS = ("qwen", "gemma")
MIN_WINDOWS = 9
SEED, BOOT = 0, 2000


def demeaned(d: pd.DataFrame, column: str) -> pd.Series:
    return d[column] - d.groupby("country")[column].transform("mean")


def within_corr(d: pd.DataFrame) -> tuple[float, float]:
    x, a = demeaned(d, "xo"), demeaned(d, "audit_logit")
    return float(np.corrcoef(x, a)[0, 1]), float(stats.spearmanr(x, a)[0])


def boot_countries(d: pd.DataFrame, fn, boot: int = BOOT, seed: int = SEED) -> np.ndarray:
    rng = np.random.default_rng(seed)
    groups = [g for _, g in d.groupby("country")]
    out = []
    for _ in range(boot):
        pick = rng.integers(0, len(groups), len(groups))
        b = pd.concat([groups[i].assign(country=f"c{j}") for j, i in enumerate(pick)], ignore_index=True)
        try:
            out.append(fn(b))
        except (ValueError, FloatingPointError):
            continue
    return np.array(out, dtype=float)


def map_slope(d: pd.DataFrame) -> dict:
    kept, left = fe_sample(d)
    kept = keep_multi(kept)
    return {**result(qb(kept, "u ~ xo + C(country)", "judged", "country"), "xo", kept), "n_analysed": len(d),
            "countries_left_out": [x["country"] for x in left]}


def locality_part(osm: pd.DataFrame, localities: str, audit: str) -> tuple[dict, pd.DataFrame]:
    t = keep_multi(with_x(locality_table(osm, Path(localities.format(audit=audit)), {}, 5)))
    d = t[t.N >= MIN_WINDOWS].copy()
    d["audit_logit"] = np.log((d.N - d.k + 0.5) / (d.k + 0.5))
    d = keep_multi(d)
    r, rho = within_corr(d)
    draws = boot_countries(d, lambda b: within_corr(b)[0])
    rdraws = boot_countries(d, lambda b: within_corr(b)[1])
    d["agree"] = np.sign(demeaned(d, "xo")) == np.sign(demeaned(d, "audit_logit"))
    out = {"localities": len(d), "countries": int(d.country.nunique()),
           "within_pearson": r, "within_pearson_low": float(np.nanpercentile(draws, 2.5)),
           "within_pearson_high": float(np.nanpercentile(draws, 97.5)),
           "within_spearman": rho, "within_spearman_low": float(np.nanpercentile(rdraws, 2.5)),
           "within_spearman_high": float(np.nanpercentile(rdraws, 97.5)), "bootstrap_replicates": len(draws),
           "agree_share": float(d.agree.mean()),
           "slope_all_9_windows": map_slope(d), "slope_agree": map_slope(d[d.agree].copy()),
           "slope_disagree": map_slope(d[~d.agree].copy()),
           "slope_all_localities": map_slope(t)}
    return out, d


def country_part(table: str, audit: str) -> dict:
    c = pd.read_csv(table.format(audit=audit))
    xcol = "xo"
    c = c.dropna(subset=[xcol])
    fac = 1 - c["none"] / c["windows"]
    rho = float(stats.spearmanr(c[xcol], fac)[0])
    rng = np.random.default_rng(SEED)
    draws = []
    for _ in range(BOOT):
        i = rng.integers(0, len(c), len(c))
        draws.append(stats.spearmanr(c[xcol].to_numpy()[i], fac.to_numpy()[i])[0])
    return {"countries": len(c), "map_column": xcol, "spearman": rho, "low": float(np.nanpercentile(draws, 2.5)),
            "high": float(np.nanpercentile(draws, 97.5))}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--osm", type=Path, required=True)
    p.add_argument("--localities", required=True, help="locality table per audit model, with {audit}")
    p.add_argument("--country-table", required=True, help="country map table per audit model, with {audit}")
    p.add_argument("--output-dir", type=Path, required=True)
    args = p.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    osm = pd.read_csv(args.osm)
    out = {"settings": {"radius_km": 5, "min_windows": MIN_WINDOWS, "seed": SEED, "boot": BOOT,
                        "road_segment_matching": "not possible: audit windows have no position (no location track "
                                                 "in the videos); matched by locality"}}
    rows = []
    for audit in AUDITS:
        loc, d = locality_part(osm, args.localities, audit)
        out[audit] = {"between_countries": country_part(args.country_table, audit), "within_countries": loc}
        d[["country", "locality", "N", "k", "judged", "unmarked", "xo", "audit_logit", "agree"]].to_csv(
            args.output_dir / f"map_audit_localities_{audit}.csv", index=False)
        for name in ("slope_all_localities", "slope_all_9_windows", "slope_agree", "slope_disagree"):
            s = loc[name]
            rows.append({"audit_model": audit, "sample": name, "n": s["n"], "countries": s["countries"],
                         "slope": s["slope"], "low": s["low"], "high": s["high"], "p": s["p"]})
    pd.DataFrame(rows).to_csv(args.output_dir / "map_slopes_by_agreement.csv", index=False)
    (args.output_dir / "map_audit_agreement.json").write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
