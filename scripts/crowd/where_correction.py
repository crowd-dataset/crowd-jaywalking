"""EXPLORATORY sensitivity analysis: the main country-level results with crossings not on a road taken out.

A model-coded sample of unmarked crossings (scripts/crowd/where_sample.py, spike/where_prompt.py; MODEL-CODED, NOT
HAND-CHECKED) gives, per country, the share f_c of sampled crossings that the coding model says are not on a road (a
car park, yard, square). Each country's unmarked count U_c is multiplied by 1 - f_c; a country without a coded
crossing keeps its count; marked crossings M_c are not coded and stay as they are (so the correction is one-sided).
Then the main estimators (scripts/crowd/primary_analysis.py, imported, not copied) are applied unchanged:
- composition slope: quasi-binomial regression of u = U / (U + M) on the Haldane logit of the audited share without
  a facility (qb_fit, slope_rows; logit s only, all countries; and with log GDP, urban share, road deaths);
- percentage points of u per 10 points of s (wls_fit, pp_row; the same two specifications);
- preference: pooled psi over countries (reml: REML, Hartung-Knapp), psi with the Haldane terms of the country
  tables, its variance the country table's segment-bootstrap variance of log psi (kept; see below).
Both audit models (provision and psi from the Qwen and the Gemma audit); f_c from the primary coding model (Qwen) and,
as the sensitivity, from the second (Gemma).

Uncertainty: the sampling error of f_c is carried by a bootstrap over the sampled crossings (within each country,
the country's coded crossings drawn with replacement; DRAWS draws, PCG64 seed SEED); the estimate is recomputed in
each draw. The reported "combined" interval adds the bootstrap variance to the estimator's own interval on the
estimator's scale (log psi; beta; points): half-width sqrt(h_estimator^2 + (1.96 sd_boot)^2).

Not corrected: the comparison between localities within a country (the sample has a few crossings per locality);
marked crossings (not coded); the variance of log psi from the segment bootstrap, which is kept for the scaled
counts; stage-1 and stage-2 errors other than the place of the crossing.

    uv run --no-project -p 3.12 --with 'pandas>=3' --with statsmodels --with scipy python \
        scripts/crowd/where_correction.py --answers ANSWERS --output-dir OUT
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from primary_analysis import (AUDITS, Z95, country_specs, logit_h, pp_row, qb_fit, reml,  # noqa: E402
                              slope_rows, wls_fit)

ROOT = Path(__file__).resolve().parents[2]
CODERS = {"qwen3.8-27b": "primary coding model", "gemma4-31b": "second coding model"}
LABEL = "EXPLORATORY; model-coded, not hand-checked"
SEED, DRAWS = 20261210, 2000
SPECS = ("logit s only (all countries)", "with log GDP, urban share, road deaths")
DEFINITE = ("car_road", "side_road", "not_a_road")


def off_road(answers: pd.DataFrame, items: pd.DataFrame, sample: pd.DataFrame, coder: str) -> pd.DataFrame:
    """One row per coded crossing with a definite `crossed`: country, y (1 = not on a road)."""
    a = answers[(answers["model"] == coder) & (answers["wording"] == "plain") & (answers["error"] == "")
                & answers["item_id"].str.startswith("s") & answers["crossed"].isin(DEFINITE)]
    a = a.merge(items[["item_id", "crossing_id"]], on="item_id").merge(sample[["crossing_id", "country"]],
                                                                       on="crossing_id")
    return pd.DataFrame({"country": a["country"].to_numpy(), "y": (a["crossed"] == "not_a_road").astype(float)})


def corrected(t: pd.DataFrame, f: dict[str, float]) -> pd.DataFrame:
    """Country table with U multiplied by 1 - f_c (countries without f keep U); u, psi and judged recomputed."""
    keep = t.country.map(lambda c: 1 - f.get(c, 0.0)).astype(float)
    unmarked = t.unmarked * keep
    psi = ((t.marked + 0.5) / (unmarked + 0.5)) / ((t.windows - t.none + 0.5) / (t.none + 0.5))
    return t.assign(unmarked=unmarked, judged=unmarked + t.marked, u=unmarked / (unmarked + t.marked), psi=psi)


def estimates(t: pd.DataFrame) -> dict[str, tuple[float, float, float]]:
    """The main estimators on one country table: name -> (estimate, low, high)."""
    out = {}
    specs = country_specs(t)
    for spec in SPECS:
        d, zform = specs[spec]
        rhs = "x" if zform == "1" else f"x + {zform}"
        r = slope_rows(qb_fit(d, f"u ~ {rhs}"), "x", "country", "", "", spec, len(d))[0]
        out[f"beta: {spec}"] = (r["estimate"], r["low"], r["high"])
        r = pp_row(wls_fit(d, "u ~ s" if zform == "1" else f"u ~ s + {zform}"), "s", "country", "", "", spec, len(d))
        out[f"points per 10 points: {spec}"] = (r["estimate"], r["low"], r["high"])
    m = reml(np.log(t.psi.to_numpy()), t.log_psi_var.to_numpy())
    out["pooled psi (log scale)"] = (m["mu"], m["low"], m["high"])
    return out


def country_shares(rows: pd.DataFrame) -> dict[str, np.ndarray]:
    return {c: g["y"].to_numpy() for c, g in rows.groupby("country")}


def bootstrap(t: pd.DataFrame, shares: dict[str, np.ndarray], draws: int, seed: int) -> dict[str, np.ndarray]:
    rng = np.random.Generator(np.random.PCG64(seed))
    values: dict[str, list[float]] = {}
    for _ in range(draws):
        f = {c: float(y[rng.integers(0, len(y), len(y))].mean()) for c, y in shares.items()}
        for name, (est, _, _) in estimates(corrected(t, f)).items():
            values.setdefault(name, []).append(est)
    return {k: np.asarray(v) for k, v in values.items()}


def combine(estimate: float, low: float, high: float, boot: np.ndarray) -> tuple[float, float, float]:
    half = math.sqrt(((high - low) / 2) ** 2 + (Z95 * float(np.std(boot))) ** 2)
    return estimate - half, estimate + half, float(np.std(boot))


def load_tables(pattern: str) -> dict[str, pd.DataFrame]:
    tables = {}
    for audit in AUDITS:
        t = pd.read_csv(pattern.format(audit=audit))
        t["u"] = t.unmarked / t.judged
        t["x"] = logit_h(t.none, t.windows)
        tables[audit] = t
    return tables


def run(tables: dict[str, pd.DataFrame], rows_by_coder: dict[str, pd.DataFrame], draws: int, seed: int) -> list:
    out = []
    for audit, t in tables.items():
        base = estimates(t)
        for coder, rows in rows_by_coder.items():
            shares = country_shares(rows)
            f = {c: float(y.mean()) for c, y in shares.items()}
            point = estimates(corrected(t, f))
            boot = bootstrap(t, shares, draws, seed)
            for name, (est, low, high) in point.items():
                c_low, c_high, sd = combine(est, low, high, boot[name])
                b_est, b_low, b_high = base[name]
                scale = math.exp if name.startswith("pooled psi") else (lambda v: v)
                out.append({"audit_model": audit, "f_from": CODERS[coder], "estimate_of": name.replace(
                    " (log scale)", ""), "countries": len(t), "countries_corrected": int(t.country.isin(f).sum()),
                    "uncorrected": scale(b_est), "uncorrected_low": scale(b_low), "uncorrected_high": scale(b_high),
                    "corrected": scale(est), "corrected_low_estimator": scale(low),
                    "corrected_high_estimator": scale(high),
                    "corrected_low_combined": scale(c_low), "corrected_high_combined": scale(c_high),
                    "bootstrap_sd": sd, "draws": draws, "label": LABEL})
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    res = ROOT / "work"
    parser.add_argument("--answers", type=Path, required=True)
    parser.add_argument("--items", type=Path, default=res / "where_sample/main_sample_items.csv")
    parser.add_argument("--sample", type=Path, default=res / "where_sample/sample.csv")
    parser.add_argument("--countries", default=str(res / "countries/A1_countries_{audit}.csv"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=DRAWS)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    answers = pd.read_csv(args.answers, dtype=str, keep_default_na=False)
    items = pd.read_csv(args.items, dtype=str, keep_default_na=False)
    from exclusions import where_sample
    sample = where_sample(pd.read_csv(args.sample, dtype=str, keep_default_na=False))  # final unmarked crossings
    rows_by_coder = {c: off_road(answers, items, sample, c) for c in CODERS}
    rows = run(load_tables(args.countries), rows_by_coder, args.draws, args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output_dir / "correction.csv", index=False)
    shares = pd.concat([r.groupby("country")["y"].agg(["size", "mean"]).rename(
        columns={"size": "n", "mean": "f_not_on_road"}).assign(coder=CODERS[c]) for c, r in rows_by_coder.items()])
    shares.assign(label=LABEL).to_csv(args.output_dir / "correction_country_shares.csv")
    (args.output_dir / "correction.json").write_text(json.dumps({"label": LABEL, "seed": args.seed,
                                                                 "draws": args.draws, "rows": rows}, indent=1))
    for r in rows:
        print(f"{r['audit_model']:<5} f:{r['f_from']:<21} {r['estimate_of']:<52} {r['uncorrected']:.3f} "
              f"({r['uncorrected_low']:.3f}-{r['uncorrected_high']:.3f}) -> {r['corrected']:.3f} "
              f"(combined {r['corrected_low_combined']:.3f}-{r['corrected_high_combined']:.3f})")
    print(LABEL)


if __name__ == "__main__":
    main()
