"""The main estimates corrected for unequal recall of the crossing step for unmarked and marked crossings.

Planned robustness analysis. On JAAD the crossing step finds a smaller share of the crossers who cross without a
marking or light (r_u) than of those who cross at one (r_m). If the same recalls hold in the CROWD footage, the
judged counts of a unit are thinned by these recalls and the unmarked share u = U / (U + M) is corrected to

    u_corr = (U / r_u) / (U / r_u + M / r_m) = U / (U + rho M),   rho = r_u / r_m.

Only the recall ratio rho matters. The corrected counts keep the unit's number of judged crossings T as its weight
(unmarked = T u_corr, marked = T (1 - u_corr)), as the label-error forms do (primary_followup.apply_form).
With one rho for all units logit u_corr = logit u - log rho: the corrected shares are a constant shift on the logit
scale, and the pooled preference psi is multiplied by rho.

  recall       r_u and r_m from the stored JAAD evaluation (crowd_city_stage1/summary.json; r_m from all crossers
               minus those without a marking or light), Wilson intervals and a test of r_u = r_m (Fisher exact)
  corrected    the estimates of primary_followup.estimates (between countries without and with controls; localities
               within countries: slope of logit u on logit s and percentage points of u per 10 points of s) and the
               pooled preference psi, at the JAAD point ratio and with the recall uncertainty propagated: Jeffreys
               beta draws of r_u and r_m, a refit per draw, and for each draw one normal draw around the estimate
               with its standard error; the 2.5th and 97.5th percentiles of these draws give the interval, the
               two-sided P is 2 min(P(< 0), P(> 0)) (for psi on the log scale, against psi = 1)
  grid         rho from 0.5 to 1.5 by 0.05 (Wald intervals of each fit)
  gradient     exploratory: rho varies with the unit's share of streets without a facility s, linearly from one
               end of the range of s to the other, (0.5 to 1.0) and (1.0 to 0.5)

Both audit models. Seed recorded in the output. Association only.

    uv run --no-project -p 3.12 --with 'pandas>=3' --with statsmodels --with scipy \
        python scripts/crowd/recall_correction.py --output-dir work/recall_correction
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))

from primary_analysis import AUDITS, Z95, locality_sample, logit_h  # noqa: E402
from primary_followup import estimates, pooled_psi  # noqa: E402

SEED = 20261221
RATIOS = np.round(np.arange(0.5, 1.501, 0.05), 2)
GRADIENTS = ((0.5, 1.0), (1.0, 0.5))
TARGETS = ("country_plain", "country_controls", "within")
CONTROL_COLUMNS = ["log_gdp", "urban_pct", "traffic_mortality"]


# ---------------------------------------------------------------- pure helpers (tested)

def wilson(k: int, n: int) -> tuple[float, float, float]:
    p = k / n
    centre = (p + Z95 ** 2 / (2 * n)) / (1 + Z95 ** 2 / n)
    half = Z95 * math.sqrt(p * (1 - p) / n + Z95 ** 2 / (4 * n ** 2)) / (1 + Z95 ** 2 / n)
    return p, centre - half, centre + half


def correct(d: pd.DataFrame, rho) -> pd.DataFrame:
    """u_corr = U / (U + rho M) per unit (rho one value or one per row); the judged total T is kept."""
    U, M, T = d.unmarked.to_numpy(float), d.marked.to_numpy(float), d.judged.to_numpy(float)
    rho = np.broadcast_to(np.asarray(rho, float), U.shape)
    u = U / (U + rho * M)
    return d.assign(unmarked=T * u, marked=T * (1 - u), u=u)


def gradient_ratio(s: np.ndarray, start: float, end: float) -> np.ndarray:
    """rho from start at the smallest s to end at the largest, linear in s."""
    s = np.asarray(s, float)
    span = s.max() - s.min()
    return start + (end - start) * (s - s.min()) / span if span > 0 else np.full(len(s), (start + end) / 2)


def mixture(points: np.ndarray, errors: np.ndarray, rng: np.random.Generator, null: float = 0.0) -> dict:
    """Interval and P from one normal draw per recall draw around its estimate."""
    z = points + errors * rng.standard_normal(len(points))
    below, above = float(np.mean(z < null)), float(np.mean(z > null))
    p = max(2 * min(below, above), 1 / len(z))
    return {"estimate": float(np.median(points)), "low": float(np.quantile(z, 0.025)),
            "high": float(np.quantile(z, 0.975)), "p": min(p, 1.0)}


# ---------------------------------------------------------------- data

def tables(countries: str, localities: str) -> dict:
    out = {}
    for audit in AUDITS:
        t = pd.read_csv(countries.format(audit=audit))
        t["u"] = t.unmarked / t.judged
        t["x"] = logit_h(t.none, t.windows)
        out[audit] = {"country_plain": t, "country_controls": t.dropna(subset=CONTROL_COLUMNS),
                      "within": locality_sample(pd.read_csv(localities.format(audit=audit)), 1)}
    return out


def recall(jaad_file: Path) -> dict:
    """Recalls from the JAAD evaluation of the crossing step (not a run summary of the CROWD footage)."""
    r = json.loads(jaad_file.read_text())["road_crossing"]
    ku, nu = int(r["eligible_found"]), int(r["jaad_eligible"])
    km, nm = int(r["crossers_found"]) - ku, int(r["jaad_crossers"]) - nu
    pu, pm = wilson(ku, nu), wilson(km, nm)
    odds, p = stats.fisher_exact([[ku, nu - ku], [km, nm - km]])
    return {"found_unmarked": ku, "crossers_unmarked": nu, "found_marked": km, "crossers_marked": nm,
            "recall_unmarked": pu[0], "recall_unmarked_low": pu[1], "recall_unmarked_high": pu[2],
            "recall_marked": pm[0], "recall_marked_low": pm[1], "recall_marked_high": pm[2],
            "ratio": pu[0] / pm[0], "difference": pu[0] - pm[0], "odds_ratio": float(odds), "fisher_p": float(p)}


def fit(d: pd.DataFrame, target: str) -> dict:
    out = estimates(d, target)
    if target == "country_plain":
        out.update(pooled_psi(d))
    return out


# ---------------------------------------------------------------- parts

def grid(data: dict) -> pd.DataFrame:
    rows = []
    for audit, targets in data.items():
        for target, d in targets.items():
            specs = [("uncorrected", np.nan, np.nan, 1.0)] + [("ratio", float(r), float(r), float(r)) for r in RATIOS]
            specs += [("gradient", a, b, None) for a, b in GRADIENTS]
            for spec, start, end, rho in specs:
                r = gradient_ratio(d.s, start, end) if rho is None else rho
                key = f"{audit}|{target}|{spec}" + (f"|{start:.2f}" if spec == "ratio" else "")
                key += f"|{start:.1f}-{end:.1f}" if spec == "gradient" else ""
                rows.append({"key": key, "audit_model": audit, "target": target, "specification": spec,
                             "ratio_start": start, "ratio_end": end, "n": len(d), **fit(correct(d, r), target)})
    return pd.DataFrame(rows)


def propagated(data: dict, rec: dict, draws: int, seed: int) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    ru = rng.beta(rec["found_unmarked"] + 0.5, rec["crossers_unmarked"] - rec["found_unmarked"] + 0.5, draws)
    rm = rng.beta(rec["found_marked"] + 0.5, rec["crossers_marked"] - rec["found_marked"] + 0.5, draws)
    rho = ru / rm
    rows = []
    for audit, targets in data.items():
        for target, d in targets.items():
            got = [fit(correct(d, r), target) for r in rho]
            point = fit(correct(d, rec["ratio"]), target)
            base = fit(d, target)
            quantities = [("beta", 0.0), ("pp", 0.0)] + ([("log_psi", 0.0)] if target == "country_plain" else [])
            for q, null in quantities:
                if q == "log_psi":
                    pts = np.log([g["psi"] for g in got])
                    errs = np.array([(math.log(g["psi_high"]) - math.log(g["psi_low"])) / (2 * Z95) for g in got])
                else:
                    pts = np.array([g[q] for g in got])
                    errs = np.array([(g[f"{q}_high"] - g[f"{q}_low"]) / (2 * Z95) for g in got])
                m = mixture(pts, errs, rng, null)
                name = "psi" if q == "log_psi" else q
                tr = math.exp if q == "log_psi" else float
                rows.append({"key": f"{audit}|{target}|{name}", "audit_model": audit, "target": target,
                             "quantity": name, "n": len(d), "draws": draws, "seed": seed,
                             "uncorrected": base[name], "uncorrected_low": base[f"{name}_low"],
                             "uncorrected_high": base[f"{name}_high"],
                             "uncorrected_p": base[f"{name}_p"],
                             "at_jaad_ratio": point[name], "at_jaad_ratio_low": point[f"{name}_low"],
                             "at_jaad_ratio_high": point[f"{name}_high"],
                             "corrected": tr(m["estimate"]), "corrected_low": tr(m["low"]),
                             "corrected_high": tr(m["high"]), "corrected_p": m["p"]})
    return pd.DataFrame(rows), rho


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--countries", required=True, help="country table, {audit} for the audit model")
    parser.add_argument("--localities", required=True, help="locality table, {audit} for the audit model")
    parser.add_argument("--jaad-summary", type=Path, required=True, help="crowd_city_stage1/summary.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    rec = recall(args.jaad_summary)
    data = tables(args.countries, args.localities)
    g = grid(data)
    g.to_csv(args.output_dir / "recall_correction_grid.csv", index=False)
    prop, rho = propagated(data, rec, args.draws, args.seed)
    prop.to_csv(args.output_dir / "recall_correction.csv", index=False)
    rec.update({"ratio_draws_median": float(np.median(rho)), "ratio_draws_low": float(np.quantile(rho, 0.025)),
                "ratio_draws_high": float(np.quantile(rho, 0.975)), "draws": args.draws, "seed": args.seed,
                "source": str(args.jaad_summary)})
    (args.output_dir / "recall_correction.json").write_text(json.dumps(rec, indent=1))

    print("Recall of the crossing step on JAAD")
    print(f"  without a marking or light {rec['found_unmarked']}/{rec['crossers_unmarked']} = "
          f"{rec['recall_unmarked']:.3f} ({rec['recall_unmarked_low']:.3f}-{rec['recall_unmarked_high']:.3f})")
    print(f"  at a marking or light {rec['found_marked']}/{rec['crossers_marked']} = "
          f"{rec['recall_marked']:.3f} ({rec['recall_marked_low']:.3f}-{rec['recall_marked_high']:.3f})")
    print(f"  ratio {rec['ratio']:.3f} (draws {rec['ratio_draws_low']:.3f}-{rec['ratio_draws_high']:.3f}), "
          f"Fisher P {rec['fisher_p']:.3g}")
    for _, r in prop.iterrows():
        print(f"  {r.key}: uncorrected {r.uncorrected:.3f} ({r.uncorrected_low:.3f}-{r.uncorrected_high:.3f}); "
              f"corrected {r.corrected:.3f} ({r.corrected_low:.3f}-{r.corrected_high:.3f}) P {r.corrected_p:.3g}")
    for _, r in g[g.specification == "gradient"].iterrows():
        print(f"  {r.key}: beta {r.beta:.3f} ({r.beta_low:.3f}-{r.beta_high:.3f}), pp {r.pp:.3f}")


if __name__ == "__main__":
    main()
