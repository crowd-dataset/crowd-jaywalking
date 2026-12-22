"""Country and locality tables of u and s rebuilt from single crossings and audit windows, with weights, and the three
main estimates on them; shared by the robustness checks on what u and s count (camera_robustness.py,
definition_alignment.py).

Rows: the data package's judged crossings (crossings.csv: JAYWALKING unmarked, COMPLIANT at a marking, rows whose
segment counts match the run summary) and audit windows (audit_windows.csv with audit_<model>.csv). Unweighted, the
counts equal the country tables of channelling.py and the locality tables of locality_multilevel.py (checked by the
callers). Each crossing and window can carry a weight (0 drops it) and its own facility flag.

Estimates, as in primary_analysis.py:
  country slope    quasi-binomial logit u on logit s, all countries (weights U + M, Pearson scale, HC0 errors);
                   also with log GDP, urban share and road deaths (the countries that have them); P against 0 and 1;
  within country   the same between localities with country fixed effects, errors clustered by country (audited
                   localities with a judged crossing, countries with >= 2 of them; countries without information
                   left out as in country_effects.py);
  pooled psi       random-effects meta-analysis of log psi over countries (REML, Hartung-Knapp), Woolf variances
                   (the reported pooled psi uses segment-bootstrap variances; each variant is compared with the
                   baseline computed the same way here).
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from exclusions import read_windows  # noqa: E402
from primary_analysis import (CONTROLS, locality_models, locality_sample, logit_h, qb_fit, reml,  # noqa: E402
                              slope_rows)

AUDITS = ("qwen", "gemma")


def load_crossings(release: Path) -> pd.DataFrame:
    """Judged crossings with country, locality, unmarked (1/0) and the basis of an at-a-marking label."""
    c = pd.read_csv(release / "crossings.csv", low_memory=False)
    c = c[c.jaywalking_label.isin(["JAYWALKING", "COMPLIANT"]) & c.segment_counts_match_summary].copy()
    seg = pd.read_csv(release / "segments.csv")[["video_key", "country", "locality"]]
    c = c.drop(columns=["country"]).merge(seg, on="video_key", how="left")
    c["unmarked"] = (c.jaywalking_label == "JAYWALKING").astype(int)
    reason = c.decision_reason.fillna("")
    marking = (c.unmarked == 0) & ((c.marked_crosswalk == "YES") | reason.str.contains("marked crosswalk"))
    light = (c.unmarked == 0) & ~marking & reason.str.contains("traffic light")
    basis = np.where(light, "light_only", "unstated")
    c["basis"] = np.where(c.unmarked == 1, "none", np.where(marking, "marking", basis))
    return c.reset_index(drop=True)


def load_windows(release: Path, audit: str) -> pd.DataFrame:
    w = read_windows(release / "audit_windows.csv")
    a = pd.read_csv(release / f"audit_{audit}.csv")
    w = w.merge(a, on="clip_id", how="inner")
    w["none"] = (w["crossing.crossing_facility"] == "none").astype(int)
    return w.reset_index(drop=True)


def tables(cross: pd.DataFrame, windows: pd.DataFrame, keys: list[str], cw: str | None = None,
           ww: str | None = None, cu: str = "unmarked", wn: str = "none") -> pd.DataFrame:
    """Per unit (keys): unmarked, marked, judged, windows, none (k), u, s, x; cw/ww name weight columns, cu/wn the
    columns that flag an unmarked crossing and a window without a facility."""
    c = cross.assign(_w=cross[cw] if cw else 1.0)
    c = c.assign(_u=c._w * c[cu], _m=c._w * (1 - c[cu]))
    w = windows.assign(_w=windows[ww] if ww else 1.0)
    w = w.assign(_k=w._w * w[wn])
    t = c.groupby(keys)[["_u", "_m"]].sum().join(w.groupby(keys)[["_w", "_k"]].sum(), how="outer").fillna(0)
    t = t.rename(columns={"_u": "unmarked", "_m": "marked", "_w": "windows", "_k": "none"}).reset_index()
    t["judged"] = t.unmarked + t.marked
    t["k"] = t["none"]
    return t


def controls_of(country_table: str | Path) -> pd.DataFrame:
    """The national controls of the main model from a country table (channelling.py)."""
    return pd.read_csv(country_table)[["country", *CONTROLS.split(" + ")]]


def country_slope(t: pd.DataFrame, controls: pd.DataFrame | None = None) -> dict:
    """Slope of logit u on logit s between countries, alone or with the controls (countries that have them)."""
    d = t[(t.judged > 0) & (t.windows > 0)].copy()
    d["u"], d["x"] = d.unmarked / d.judged, logit_h(d["none"], d.windows)
    formula = "u ~ x"
    if controls is not None:
        d = d.merge(controls, on="country").dropna(subset=CONTROLS.split(" + "))
        formula = f"u ~ x + {CONTROLS}"
    r = slope_rows(qb_fit(d, formula), "x", "country", "", "composition_slope", "", len(d))[0]
    return {"n": r["n"], "estimate": r["estimate"], "low": r["low"], "high": r["high"], "p": r["p"],
            "p_vs_1": r["p_vs_1"]}


def within_slope(loc: pd.DataFrame) -> dict:
    d = locality_sample(loc, 1)
    r = locality_models(d, "", "")[0]
    return {"n": r["n"], "countries": r["countries"], "estimate": r["estimate"], "low": r["low"], "high": r["high"],
            "p": r["p"], "p_vs_1": r["p_vs_1"]}


def pooled_psi(t: pd.DataFrame) -> dict:
    d = t[(t.judged > 0) & (t.windows > 0)]
    m, u, n, k = d.marked, d.unmarked, d.windows, d["none"]
    y = np.log(((m + 0.5) / (u + 0.5)) / ((n - k + 0.5) / (k + 0.5))).to_numpy()
    v = (1 / (m + 0.5) + 1 / (u + 0.5) + 1 / (n - k + 0.5) + 1 / (k + 0.5)).to_numpy()
    r = reml(y, v)
    return {"n": r["k"], "estimate": math.exp(r["mu"]), "low": math.exp(r["low"]), "high": math.exp(r["high"]),
            "p": r["p"]}


def estimates(cross: pd.DataFrame, windows: pd.DataFrame, controls: pd.DataFrame | None = None, **kw) -> dict:
    """The estimates for one variant (kw passed to tables); with controls also the country slope with them."""
    ct = tables(cross, windows, ["country"], **kw)
    lt = tables(cross, windows, ["country", "locality"], **kw)
    out = {"country_slope": country_slope(ct)}
    if controls is not None:
        out["country_slope_with_controls"] = country_slope(ct, controls)
    return {**out, "within_country_slope": within_slope(lt), "pooled_psi": pooled_psi(ct)}


def check_counts(t: pd.DataFrame, reference: pd.DataFrame, keys: list[str], columns: dict) -> int:
    """Units whose counts differ from a reference table ({own column: reference column}); 0 when they agree."""
    ref = reference[keys + list(columns.values())].rename(columns={v: f"ref_{v}" for v in columns.values()})
    m = t[keys + list(columns)].merge(ref, on=keys, how="inner")
    bad = np.zeros(len(m), bool)
    for own, r in columns.items():
        bad |= ~np.isclose(m[own].to_numpy(float), m[f"ref_{r}"].fillna(0).to_numpy(float))
    return int(bad.sum()) + abs(len(reference) - len(m))


def flat(variant: str, audit: str, est: dict, **extra) -> list[dict]:
    """One row per estimate."""
    return [{"variant": variant, "audit_model": audit, "estimate_of": name, **extra, **e} for name, e in est.items()]
