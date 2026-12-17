"""Two further forms of label error, beside forms A to D of primary_followup.py and map_label_error.py.

  E  false unmarked labels: of a unit's U unmarked labels a share g_n are not unmarked crossings at all (no crossing
     of the carriageway) and a share g_m are crossings at a facility:
         U' = U (1 - g_n - g_m),  M' = M + g_m U,  T' = U' + M'.
       E_constant      g_n and g_m the same everywhere (g_n 0 to 0.25 by 0.05, g_m 0 to 0.10 by 0.02);
       E_where_missing g_i = g0 s_i / mean(s), all of it g_n (more false labels where facilities are missing);
       E_where_common  g_i = g0 (1 - s_i) / mean(1 - s), all of it g_n (more where facilities are common);
     g0 0.05 to 0.30 by 0.05; every share clipped to [0, 0.95].
  F  error in the audit's "no facility" label, with Se = P(model none | none) and Sp = P(model facility |
     facility): s' = (s - (1 - Sp)) / (Se + Sp - 1).
     Se and Sp in 1, 0.95, 0.90, 0.85, 0.80 (all 25 pairs); they may be given per unit (tercile_rates: rates per
     third of the units by the audited facility share 1 - s); the run here uses one pair for all units.
     Points per 10 points (linear in s): s' is NOT clipped (apply_form_f_linear); it may lie outside 0 to 1, and the
     slope on s' is the slope on s times (Se + Sp - 1), with the same test.
     Beta (logit s) and the pooled preference: a unit-wise corrected share cannot go on a logit scale once it
     reaches 0 or 1. The grid keeps them from the clipped count k' = (k - (1 - Sp) w) / (Se + Sp - 1) in [0, w]
     (logit from k', Haldane), with the number of clipped units, marked "unit-wise, saturated units, not an estimate
     under form F" and left out of the tipping points. The estimate of a slope on the share under F comes from the
     multilevel model with the audit's misclassification (locality_multilevel.py, rates=; label_error_form_f_model.py).

Estimates (those of forms A to D, same functions): primary_followup.estimates and pooled_psi (pooled preference;
countries without and with controls: beta of logit u on logit s and percentage points of u per 10 points of s;
localities within country), per audit model; map_label_error.slope for the map-based slopes (localities within
countries without and with log population, countries without and with log GDP). Form F changes s only; the
map-based slopes have the map measure as their regressor and use s only through forms B and D, so form F leaves them
unchanged by construction (recorded in the summary, not fitted). Under F the percentage points are per 10 points of
the corrected (unclipped) share.

Tipping point, as for forms A to D: the first grid value, moving away from no error, at which the 95% interval
includes the benchmark (beta: 1 and 0; points: 0; pooled preference: 1; map slopes: 0; under F points only).
E_constant along g_n for each g_m and along g_m for each g_n; F along Se for each Sp and along Sp for each Se.

    uv run --no-project -p 3.12 --with 'pandas>=3' --with statsmodels --with scipy --with matplotlib --with plotly \
        --with kaleido python scripts/crowd/label_error_extra_forms.py --part primary --output-dir OUT \
        --countries C --localities L
    ... --part map --output-dir OUT --osm O --localities L --country-table T --mapping mapping.csv
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from primary_analysis import AUDITS, locality_sample, logit_h  # noqa: E402

G_N = np.round(np.arange(0.0, 0.251, 0.05), 2)
G_M = np.round(np.arange(0.0, 0.101, 0.02), 2)
G_0 = np.round(np.arange(0.0, 0.301, 0.05), 2)  # 0 included: the uncorrected start of each line
RATES = (1.0, 0.95, 0.90, 0.85, 0.80)
CAP = 0.95
E_FORMS = ("E_constant", "E_where_missing", "E_where_common")
PP = ("pp", "pp_low", "pp_high", "pp_p")
SATURATED = "unit-wise, saturated units, not an estimate under form F"


# ---------------------------------------------------------------- the corrections

def apply_form_e(d: pd.DataFrame, form: str, p: float, second: float = 0.0) -> tuple[pd.DataFrame, int]:
    """Form E. p = g_n (E_constant) or g0; second = g_m (E_constant only). Returns the table and units clipped."""
    U, M = d.unmarked.to_numpy(float), d.marked.to_numpy(float)
    s = d.s.to_numpy(float)
    if form == "E_constant":
        gn, gm = np.full(len(d), float(p)), np.full(len(d), float(second))
    elif form == "E_where_missing":
        gn, gm = p * s / s.mean(), np.zeros(len(d))
    elif form == "E_where_common":
        gn, gm = p * (1 - s) / (1 - s).mean(), np.zeros(len(d))
    else:
        raise ValueError(form)
    clipped = int(((gn < 0) | (gn > CAP) | (gm < 0) | (gm > CAP) | (gn + gm > CAP)).sum())
    gn, gm = np.clip(gn, 0, CAP), np.clip(gm, 0, CAP)
    gm = np.minimum(gm, CAP - gn)
    new_u = U * (1 - gn - gm)
    new_m = M + gm * U
    total = new_u + new_m
    return d.assign(unmarked=new_u, marked=new_m, judged=total, u=new_u / total), clipped


def apply_form_f(d: pd.DataFrame, se, sp, count: str = "none") -> tuple[pd.DataFrame, int]:
    """Form F. se, sp: one value or one per row. count: the column of windows without a facility ('none' for
    countries, 'k' for localities). Returns the table (count, s and x corrected) and the units clipped."""
    n = len(d)
    se = np.broadcast_to(np.asarray(se, float), (n,))
    sp = np.broadcast_to(np.asarray(sp, float), (n,))
    denominator = se + sp - 1
    if (denominator <= 0).any():
        raise ValueError("Se + Sp must exceed 1")
    k, w, s = d[count].to_numpy(float), d.windows.to_numpy(float), d.s.to_numpy(float)
    new_k = (k - (1 - sp) * w) / denominator
    new_s = (s - (1 - sp)) / denominator
    clipped = int(((new_k < 0) | (new_k > w)).sum())
    new_k, new_s = np.clip(new_k, 0, w), np.clip(new_s, 0, 1)
    return d.assign(**{count: new_k, "s": new_s, "x": logit_h(new_k, w)}), clipped


def apply_form_f_linear(d: pd.DataFrame, se, sp) -> pd.DataFrame:
    """Form F on the share alone, without clipping (for scales linear in s): s' = (s - (1 - Sp)) / (Se + Sp - 1)
    may lie outside 0 to 1. A slope on s' is the slope on s times (Se + Sp - 1), with the same test."""
    se, sp = np.asarray(se, float), np.asarray(sp, float)
    if np.any(se + sp - 1 <= 0):
        raise ValueError("Se + Sp must exceed 1")
    return d.assign(s=(d.s.to_numpy(float) - (1 - sp)) / (se + sp - 1))


def tercile_rates(d: pd.DataFrame, rates: dict) -> tuple[np.ndarray, np.ndarray]:
    """Se and Sp per unit from rates per third of the units by the audited facility share 1 - s:
    rates = {"low": (Se, Sp), "middle": (Se, Sp), "high": (Se, Sp)}."""
    share = (1 - d.s).rank(method="first")
    third = pd.qcut(share, 3, labels=["low", "middle", "high"]).astype(str).to_numpy()
    se = np.array([rates[t][0] for t in third], float)
    sp = np.array([rates[t][1] for t in third], float)
    return se, sp


def e_points():
    """(form, parameter, second) of form E's grid."""
    for gm in G_M:
        for gn in G_N:
            yield "E_constant", float(gn), float(gm)
    for form in E_FORMS[1:]:
        for g0 in G_0:
            yield form, float(g0), np.nan


def f_points():
    for sp in RATES:
        for se in RATES:
            yield "F", se, sp


# ---------------------------------------------------------------- primary estimates

def primary_tables(args) -> tuple[dict, dict]:
    tables, locs = {}, {}
    for audit in AUDITS:
        t = pd.read_csv(args.countries.format(audit=audit))
        t["u"] = t.unmarked / t.judged
        t["x"] = logit_h(t.none, t.windows)
        tables[audit] = t
        locs[audit] = pd.read_csv(args.localities.format(audit=audit))
    return tables, locs


def primary_grid(tables: dict, locs: dict) -> pd.DataFrame:
    from primary_followup import estimates, pooled_psi
    out = []
    for audit, t in tables.items():
        targets = {"country_plain": t, "country_controls": t.dropna(subset=["log_gdp", "urban_pct",
                                                                            "traffic_mortality"]),
                   "within": locality_sample(locs[audit], 1)}
        for form, p, second in [*e_points(), *f_points()]:
            for kind, d in targets.items():
                if form == "F":
                    dd, clipped = apply_form_f(d, p, second, "k" if kind == "within" else "none")
                else:
                    dd, clipped = apply_form_e(d, form, p, second)
                r = {"audit_model": audit, "form": form, "parameter": p, "second": second, "target": kind,
                     "n": len(dd), "clipped": clipped}
                try:
                    r.update(estimates(dd, kind))
                except Exception as error:  # noqa: BLE001
                    r["error"] = str(error)
                if kind == "country_plain":
                    r.update(pooled_psi(dd))
                if form == "F":  # points: the unclipped linear correction; beta and psi stay unit-wise (saturated)
                    try:
                        e = estimates(apply_form_f_linear(d, p, second), kind)
                        r.update({k: e[k] for k in PP})
                    except Exception as error:  # noqa: BLE001
                        r["error"] = str(error)
                    r["beta_psi_status"] = SATURATED
                out.append(r)
    return pd.DataFrame(out)


def first_hit(g: pd.DataFrame, mask: pd.Series):
    hit = g[mask]
    return float(hit.parameter.iloc[0]) if len(hit) else "not reached"


def lines(res: pd.DataFrame, keys: list[str]):
    """Per line of a grid: (key, rows ordered from no error outwards, the parameter that varies)."""
    for key, g in res.groupby(keys + ["form", "second"], dropna=False):
        form = key[len(keys)]
        g = g.sort_values("parameter", ascending=(form != "F"))
        yield key, g, "parameter"
    for key, g in res[res.form.isin(["E_constant", "F"])].groupby(keys + ["form", "parameter"]):
        form = key[len(keys)]
        g = g.sort_values("second", ascending=(form != "F")).assign(parameter=lambda x: x.second)
        yield (*key[:-1], f"along second at parameter {key[-1]}"), g, "second"


def primary_tipping(res: pd.DataFrame) -> dict:
    tips = {}
    for key, g, along in lines(res, ["audit_model", "target"]):
        audit, kind, form, fixed = key
        label = fixed if along == "second" else f"second {fixed}"
        tip = {"varies": "parameter" if along == "parameter" else "second",
               "beta_ci_includes_1": first_hit(g, (g.beta_low <= 1) & (g.beta_high >= 1)),
               "beta_ci_includes_0": first_hit(g, g.beta_low <= 0),
               "pp_ci_includes_0": first_hit(g, g.pp_low <= 0),
               "psi_ci_includes_1": first_hit(g, g.psi_low <= 1) if kind == "country_plain" else None,
               "beta_range": [float(g.beta.min()), float(g.beta.max())],
               "pp_range": [float(g.pp.min()), float(g.pp.max())],
               "psi_range": [float(g.psi.min()), float(g.psi.max())] if kind == "country_plain" else None}
        if form == "F":  # beta and psi under F are unit-wise with saturated units: no tipping points from them
            tip.update(beta_ci_includes_1=None, beta_ci_includes_0=None, psi_ci_includes_1=None,
                       beta_psi_status=SATURATED, pp_note="unclipped linear correction, per 10 points of s'")
        tips[f"{audit}|{form}|{label}|{kind}"] = tip
    return tips


# ---------------------------------------------------------------- map-based slopes

def map_grid(tables: dict, fits: dict) -> pd.DataFrame:
    from map_label_error import TARGETS, slope, table_for
    rows = []
    for target in TARGETS:
        for form, p, second in e_points():
            audits = AUDITS if (form != "E_constant" or target.startswith("countries")) else ("any",)
            for audit in audits:
                d0 = table_for(tables, fits, target, "qwen" if audit == "any" else audit)
                d, clipped = apply_form_e(d0, form, p, second)
                r = {"target": target, "audit_model": audit, "form": form, "parameter": p, "second": second,
                     "n": len(d), "clipped": clipped}
                try:
                    r.update(slope(d, target))
                except Exception as error:  # noqa: BLE001
                    r["error"] = str(error)
                rows.append(r)
    return pd.DataFrame(rows)


def map_tipping(res: pd.DataFrame) -> dict:
    out = {}
    for key, g, along in lines(res, ["target", "audit_model"]):
        target, audit, form, fixed = key
        label = fixed if along == "second" else f"second {fixed}"
        out[f"{target}|{audit}|{form}|{label}"] = {
            "interval_includes_0_at": first_hit(g, g.high >= 0), "slope_at_start": float(g.slope.iloc[0]),
            "slope_range": [float(g.slope.min()), float(g.slope.max())]}
    return out


# ---------------------------------------------------------------- figures

ROWS = (("country_controls", "beta", "β, countries\nwith controls"),
        ("within", "beta", "β, localities\nwithin country"),
        ("country_controls", "pp", "points per 10\npoints, countries"),
        ("within", "pp", "points per 10\npoints, within"),
        ("country_plain", "psi", "pooled\npreference ψ"))
COLOURS = {"qwen": "#000000", "gemma": "#888888", "any": "#000000"}


def panel(ax, fh, g, x, est, colour, ls, row, col, name):
    import plotly.graph_objects as go
    g = g.sort_values(x)
    ax.plot(g[x], g[est], color=colour, ls=ls, lw=0.9, label=name)
    ax.fill_between(g[x], g[est + "_low"], g[est + "_high"], color=colour, alpha=0.10, lw=0)
    fh.add_trace(go.Scatter(x=g[x], y=g[est], mode="lines", name=name, showlegend=False,
                            line=dict(color=colour, dash="solid" if ls == "-" else "dash")), row=row, col=col)


def reference_lines(ax, est):
    ax.axhline(0, color="#555555", lw=0.6, ls=":")
    if est in ("beta", "psi"):
        ax.axhline(1, color="#555555", lw=0.6, ls=":")


def figure_e(primary: pd.DataFrame, mapped: pd.DataFrame | None, out: Path) -> None:
    import primary_figures as pf
    plt, make_subplots = pf.plt, pf.make_subplots
    rows = list(ROWS) + ([("within", "slope", "map slope,\nwithin countries"),
                          ("countries", "slope", "map slope,\nbetween countries")] if mapped is not None else [])
    titles = ("E: constant, g_n (lines: g_m 0, 0.04, 0.10)", "E: where facilities are missing, g0",
              "E: where facilities are common, g0")
    fig, axes = plt.subplots(len(rows), 3, figsize=(180 * pf.MM, 30 * len(rows) * pf.MM), constrained_layout=True,
                             sharex="col", squeeze=False)
    fh = make_subplots(rows=len(rows), cols=3, subplot_titles=[t if r == 0 else "" for r in range(len(rows))
                                                               for t in titles])
    for c, form in enumerate(E_FORMS):
        for r, (target, est, ylabel) in enumerate(rows):
            ax = axes[r, c]
            source = primary if est != "slope" else mapped
            g = source[(source.form == form) & (source.target == target)]
            seconds = [0.0, 0.04, 0.1] if form == "E_constant" else [np.nan]
            for audit, h in g.groupby("audit_model"):
                for second, ls in zip(seconds, ("-", "--", ":")):
                    k = h[h.second.isna()] if np.isnan(second) else h[np.isclose(h.second, second)]
                    name = {"any": "no audit involved"}.get(audit, audit.capitalize()) if ls == "-" else None
                    if est == "slope":
                        panel_map(ax, fh, k, COLOURS[audit], ls, r + 1, c + 1, name)
                    else:
                        panel(ax, fh, k, "parameter", est, COLOURS[audit], ls, r + 1, c + 1, name)
            reference_lines(ax, est)
            if r == 0:
                ax.set_title(titles[c], loc="left", fontsize=7)
            if r == len(rows) - 1:
                ax.set_xlabel("g_n" if form == "E_constant" else "g0")
            if c == 0:
                ax.set_ylabel(ylabel)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    if mapped is not None:
        h2, l2 = axes[-1, 0].get_legend_handles_labels()
        extra = [(h, x) for h, x in zip(h2, l2) if x not in labels]
        handles, labels = handles + [h for h, _ in extra], labels + [x for _, x in extra]
    handles += [plt.Line2D([], [], color="#000000", lw=0.9, ls=x) for x in ("-", "--", ":")]
    labels += ["g_m 0 (and forms where missing or common)", "g_m 0.04", "g_m 0.10"]
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False)
    fh.update_layout(width=1300, height=260 * len(rows))
    pf.save(fig, fh, out, "label_error_form_e")


def panel_map(ax, fh, g, colour, ls, row, col, name):
    import plotly.graph_objects as go
    g = g.sort_values("parameter")
    ax.plot(g.parameter, g.slope, color=colour, ls=ls, lw=0.9, label=name)
    ax.fill_between(g.parameter, g.low, g.high, color=colour, alpha=0.10, lw=0)
    fh.add_trace(go.Scatter(x=g.parameter, y=g.slope, mode="lines", name=name, showlegend=False,
                            line=dict(color=colour, dash="solid" if ls == "-" else "dash")), row=row, col=col)


def figure_f(primary: pd.DataFrame, out: Path) -> None:
    import plotly.graph_objects as go
    import primary_figures as pf
    plt, make_subplots = pf.plt, pf.make_subplots
    fig, axes = plt.subplots(len(ROWS), 2, figsize=(150 * pf.MM, 32 * len(ROWS) * pf.MM), constrained_layout=True,
                             sharex=True, squeeze=False)
    titles = [f"F: audit model {a.capitalize()}; lines: Sp" for a in AUDITS]
    fh = make_subplots(rows=len(ROWS), cols=2, subplot_titles=[t if r == 0 else "" for r in range(len(ROWS))
                                                               for t in titles])
    shades = dict(zip(RATES, ("#000000", "#333333", "#666666", "#999999", "#bbbbbb")))
    styles = dict(zip(RATES, ("-", "--", "-.", ":", (0, (1, 2)))))
    for c, audit in enumerate(AUDITS):
        for r, (target, est, ylabel) in enumerate(ROWS):
            ax = axes[r, c]
            g = primary[(primary.form == "F") & (primary.target == target) & (primary.audit_model == audit)]
            for sp in RATES:
                k = g[np.isclose(g.second, sp)].sort_values("parameter")
                ax.plot(k.parameter, k[est], color=shades[sp], ls=styles[sp], lw=0.9, label=f"Sp {sp:g}")
                if sp == 1.0 and est == "pp":
                    ax.fill_between(k.parameter, k[est + "_low"], k[est + "_high"], color="#000000", alpha=0.10,
                                    lw=0)
                fh.add_trace(go.Scatter(x=k.parameter, y=k[est], mode="lines", name=f"{audit} Sp {sp:g}",
                                        showlegend=False, line=dict(color=shades[sp])), row=r + 1, col=c + 1)
            reference_lines(ax, est)
            if est != "pp":
                right = est == "beta"
                ax.text(0.98 if right else 0.02, 0.96, "unit-wise, saturated units:\nnot an estimate under form F",
                        transform=ax.transAxes, fontsize=6, va="top", ha="right" if right else "left",
                        style="italic", color="#555555")
            ax.set_xlim(1.0, 0.8)
            if r == 0:
                ax.set_title(titles[c], loc="left", fontsize=7)
            if r == len(ROWS) - 1:
                ax.set_xlabel("Se, P(model none | none)")
            if c == 0:
                ax.set_ylabel(ylabel + ("\n(s' unclipped)" if est == "pp" else ""))
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=5, frameon=False,
               title="band: 95% interval at Sp 1 (points only)")
    fh.update_layout(width=1000, height=260 * len(ROWS))
    pf.save(fig, fh, out, "label_error_form_f")


# ---------------------------------------------------------------- main

def settings() -> dict:
    return {"g_n": G_N.tolist(), "g_m": G_M.tolist(), "g0": G_0.tolist(), "Se_Sp": list(RATES), "cap": CAP}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    res = Path("work")
    parser.add_argument("--part", choices=["primary", "map"], required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--countries", default=str(res / "countries/A1_countries_{audit}.csv"))
    parser.add_argument("--localities", default=None,
                        help="primary: J_localities_primary_{audit}.csv; map: J_localities_primary_qwen.csv")
    parser.add_argument("--osm", type=Path, default=res / "map/D_osm_locality_measures.csv")
    parser.add_argument("--country-table", default=str(res / "map/D_countries_{audit}.csv"))
    parser.add_argument("--mapping", type=Path, default=Path("mapping.csv"))
    args = parser.parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    warnings.simplefilter("ignore")
    if args.part == "primary":
        args.localities = args.localities or str(res / "localities/J_localities_primary_{audit}.csv")
        tables, locs = primary_tables(args)
        grid = primary_grid(tables, locs)
        grid.to_csv(out / "label_forms_e_f_grid.csv", index=False, float_format="%.6g")
        summary = {"settings": settings(), "tipping": primary_tipping(grid),
                   "errors": int(grid["error"].notna().sum()) if "error" in grid else 0}
        (out / "label_forms_e_f_tipping.json").write_text(json.dumps(summary, indent=1, default=str))
        figure_f(grid, out)
        mapped_path = out / "map_label_error_e_grid.csv"
        figure_e(grid, pd.read_csv(mapped_path) if mapped_path.exists() else None, out)
    else:
        from map_label_error import data
        args.localities = Path(args.localities or res / "localities/J_localities_primary_qwen.csv")
        tables, fits = data(args)
        grid = map_grid(tables, fits)
        grid.to_csv(out / "map_label_error_e_grid.csv", index=False, float_format="%.6g")
        summary = {"settings": settings(), "tipping": map_tipping(grid),
                   "form_F": "not fitted: the map-based slopes have the map measure as regressor and do not use s "
                             "(only forms B and D use it), so the correction of s leaves them unchanged",
                   "errors": int(grid["error"].notna().sum()) if "error" in grid else 0}
        (out / "map_label_error_e.json").write_text(json.dumps(summary, indent=1, default=str))
    print(args.part, "done", len(grid), "rows", flush=True)


if __name__ == "__main__":
    main()
