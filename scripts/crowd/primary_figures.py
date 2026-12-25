"""Figures of the primary analysis (scripts/crowd/primary_analysis.py): png at 300 dpi and html with Plotly embedded.

  unmarked_share_against_streets     unmarked share u against the audited share without a facility s, 67 countries,
                         with the lines of crossing at random moments (u = s), of a constant preference at the pooled
                         psi and the quasi-binomial fit; one panel per audit model.
  crossing_shares_by_country         per country, the share of street windows with a crossing facility in view (1 - s)
                         beside the share of judged crossings made at one (1 - u), with 95% intervals; one panel per
                         audit model, countries ordered by the Qwen street share.
  crossing_choice_by_country         psi by country with 95% intervals, pooled estimate and 95% prediction interval.
  localities_share_against_streets   localities with >= 9 audit windows: logit u against logit s as deviations from
                         the country mean, with the pooled within-country slope.
  norms_institutions_law             odds ratio per SD of 16 measures of norms, institutions, law and enforcement,
                         with the equivalence band 0.8 to 1.25.
  label_error_constant_share         beta and the percentage-point slope against the share f of wrong "at a marking"
                         labels.

    uv run --no-project -p 3.12 --with 'pandas>=3' --with statsmodels --with scipy --with matplotlib --with plotly \
        python scripts/crowd/primary_figures.py --output-dir OUT
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
from plotly.subplots import make_subplots  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

from primary_analysis import AUDITS, logit_h, qb_fit  # noqa: E402
from figure_files import save_matplotlib  # noqa: E402

CONTINENTS = ["Africa", "Asia", "Europe", "North America", "Oceania", "South America"]
COLOURS = dict(zip(CONTINENTS, ["#E69F00", "#56B4E9", "#009E73", "#0072B2", "#CC79A7", "#D55E00"]))  # Okabe-Ito
AUDIT_COLOURS = {"qwen": "#0072B2", "gemma": "#D55E00"}  # Okabe-Ito blue and vermillion
MEASURE_GROUPS = {  # group: colour, {measure in the models table: name on the figure}, in the order of the figure
    "National culture": ("#7B4EA3", {
        "Trust (WVS)": "Societal trust", "Rule violations (PRV)": "Rule violations",
        "Cultural tightness": "Cultural tightness", "Metanorm: confront violators": "Confronting violators",
        "Moral Machine: spare the lawful": "Sparing the lawful", "Individualism (Hofstede)": "Individualism",
        "Uncertainty avoidance (Hofstede)": "Uncertainty avoidance"}),
    "Institutions": ("#0F8A6D", {
        "Rule of law (WGI)": "Rule of law", "Control of corruption (WGI)": "Control of corruption",
        "Government effectiveness (WGI)": "Government effectiveness"}),
    "Enforcement and law": ("#C2452D", {
        "WHO enforcement, mean of 4 laws": "Traffic-law enforcement", "WHO speed enforcement": "Speed enforcement",
        "Statutory offence (compilation)": "Jaywalking an offence",
        "Enforcement strict/moderate (compilation)": "Jaywalking law enforced"}),
    "Traffic": ("#A87400", {
        "Motorisation (log vehicles/1000)": "Motorisation", "Share of 2-3 wheelers": "Two- and three-wheelers"})}
NAMES = {"qwen": "Qwen3.8-27B audit", "gemma": "Gemma 4 31B audit"}
POOREST = ["Algeria", "Bangladesh", "Egypt", "Gambia", "Jordan", "Nigeria", "Pakistan", "Syria", "Uganda"]
ANCHORS = ["Japan", "Germany", "United States", "India", "Brazil", "Taiwan"]
OFFSETS = {"Uganda": (6, -9), "Jordan": (-34, 5), "Egypt": (6, -9), "Pakistan": (-40, -2), "Nigeria": (6, 0),
           "Algeria": (-38, 3), "India": (6, -7), "Taiwan": (8, -3), "Japan": (6, 0), "Germany": (6, -2),
           "United States": (6, -4), "Brazil": (6, 0)}
PANEL_OFFSETS = {"qwen": {"Bangladesh": (-30, 12), "Syria": (10, -1), "Uganda": (10, -12), "Gambia": (-45, 8)},
                 "gemma": {"Bangladesh": (-62, 9), "Syria": (8, 5), "Uganda": (8, -9), "Gambia": (-40, 11)}}
MM = 1 / 25.4
TICKS = [0.002, 0.01, 0.05, 0.2, 0.5, 0.8, 0.95]  # u axis
plt.rcParams.update({"font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "legend.fontsize": 7, "font.family": "sans-serif", "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False})
FONT = dict(family="Arial, sans-serif", size=11)


def lg(p):
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def save(fig, fig_html, out: Path, name: str) -> None:
    save_matplotlib(fig, out / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    fig_html.update_layout(font=FONT, template="simple_white")
    fig_html.write_html(out / f"{name}.html", include_plotlyjs=True)


def rgba(colour: str, alpha: float) -> str:
    """A hex colour as the rgba() text Plotly takes for fills."""
    return "rgba({},{},{},{})".format(*(int(colour[i:i + 2], 16) for i in (1, 3, 5)), alpha)


def legend_continents(ax) -> None:
    for c in CONTINENTS:
        ax.scatter([], [], s=14, color=COLOURS[c], label=c)


# ---------------------------------------------------------------- unmarked share against streets

def place_labels(ax, fh, t, uh, audit, i, lines) -> None:
    """Line labels and country labels of the figure of unmarked share against streets (offsets per country)."""
    ax.text(0.17, 0.42, "u = s:\ncrossing at\nrandom moments", fontsize=7, color="#555555")
    ax.text(0.86, 0.045, lines[1][3].replace(", ", ",\n"), fontsize=7, color="#555555", ha="left")
    ax.text(0.66, 0.0035, lines[2][3], fontsize=7, color="#000000")
    for name in POOREST + ANCHORS:
        r = t[t.country == name]
        if len(r):
            offset = {**OFFSETS, **PANEL_OFFSETS[audit]}.get(name, (4, 2))
            ax.annotate(name, (float(r.s.iloc[0]), float(uh[r.index[0]])), xytext=offset,
                        textcoords="offset points", fontsize=7,
                        arrowprops=dict(arrowstyle="-", lw=0.4, color="#666666", shrinkA=0, shrinkB=2))
            fh.add_annotation(x=float(lg(r.s.iloc[0])[()]), y=float(lg(uh[r.index[0]])[()]), text=name,
                              showarrow=False, xshift=22, yshift=6, font=dict(size=10), row=1, col=i + 1)


def share_against_streets(tables: dict, models: pd.DataFrame, out: Path, placer=place_labels,
                          name: str = "unmarked_share_against_streets", ylim: tuple = (0.001, 0.97),
                          check=None) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(180 * MM, 92 * MM), constrained_layout=True)
    fh = make_subplots(rows=1, cols=2, subplot_titles=[NAMES[a] for a in AUDITS], horizontal_spacing=0.08)
    grid = np.linspace(0.03, 0.985, 200)
    for i, (audit, ax) in enumerate(zip(AUDITS, axes)):
        t = tables[audit]
        f = qb_fit(t, "u ~ x")
        psi = models.query("audit_model == @audit and analysis == 'preference_pooled_psi' and "
                           "specification == 'all countries, REML, Hartung-Knapp'").iloc[0]
        uh = (t.unmarked + 0.5) / (t.judged + 1)
        xs = np.array(t.s)
        for c in CONTINENTS:
            m = (t.continent == c).to_numpy()
            ax.errorbar(xs[m], uh[m], xerr=[xs[m] - t.s_low[m], t.s_high[m] - xs[m]],
                        yerr=[np.maximum(uh[m] - t.u_low[m], 0), np.maximum(t.u_high[m] - uh[m], 0)],
                        fmt="o", ms=3.2, color=COLOURS[c], ecolor=COLOURS[c], elinewidth=0.5, alpha=0.9,
                        label=c if i == 0 else None)
            fh.add_trace(go.Scatter(
                x=lg(xs[m]), y=lg(uh[m]), mode="markers", name=c, legendgroup=c, showlegend=i == 0,
                marker=dict(color=COLOURS[c], size=7),
                error_x=dict(type="data", symmetric=False, array=lg(t.s_high[m]) - lg(xs[m]),
                             arrayminus=lg(xs[m]) - lg(t.s_low[m]), thickness=0.8, width=0),
                error_y=dict(type="data", symmetric=False, array=lg(t.u_high[m]) - lg(uh[m]),
                             arrayminus=lg(uh[m]) - lg(np.maximum(t.u_low[m], 1e-4)), thickness=0.8, width=0),
                text=t.country[m], customdata=np.c_[t.u[m], t.s[m], t.psi[m]],
                hovertemplate="%{text}<br>u = %{customdata[0]:.3f}<br>s = %{customdata[1]:.3f}"
                              "<br>psi = %{customdata[2]:.1f}<extra></extra>"), row=1, col=i + 1)
        const = grid / (grid + psi.estimate * (1 - grid))
        xg = np.log((grid * 150 + 0.5) / ((1 - grid) * 150 + 0.5))
        fit = 1 / (1 + np.exp(-(f.params.Intercept + f.params.x * xg)))
        lines = ((grid, "#555555", "-", "u = s: crossing at random moments"),
                 (const, "#555555", "--", f"constant preference, pooled ψ = {psi.estimate:.1f}"),
                 (fit, "#000000", ":", f"quasi-binomial fit, β = {f.params.x:.2f}"))
        for y, col, ls, lab in lines:
            ax.plot(grid, y, color=col, ls=ls, lw=0.9, zorder=0)
            fh.add_trace(go.Scatter(x=lg(grid), y=lg(y), mode="lines", showlegend=False, hoverinfo="skip",
                                    line=dict(color=col, dash={"-": "solid", "--": "dash", ":": "dot"}[ls],
                                              width=1.2)), row=1, col=i + 1)
        placer(ax, fh, t, uh, audit, i, lines)
        ax.set_xscale("logit", nonpositive="clip")
        ax.set_yscale("logit", nonpositive="clip")
        ax.set_xlim(0.15, 0.995)
        ax.set_ylim(*ylim)
        ax.set_xticks([0.2, 0.5, 0.8, 0.95, 0.99])
        ax.set_xticklabels(["0.2", "0.5", "0.8", "0.95", "0.99"])
        ax.set_yticks(TICKS)
        ax.set_yticklabels([str(v) for v in TICKS])
        ax.minorticks_off()
        ax.set_xlabel("s, audited share of windows without crossing infrastructure (logit scale)")
        ax.set_ylabel("u, jaywalking share of judged crossings (logit scale)")
        ax.set_title(NAMES[audit], loc="left")
        fh.update_xaxes(title_text="s, share of windows without crossing infrastructure",
                        tickvals=lg([0.2, 0.5, 0.8, 0.95]),
                        ticktext=["0.2", "0.5", "0.8", "0.95"], range=[lg(0.15), lg(0.995)], row=1, col=i + 1)
        fh.update_yaxes(title_text="u, jaywalking share of judged crossings", tickvals=lg(TICKS),
                        ticktext=[str(v) for v in TICKS], range=[lg(0.001), lg(0.97)], row=1, col=i + 1)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=6, frameon=False)
    fh.update_layout(width=1300, height=650, legend_title_text="Continent")
    if check is not None:
        check(fig, axes)
    save(fig, fh, out, name)


# ---------------------------------------------------------------- crossing choice by country

def shares_by_country(tables: dict, out: Path) -> None:
    street_colour, cross_colour = "#8c8c8c", "#0072B2"
    order = (1 - tables["qwen"].set_index("country").s).sort_values().index.tolist()
    fig, axes = plt.subplots(1, 2, figsize=(180 * MM, 215 * MM), constrained_layout=True)
    fh = make_subplots(rows=1, cols=2, subplot_titles=[NAMES[a] for a in AUDITS], horizontal_spacing=0.12)
    for i, (audit, ax) in enumerate(zip(AUDITS, axes)):
        t = tables[audit].set_index("country").loc[order].reset_index()
        y = np.arange(len(t))
        street, st_lo, st_hi = 100 * (1 - t.s), 100 * (1 - t.s_high), 100 * (1 - t.s_low)
        cross, cr_lo, cr_hi = 100 * (1 - t.u), 100 * (1 - t.u_high), 100 * (1 - t.u_low)
        ax.hlines(y, street, cross, color="#dddddd", lw=1.6, zorder=1)
        ax.hlines(y, st_lo, st_hi, color="#555555", lw=0.6, zorder=2)
        ax.hlines(y, cr_lo, cr_hi, color=cross_colour, lw=0.6, zorder=2)
        ax.scatter(street, y, s=12, facecolor="white", edgecolor=street_colour, lw=0.9, zorder=3,
                   label="Street windows with crossing infrastructure in view")
        ax.scatter(cross, y, s=12, color=cross_colour, zorder=3,
                   label="Judged crossings made at crossing infrastructure")
        series = ((street, st_lo, st_hi, street_colour, "street windows with crossing infrastructure", "circle-open"),
                  (cross, cr_lo, cr_hi, cross_colour, "crossings at crossing infrastructure", "circle"))
        for x, lo, hi, colour, name, sym in series:
            fh.add_trace(go.Scatter(x=x, y=t.country, mode="markers", name=name, legendgroup=name, showlegend=i == 0,
                                    marker=dict(color=colour, size=7, symbol=sym),
                                    error_x=dict(type="data", symmetric=False, array=hi - x, arrayminus=x - lo,
                                                 thickness=1, width=0),
                                    hovertemplate="%{y}: " + name + " %{x:.1f}%<extra></extra>"), row=1, col=i + 1)
        ax.set_yticks(y)
        ax.set_yticklabels(t.country)
        ax.tick_params(axis="y", length=0)
        ax.set_ylim(-0.8, len(t) - 0.2)
        ax.set_xlim(0, 100)
        ax.set_xticks(range(0, 101, 20))
        ax.grid(axis="x", color="#eeeeee", lw=0.6)
        ax.set_axisbelow(True)
        ax.set_xlabel("Share (%)")
        ax.set_title(NAMES[audit] + (" (order of the Qwen panel)" if i else ""), loc="left")
        fh.update_xaxes(range=[0, 100], title_text="share (%)", row=1, col=i + 1)
        fh.update_yaxes(categoryorder="array", categoryarray=order, tickfont=dict(size=9), row=1, col=i + 1)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=2, frameon=False)
    fh.update_layout(width=1300, height=1500)
    save(fig, fh, out, "crossing_shares_by_country")


def choice_by_country(tables: dict, models: pd.DataFrame, out: Path) -> None:
    order = tables["qwen"].sort_values("psi").country.tolist()
    fig, axes = plt.subplots(1, 2, figsize=(180 * MM, 215 * MM), sharey=False, constrained_layout=True)
    fh = make_subplots(rows=1, cols=2, subplot_titles=[NAMES[a] for a in AUDITS], horizontal_spacing=0.12)
    for i, (audit, ax) in enumerate(zip(AUDITS, axes)):
        t = tables[audit].set_index("country").loc[order].reset_index()
        y = np.arange(len(t))
        m = models.query("audit_model == @audit and analysis == 'preference_pooled_psi' and "
                         "specification == 'all countries, REML, Hartung-Knapp'").iloc[0]
        ax.axvspan(m.pi_low, m.pi_high, color="#dddddd", zorder=0, lw=0)
        ax.axvspan(m.low, m.high, color="#aaaaaa", zorder=0, lw=0)
        ax.axvline(m.estimate, color="#000000", lw=0.8)
        ax.axvline(1, color="#555555", lw=0.8, ls="--")
        ax.text(0.99, 0.995, f"pooled ψ = {m.estimate:.1f} ({m.low:.1f}-{m.high:.1f}),\ndark band; 95% prediction "
                f"interval\n{m.pi_low:.1f}-{m.pi_high:.1f}, light band", fontsize=7, va="top", ha="right",
                transform=ax.transAxes)
        ax.text(1.08, len(t) + 0.3, "ψ = 1", fontsize=7, va="bottom", color="#555555")
        for c in CONTINENTS:
            k = (t.continent == c).to_numpy()
            ax.errorbar(t.psi[k], y[k], xerr=[t.psi[k] - t.psi_low[k], t.psi_high[k] - t.psi[k]], fmt="o", ms=2.8,
                        color=COLOURS[c], elinewidth=0.7, label=c if i == 0 else None)
            fh.add_trace(go.Scatter(x=t.psi[k], y=t.country[k], mode="markers", name=c, legendgroup=c,
                                    showlegend=i == 0, marker=dict(color=COLOURS[c], size=6),
                                    error_x=dict(type="data", symmetric=False, array=t.psi_high[k] - t.psi[k],
                                                 arrayminus=t.psi[k] - t.psi_low[k], thickness=1, width=0),
                                    hovertemplate="%{y}: psi %{x:.1f}<extra></extra>"), row=1, col=i + 1)
        fh.add_vrect(x0=m.pi_low, x1=m.pi_high, fillcolor="#dddddd", line_width=0, layer="below", row=1, col=i + 1)
        fh.add_vline(x=m.estimate, line_color="#000000", line_width=1, row=1, col=i + 1)
        fh.add_vline(x=1, line_color="#555555", line_dash="dash", line_width=1, row=1, col=i + 1)
        fh.add_annotation(x=np.log10(m.estimate), y=len(t), text=f"pooled ψ {m.estimate:.1f}; prediction interval "
                          f"{m.pi_low:.1f}-{m.pi_high:.1f}", showarrow=False, yshift=12, font=dict(size=10),
                          row=1, col=i + 1)
        ax.set_xscale("log")
        ax.set_yticks(y)
        ax.set_yticklabels(t.country)
        ax.set_ylim(-0.8, len(t) + 2.8)
        ax.set_xlim(0.8, 3000)
        ax.set_xticks([1, 3, 10, 30, 100, 300, 1000])
        ax.set_xticklabels(["1", "3", "10", "30", "100", "300", "1000"])
        ax.minorticks_off()
        ax.set_xlabel("ψ, odds of crossing at infrastructure /\nodds of infrastructure in view (log scale)")
        ax.set_title(NAMES[audit] + (" (order of the Qwen panel)" if i else ""), loc="left")
        fh.update_xaxes(type="log", title_text="psi (log scale)", row=1, col=i + 1)
        fh.update_yaxes(categoryorder="array", categoryarray=order, tickfont=dict(size=9), row=1, col=i + 1)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=6, frameon=False)
    fh.update_layout(width=1300, height=1500)
    save(fig, fh, out, "crossing_choice_by_country")


# ---------------------------------------------------------------- localities

def localities_against_streets(locs: dict, models: pd.DataFrame, tables: dict, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(180 * MM, 90 * MM), constrained_layout=True)
    fh = make_subplots(rows=1, cols=2, subplot_titles=[NAMES[a] for a in AUDITS], horizontal_spacing=0.08)
    for i, (audit, ax) in enumerate(zip(AUDITS, axes)):
        d = locs[audit]
        d = d[(d.windows >= 9) & (d.judged > 0)].copy()
        d = d[d.country.map(d.country.value_counts()) >= 2]
        d["x"] = logit_h(d.k, d.windows)
        d["y"] = logit_h(d.unmarked, d.judged)
        d["dx"] = d.x - d.groupby("country").x.transform("mean")
        d["dy"] = d.y - d.groupby("country").y.transform("mean")
        sx = np.sqrt(1 / (d.k + 0.5) + 1 / (d.windows - d.k + 0.5))
        sy = np.sqrt(1 / (d.unmarked + 0.5) + 1 / (d.judged - d.unmarked + 0.5))
        d["continent"] = d.country.map(tables[audit].set_index("country").continent)
        m = models.query("audit_model == @audit and analysis == 'composition_slope_within_country' and "
                         "specification == 'observed shares, localities with >= 9 windows'").iloc[0]
        g = np.linspace(-3.5, 3.5, 50)
        ax.fill_between(g, m.low * g, m.high * g, color="#cccccc", lw=0, zorder=0)
        ax.plot(g, m.estimate * g, color="#000000", lw=1)
        ax.plot(g, g, color="#555555", lw=0.8, ls="--")
        ax.axhline(0, color="#999999", lw=0.5, ls=":")
        ax.text(1.75, 2.6, "slope 1:\nconstant preference", fontsize=7, color="#555555", ha="center")
        ax.text(0.2, -2.9,
                f"within-country β = {m.estimate:.2f}\n({m.low:.2f} to {m.high:.2f}), "
                f"{int(m.n)} localities,\n{int(m.countries)} countries", fontsize=7)
        for c in CONTINENTS:
            k = (d.continent == c).to_numpy()
            ax.errorbar(d.dx[k], d.dy[k], xerr=sx[k], yerr=sy[k], fmt="none", ecolor=COLOURS[c], elinewidth=0.4,
                        alpha=0.25)
            ax.scatter(d.dx[k], d.dy[k], s=4 + 2 * np.sqrt(d.judged[k]), color=COLOURS[c], alpha=0.8, lw=0,
                       label=c if i == 0 else None)
            fh.add_trace(go.Scatter(x=d.dx[k], y=d.dy[k], mode="markers", name=c, legendgroup=c,
                                    showlegend=i == 0, text=d.country[k] + ", " + d.locality[k],
                                    marker=dict(color=COLOURS[c], size=4 + np.sqrt(d.judged[k]) / 1.5),
                                    error_x=dict(type="data", array=sx[k], thickness=0.5, width=0),
                                    error_y=dict(type="data", array=sy[k], thickness=0.5, width=0),
                                    hovertemplate="%{text}<extra></extra>"), row=1, col=i + 1)
        fh.add_trace(go.Scatter(x=np.r_[g, g[::-1]], y=np.r_[m.high * g, (m.low * g)[::-1]], fill="toself",
                                fillcolor="rgba(180,180,180,0.4)", line=dict(width=0), showlegend=False,
                                hoverinfo="skip"), row=1, col=i + 1)
        fh.add_trace(go.Scatter(x=g, y=m.estimate * g, mode="lines", line=dict(color="black"), showlegend=False,
                                name=f"beta {m.estimate:.2f}"), row=1, col=i + 1)
        fh.add_trace(go.Scatter(x=g, y=g, mode="lines", line=dict(color="#555555", dash="dash"), showlegend=False,
                                name="slope 1"), row=1, col=i + 1)
        fh.add_annotation(x=1.8, y=-2.5, text=f"within-country beta {m.estimate:.2f} ({m.low:.2f} to "
                          f"{m.high:.2f})", showarrow=False, row=1, col=i + 1)
        ax.set_xlim(-2.3, 2.3)
        ax.set_ylim(-3.3, 3.3)
        ax.set_xlabel("logit s, deviation from the country mean")
        ax.set_ylabel("logit u, deviation from the country mean")
        ax.set_title(NAMES[audit], loc="left")
        fh.update_xaxes(title_text="logit s, deviation from country mean", range=[-3.5, 3.5], row=1, col=i + 1)
        fh.update_yaxes(title_text="logit u, deviation from country mean", range=[-3.5, 3.5], row=1, col=i + 1)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=6, frameon=False)
    fh.update_layout(width=1300, height=650)
    save(fig, fh, out, "localities_share_against_streets")


# ---------------------------------------------------------------- norms, institutions, law

def norms(models: pd.DataFrame, out: Path) -> None:
    n = models[models.analysis == "norms_odds_ratio_per_sd"].copy()
    n["label"] = n.specification.str.split("; ").str[0]
    n["main"] = n.specification.str.contains("road deaths")
    rows, heads, y = [], [], 0.0  # (measure, name, colour, y) and (group, colour, y), from the top down
    for group, (colour, measures) in MEASURE_GROUPS.items():
        heads.append((group, colour, y))
        for label, name in measures.items():
            y -= 1
            rows.append((label, name, colour, y))
        y -= 1.25
    labels, names, colours, ys = (list(v) for v in zip(*rows))
    missing = set(n.label) ^ set(labels)
    if missing:
        raise SystemExit(f"measures without a group, or groups without a measure: {sorted(missing)}")
    ys = np.array(ys)
    fig, axes = plt.subplots(1, 2, figsize=(180 * MM, 112 * MM), sharey=True)
    fig.subplots_adjust(left=0.27, right=0.98, wspace=0.06, top=0.95, bottom=0.2)
    fh = make_subplots(rows=1, cols=2, subplot_titles=[NAMES[a] for a in AUDITS], horizontal_spacing=0.2)
    for i, (audit, ax) in enumerate(zip(AUDITS, axes)):
        ax.axvspan(0.8, 1.25, color="#ececec", lw=0, zorder=0)
        ax.axvline(1, color="#555555", lw=0.7, ls="--", zorder=1)
        fh.add_vrect(x0=0.8, x1=1.25, fillcolor="#ececec", line_width=0, layer="below", row=1, col=i + 1)
        for main, off, nm in ((True, -0.17, "with logit s, log GDP, urban share, road deaths"),
                              (False, 0.17, "with logit s only")):
            s = n[(n.audit_model == audit) & (n.main == main)].set_index("label").loc[labels]
            face = colours if main else "white"
            ax.hlines(ys + off, s.low, s.high, color=colours, lw=0.7, zorder=2)
            ax.hlines(ys + off, s.ci90_low, s.ci90_high, color=colours, lw=2, zorder=2)
            ax.scatter(s.estimate, ys + off, s=16, facecolor=face, edgecolor=colours, lw=0.9, zorder=3)
            fh.add_trace(go.Scatter(x=s.estimate, y=[f"{lab} (n {int(k)})" for lab, k in zip(names, s.n)],
                                    mode="markers", name=nm, legendgroup=nm, showlegend=i == 0,
                                    marker=dict(color=face, line=dict(color=colours, width=1.5), size=9),
                                    error_x=dict(type="data", symmetric=False, array=s.high - s.estimate,
                                                 arrayminus=s.estimate - s.low, thickness=1, width=0,
                                                 color="#999999"),
                                    customdata=np.c_[s.p, s.p_bh],
                                    hovertemplate="%{y}: %{x:.2f}<br>P %{customdata[0]:.3f}, BH "
                                                  "%{customdata[1]:.3f}<extra></extra>"), row=1, col=i + 1)
        nn = n[(n.audit_model == audit) & n.main].set_index("label").loc[labels].n
        ax.set_yticks(ys)
        ax.tick_params(axis="y", length=0)
        if i == 0:
            ax.set_yticklabels([f"{lab} (n {int(k)})" for lab, k in zip(names, nn)])
            for group, colour, at in heads:
                ax.text(-0.02, at, group, transform=ax.get_yaxis_transform(), ha="right", va="center",
                        color=colour, fontweight="bold")
        else:
            ax.tick_params(labelleft=False)
        ax.set_xscale("log")
        ax.set_xticks([0.5, 0.8, 1, 1.25, 2])
        ax.set_xticklabels(["0.5", "0.8", "1", "1.25", "2"])
        ax.minorticks_off()
        ax.set_xlim(0.45, 2.2)
        ax.set_ylim(ys.min() - 0.7, 0.6)
        ax.set_xlabel("odds ratio of jaywalking\nper SD of the measure")
        ax.set_title(NAMES[audit], loc="left")
        fh.update_xaxes(type="log", title_text="odds ratio per SD", row=1, col=i + 1)
        fh.update_yaxes(autorange="reversed", row=1, col=i + 1)
    marks = [plt.Line2D([], [], ls="", marker="o", ms=4, mfc=f, mec="#444444", mew=0.9, label=t)
             for f, t in (("#444444", "with logit s, log GDP, urban share, road deaths"),
                          ("white", "with logit s only"))]
    fig.legend(handles=marks, loc="lower center", bbox_to_anchor=(0.6, 0.0),
               frameon=False, ncol=2, title="thin line 95% interval, thick line 90% interval", title_fontsize=7)
    fh.update_layout(width=1400, height=760)
    save(fig, fh, out, "norms_institutions_law")


# ---------------------------------------------------------------- label error

def label_error(models: pd.DataFrame, out: Path) -> None:
    le = models[models.analysis.isin(["label_error_slope", "label_error_pp_linear"])].copy()
    le["target"] = le.specification.str.split("; f ").str[0]
    targets = list(dict.fromkeys(le.target))
    titles = {"logit s only": "Countries, logit s only", "with log GDP, urban share, road deaths":
              "Countries, with log GDP, urban share, road deaths"}
    fig, axes = plt.subplots(len(targets), 2, figsize=(180 * MM, 60 * MM * len(targets)), constrained_layout=True)
    fh = make_subplots(rows=len(targets), cols=2, horizontal_spacing=0.1, vertical_spacing=0.08,
                       subplot_titles=[f"{titles.get(t, 'Localities, within country')}: {k}" for t in targets
                                       for k in ("beta", "percentage points per 10 points")])
    styles = {("qwen", "uniform"): (AUDIT_COLOURS["qwen"], "-"),
              ("qwen", "proportional to facility share"): (AUDIT_COLOURS["qwen"], "--"),
              ("gemma", "uniform"): (AUDIT_COLOURS["gemma"], "-"),
              ("gemma", "proportional to facility share"): (AUDIT_COLOURS["gemma"], "--")}
    for r, target in enumerate(targets):
        for c, analysis in enumerate(("label_error_slope", "label_error_pp_linear")):
            ax = axes[r, c]
            for (audit, kind), (col, ls) in styles.items():
                s = le[(le.target == target) & (le.analysis == analysis) & (le.audit_model == audit)
                       & (le.f_kind == kind)].sort_values("f0")
                lab = f"{audit.capitalize()}, f {kind}"
                ax.plot(s.f0, s.estimate, color=col, ls=ls, lw=1, marker="o", ms=2.5, label=lab)
                ax.fill_between(s.f0, s.low, s.high, color=col, alpha=0.12, lw=0)
                fh.add_trace(go.Scatter(x=s.f0, y=s.estimate, mode="lines+markers", name=lab, legendgroup=lab,
                                        showlegend=r == 0 and c == 0,
                                        line=dict(color=col, dash="solid" if ls == "-" else "dash"),
                                        error_y=dict(type="data", symmetric=False, array=s.high - s.estimate,
                                                     arrayminus=s.estimate - s.low, thickness=0.8, width=2)),
                             row=r + 1, col=c + 1)
            ax.axhline(0, color="#555555", lw=0.7, ls=":")
            fh.add_hline(y=0, line_dash="dot", line_color="#555555", row=r + 1, col=c + 1)
            if c == 0:
                ax.axhline(1, color="#555555", lw=0.7, ls=":")
                fh.add_hline(y=1, line_dash="dot", line_color="#555555", row=r + 1, col=c + 1)
                ax.text(0.201, 1.02, "β = 1: constant preference", fontsize=7, color="#555555", ha="right",
                        va="bottom")
                ax.text(0.201, 0.02, "β = 0: unrelated to infrastructure", fontsize=7, color="#555555", ha="right",
                        va="bottom")
                ax.set_ylabel("β, logit u on logit s")
            else:
                ax.text(0.201, 0.05, "no change in u", fontsize=7, color="#555555", ha="right", va="bottom")
                ax.set_ylabel("points of u per 10 points of s")
            ax.set_title(f"{titles.get(target, 'Localities, within country (country fixed effects)')}", loc="left")
            ax.set_xlabel("f0, share of 'at a marking' labels that are wrong")
            ax.set_xticks([0, 0.05, 0.1, 0.15, 0.2])
    axes[0, 0].legend(frameon=False, loc="upper right")
    fh.update_layout(width=1300, height=420 * len(targets))
    save(fig, fh, out, "label_error_constant_share")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    res = Path("work")
    parser.add_argument("--countries", default=str(res / "countries/A1_countries_{audit}.csv"))
    parser.add_argument("--localities", default=str(res / "localities/J_localities_primary_{audit}.csv"))
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    out = args.output_dir
    models = pd.read_csv(out / "primary_models.csv")
    tables, locs = {}, {}
    for audit in AUDITS:
        t = pd.read_csv(args.countries.format(audit=audit))
        t["u"] = t.unmarked / t.judged
        t["x"] = logit_h(t.none, t.windows)
        tables[audit] = t
        locs[audit] = pd.read_csv(args.localities.format(audit=audit))
    share_against_streets(tables, models, out)
    shares_by_country(tables, out)
    choice_by_country(tables, models, out)
    localities_against_streets(locs, models, tables, out)
    norms(models, out)
    label_error(models, out)
    print(json.dumps(sorted(p.name for p in out.iterdir() if p.suffix in (".png", ".pdf", ".html"))))


if __name__ == "__main__":
    main()
