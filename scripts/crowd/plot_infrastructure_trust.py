"""Two tests of whether unmarked crossings are about missing crossing infrastructure, and whether trust moderates it.

1. infrastructure_with_without: total crossings without a marking (x) against the street scenes with and without
   crossing infrastructure (y), one pair of points per country, with Pearson and Spearman correlations. If the
   crossings follow the scenes without infrastructure and not those with it, they are infrastructure related
   rather than driven by something that raises crossing everywhere.
2. infrastructure_trust: share of scenes without infrastructure (x) against crossings without a marking per hour
   (y), coloured by societal trust (share saying "most people can be trusted", World Values Survey via Our World
   in Data, latest year per country, in docs/trust_by_country.csv) split at the median, with a negative-binomial
   test (offset log hours, overdispersion estimated) of infrastructure, trust and their interaction.

Each is drawn for all countries and, as *_zoom, without the countries given by --exclude. PNG and interactive
HTML (Plotly embedded) go to --output-dir.

    uv run --with plotly --with pandas --with statsmodels python scripts/crowd/plot_infrastructure_trust.py \
        docs/infrastructure_by_country.csv docs/trust_by_country.csv --exclude Gambia Syria Bangladesh \
        --output-dir docs/images
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import statsmodels.formula.api as smf
from scipy import stats

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.crowd.plot_crossing_scatter import place_labels  # noqa: E402
from scripts.crowd.figure_files import save_matplotlib  # noqa: E402

RED, BLUE = "#C8553D", "#4C78A8"
X_COUNT = "Crossings without a zebra crossing or traffic light (total)"
Y_SCENES = "Street scenes where someone crossed (total)"
X_SHARE = "Street scenes without crossing infrastructure (% of scenes where someone crossed)"
Y_RATE = "Crossings without a zebra crossing or traffic light (per hour)"


def p_text(value: float) -> str:
    return "p < 0.001" if value < 0.001 else f"p = {value:.3f}" if value < 0.01 else f"p = {value:.2f}"


def countries(d: pd.DataFrame, exclude: list[str]) -> str:
    return f"{len(d)} countries" + (f", {', '.join(exclude)} left out" if exclude else "")


def with_without(data: pd.DataFrame, exclude: list[str], output: Path, label_min: int) -> None:
    d = data[~data.country.isin(exclude)].reset_index(drop=True)
    x = d.unmarked.to_numpy(float)
    title = f"Unmarked crossings against scenes with and without crossing infrastructure ({countries(d, exclude)})"
    figure, axis = plt.subplots(figsize=(11, 8), constrained_layout=True)
    for xi, a, b in zip(x, d.without, d.with_):
        axis.plot([xi, xi], [a, b], color="0.85", lw=0.8, zorder=1)
    found = []
    for column, colour, label in (("without", RED, "Scenes without crossing infrastructure"),
                                  ("with_", BLUE, "Scenes with crossing infrastructure")):
        y = d[column].to_numpy(float)
        r, p = stats.pearsonr(x, y)
        rho, p_rho = stats.spearmanr(x, y)
        slope, intercept = np.polyfit(x, y, 1)
        line_x = np.array([0, x.max() * 1.05])
        axis.plot(line_x, slope * line_x + intercept, color=colour, lw=1.3, ls="--", alpha=0.8, zorder=2)
        axis.scatter(x, y, s=45, color=colour, edgecolor="white", linewidth=1, zorder=4,
                     label=f"{label}: r = {r:.2f} ({p_text(p)}), ρ = {rho:.2f} ({p_text(p_rho)})")
        found.append((column, colour, label, r, rho))
        print(f"{output.name} {label}: r = {r:.2f} (p = {p:.2g}), rho = {rho:.2f} (p = {p_rho:.2g})")
    axis.set_xlim(-0.03 * x.max(), 1.12 * x.max())
    axis.set_ylim(-5, max(d.with_.max(), d.without.max()) * 1.2)
    axis.set_xlabel(X_COUNT)
    axis.set_ylabel(Y_SCENES)
    axis.set_title(title, fontsize=10)
    axis.legend(loc="upper right", frameon=False, fontsize=9)
    named = d[d.unmarked >= label_min]
    place_labels(figure, axis, list(named.country), list(named.unmarked), list(named.with_),
                 list(x) * 2, list(d.with_) + list(d.without), fontsize=8)
    axis.text(0.01, 0.99, f"Countries with at least {label_min} unmarked crossings are named; the interactive "
              "version names all", transform=axis.transAxes, va="top", fontsize=8, color="0.35")
    axis.grid(alpha=0.3, zorder=0)
    axis.spines[["top", "right"]].set_visible(False)
    save_matplotlib(figure, output.with_suffix(".png"), dpi=170)
    plt.close(figure)

    page = go.Figure()
    line_x, line_y = [], []
    for xi, a, b in zip(x, d.without, d.with_):
        line_x += [xi, xi, None]
        line_y += [a, b, None]
    page.add_trace(go.Scatter(x=line_x, y=line_y, mode="lines", line={"color": "#D8D8D8", "width": 1},
                              hoverinfo="skip", showlegend=False))
    for column, colour, label, r, rho in found:
        page.add_trace(go.Scatter(x=x, y=d[column], text=d.country, mode="markers", name=f"{label}: r = {r:.2f}, "
                                  f"ρ = {rho:.2f}", marker={"size": 10, "color": colour},
                                  hovertemplate="%{text}<br>unmarked crossings %{x}<br>" + label.lower()
                                  + " %{y}<extra></extra>"))
    page.update_layout(title=title, template="simple_white", height=700, xaxis_title=X_COUNT, yaxis_title=Y_SCENES,
                       legend={"x": 0.99, "y": 0.99, "xanchor": "right"})
    page.write_html(output.with_suffix(".html"), include_plotlyjs=True)


def negative_binomial(d: pd.DataFrame) -> dict[str, float]:
    d = d.assign(share_c=d.share - d.share.mean(), trust_c=d.trust - d.trust.mean())
    main = smf.negativebinomial("unmarked ~ share_c", d, exposure=d.hours).fit(disp=0, maxiter=500)
    full = smf.negativebinomial("unmarked ~ share_c * trust_c", d, exposure=d.hours).fit(disp=0, maxiter=500)
    return {"infrastructure": main.pvalues["share_c"], "ratio_per_10": float(np.exp(10 * main.params["share_c"])),
            "trust": full.pvalues["trust_c"], "interaction": full.pvalues["share_c:trust_c"]}


def trust_figure(data: pd.DataFrame, exclude: list[str], output: Path, no_trust: list[str], label_rule) -> None:
    d = data[~data.country.isin(exclude) & data.trust.notna()].reset_index(drop=True)
    cut = d.trust.median()
    test = negative_binomial(d)
    title = f"Missing infrastructure, societal trust and unmarked crossings ({countries(d, exclude)})"
    figure, axis = plt.subplots(figsize=(11, 8), constrained_layout=True)
    groups = []
    for low, colour, label in ((True, RED, f"Lower trust (< {cut:.0f}% trust most people)"),
                               (False, BLUE, f"Higher trust (≥ {cut:.0f}% trust most people)")):
        g = d[(d.trust < cut) == low]
        slope, intercept = np.polyfit(g.share, g.rate, 1)
        line_x = np.array([0, d.share.max() * 1.05])
        axis.plot(line_x, slope * line_x + intercept, color=colour, lw=1.3, ls="--", alpha=0.8, zorder=2)
        axis.scatter(g.share, g.rate, s=25 + 2.5 * g.trust, color=colour, edgecolor="white", linewidth=1, zorder=4,
                     label=f"{label}, {len(g)} countries: slope {10 * slope:.2f} crossings/h per 10 points")
        groups.append((g, colour, label, slope, intercept))
        print(f"{output.name} {label}: {len(g)} countries, slope {10 * slope:.2f} crossings/h per 10 points")
    print(f"{output.name} negative binomial: " + ", ".join(f"{k} {v:.3g}" for k, v in test.items()))
    axis.set_xlim(-0.03 * d.share.max(), 1.1 * d.share.max())
    axis.set_ylim(0, d.rate.max() * 1.3)
    axis.set_xlabel(X_SHARE)
    axis.set_ylabel(Y_RATE)
    axis.set_title(title, fontsize=10)
    legend = axis.legend(loc="upper left", frameon=False, fontsize=9)
    for handle in legend.legend_handles:
        handle.set_sizes([60])
    note = (f"Negative-binomial test (per hour of footage): infrastructure {p_text(test['infrastructure'])} "
            f"(×{test['ratio_per_10']:.2f} crossings per 10 points), trust {p_text(test['trust'])}, "
            f"infrastructure × trust {p_text(test['interaction'])}\nPoint size: trust. Trust: World Values Survey "
            f"via Our World in Data (latest year). No trust data: {', '.join(no_trust)}")
    named = d[label_rule(d)]
    place_labels(figure, axis, list(named.country), list(named.share), list(named.rate), list(d.share),
                 list(d.rate), fontsize=8)
    axis.text(0.01, 0.89, note, transform=axis.transAxes, va="top", fontsize=8, color="0.3")
    axis.grid(alpha=0.3, zorder=0)
    axis.spines[["top", "right"]].set_visible(False)
    save_matplotlib(figure, output.with_suffix(".png"), dpi=170)
    plt.close(figure)

    page = go.Figure()
    for g, colour, label, slope, intercept in groups:
        line_x = [0, d.share.max() * 1.05]
        page.add_trace(go.Scatter(x=line_x, y=[slope * v + intercept for v in line_x], mode="lines",
                                  hoverinfo="skip", line={"color": colour, "dash": "dash", "width": 1.3},
                                  showlegend=False))
        page.add_trace(go.Scatter(x=g.share, y=g.rate, mode="markers", text=g.country, name=label,
                                  customdata=np.c_[g.trust, g.unmarked, g.hours],
                                  marker={"size": 7 + g.trust / 5, "color": colour},
                                  hovertemplate="%{text}<br>scenes without infrastructure %{x:.1f}%<br>"
                                  "unmarked crossings %{y:.2f}/h (%{customdata[1]} in %{customdata[2]:.0f} h)"
                                  "<br>trust %{customdata[0]:.0f}%<extra></extra>"))
    page.update_layout(title=title, template="simple_white", height=700, xaxis_title=X_SHARE, yaxis_title=Y_RATE,
                       legend={"x": 0.01, "y": 0.99},
                       annotations=[{"text": note.replace("\n", "<br>"), "xref": "paper", "yref": "paper",
                                     "x": 0.01, "y": 0.86, "showarrow": False, "align": "left",
                                     "font": {"size": 11}}])
    page.write_html(output.with_suffix(".html"), include_plotlyjs=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("table", type=Path, help="infrastructure_by_country.csv from country_tables.py")
    parser.add_argument("trust", type=Path, help="trust_by_country.csv (country, year, trust_pct)")
    parser.add_argument("--exclude", nargs="*", default=[], help="countries to leave out of the *_zoom figures")
    parser.add_argument("--output-dir", type=Path, default=Path("."))
    arguments = parser.parse_args()

    data = pd.read_csv(arguments.table)
    trust = pd.read_csv(arguments.trust).set_index("country").trust_pct
    data["trust"] = data.country.map(trust)
    data["unmarked"] = data.crossings_without_zebra_or_light
    data["without"] = data.scenes_without_infrastructure
    data["with_"] = data.scenes_judged - data.scenes_without_infrastructure
    data["share"] = 100 * data.without / data.scenes_judged
    data["rate"] = data.unmarked / data.hours
    no_trust = sorted(data.country[data.trust.isna()])
    out = arguments.output_dir
    out.mkdir(parents=True, exist_ok=True)

    with_without(data, [], out / "infrastructure_with_without", label_min=80)
    with_without(data, arguments.exclude, out / "infrastructure_with_without_zoom", label_min=60)
    trust_figure(data, [], out / "infrastructure_trust", no_trust, lambda d: (d.share > 30) | (d.rate > 1.4))
    trust_figure(data, arguments.exclude, out / "infrastructure_trust_zoom", no_trust,
                 lambda d: (d.share > 15) | (d.rate > 1))


if __name__ == "__main__":
    main()
