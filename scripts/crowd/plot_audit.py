"""Unmarked crossings per hour against the street audit's share of windows without a crossing facility.

One figure per level (country, city), each as a PNG and an interactive HTML (Plotly embedded). Reads the tables
written by audit_analysis.py and its fitted ratios from audit_models.json.

    uv run --with pandas --with matplotlib --with plotly python scripts/crowd/plot_audit.py docs --output-dir <folder>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from figure_files import save_matplotlib  # noqa: E402

X = "Audited windows without a crossing facility (%)"
Y = "Unmarked crossings per hour (log scale)"
COLOUR = "#2a6fbb"
FLOOR = 0.02  # rates of 0 are drawn at this value on the log axis


def figure(data: pd.DataFrame, label: pd.Series, title: str, note: str, output: Path, size: pd.Series) -> None:
    x = 100 * data.no_facility
    y = data.rate.clip(lower=FLOOR)
    slope, intercept = np.polyfit(x, np.log(y), 1)
    line_x = np.linspace(x.min(), x.max(), 50)

    fig, axis = plt.subplots(figsize=(9, 6.5), dpi=200)
    axis.plot(line_x, np.exp(intercept + slope * line_x), color="0.55", lw=1.2, ls="--", zorder=2)
    zero = data.unmarked == 0
    axis.scatter(x[~zero], y[~zero], s=size[~zero], color=COLOUR, alpha=0.75, edgecolor="white", linewidth=0.8,
                 zorder=3)
    axis.scatter(x[zero], y[zero], s=size[zero], facecolor="none", edgecolor=COLOUR, linewidth=1, zorder=3,
                 label="no unmarked crossing (drawn at the bottom)")
    # Label the extremes, skipping any label too close to one already placed.
    span_x, span_y = x.max() - x.min(), np.log(y.max() / y.min())
    placed: list[tuple[float, float]] = []
    candidates = list(y[~zero].sort_values().index[:3]) + list(y.sort_values().index[::-1][:12])
    candidates += list(x[~zero].sort_values().index[:2]) + list(x[~zero].sort_values().index[-3:])
    candidates += list(y[zero].index) if zero.sum() <= 3 else []
    for i in dict.fromkeys(candidates):
        point = (x[i] / span_x, np.log(y[i]) / span_y)
        if any(abs(point[0] - a) < 0.09 and abs(point[1] - b) < 0.03 for a, b in placed):
            continue
        placed.append(point)
        axis.annotate(label[i], (x[i], y[i]), xytext=(5, 2), textcoords="offset points", fontsize=7.5, color="0.2")
    axis.set_yscale("log")
    axis.set_xlabel(X)
    axis.set_ylabel(Y)
    axis.set_title(f"{title}\n", fontsize=11)
    axis.text(0.5, 1.015, note, transform=axis.transAxes, ha="center", fontsize=8, color="0.35")
    if zero.any():
        axis.legend(loc="lower right", frameon=False, fontsize=8)
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="y", color="0.92", lw=0.6)
    fig.tight_layout()
    save_matplotlib(fig, output.with_suffix(".png"))
    plt.close(fig)

    page = go.Figure()
    page.add_trace(go.Scatter(x=line_x, y=np.exp(intercept + slope * line_x), mode="lines", hoverinfo="skip",
                              line={"color": "#9A9A9A", "dash": "dash", "width": 1.2}, showlegend=False))
    page.add_trace(go.Scatter(
        x=x, y=y, mode="markers", text=label, showlegend=False,
        marker={"size": np.sqrt(size) * 1.1, "color": COLOUR, "opacity": 0.75, "line": {"color": "white", "width": 1}},
        customdata=np.c_[data.unmarked, data.hours, data.windows],
        hovertemplate="%{text}<br>%{x:.0f}% windows without a facility<br>%{y:.2f} unmarked crossings per hour"
                      "<br>%{customdata[0]} crossings in %{customdata[1]:.1f} h, %{customdata[2]} windows"
                      "<extra></extra>"))
    page.update_layout(title=f"{title}<br><sup>{note}</sup>", template="simple_white", height=700,
                       xaxis_title=X, yaxis_title=Y, yaxis_type="log")
    page.write_html(output.with_suffix(".html"), include_plotlyjs=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("docs", type=Path,
                        help="folder with audit_by_country.csv, audit_by_city.csv, audit_models.json")
    parser.add_argument("--min-windows", type=int, default=9)
    parser.add_argument("--output-dir", type=Path, required=True)
    arguments = parser.parse_args()
    arguments.output_dir.mkdir(parents=True, exist_ok=True)
    models = json.loads((arguments.docs / "audit_models.json").read_text(encoding="utf-8"))
    k, c = models["country"], models["city"]

    country = pd.read_csv(arguments.docs / "audit_by_country.csv")
    figure(country, country.country, f"Street audit and unmarked crossings, {k['n']} countries",
           f"× {k['ratio_per_10_points']:.2f} per 10 points (p < 0.001); × {k['controlled_ratio_per_10_points']:.2f} "
           f"with GDP, urban share and road deaths ({k['controlled_n']} countries); Spearman ρ = {k['spearman']:.2f}",
           arguments.output_dir / "audit_country", 20 + country.hours)

    city = pd.read_csv(arguments.docs / "audit_by_city.csv")
    city = city[city.windows >= arguments.min_windows].reset_index(drop=True)
    figure(city, city.locality + " (" + city.country + ")",
           f"Street audit and unmarked crossings, {c['n']} cities in {c['countries']} countries",
           f"× {c['ratio_per_10_points']:.2f} per 10 points (GEE, cities grouped by country, p < 0.001); "
           f"Spearman ρ = {c['spearman']:.2f}; cities with ≥ {arguments.min_windows} audited windows",
           arguments.output_dir / "audit_city", 10 + 4 * city.hours)


if __name__ == "__main__":
    main()
