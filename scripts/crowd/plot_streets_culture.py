"""Figure for streets or culture (scripts/crowd/streets_or_culture.py): what explains the difference between countries.

(a) Share of the explained variance of the log rate of unmarked crossings per factor (Shapley decomposition).
(b) Each country's unmarked crossings over the number its streets predict (negative binomial on the audit alone),
    against societal trust, coloured by whether crossing away from a crossing is a statutory offence.
PNG and an interactive HTML (Plotly embedded).

    uv run --with pandas --with matplotlib --with plotly python scripts/crowd/plot_streets_culture.py \
        --output-dir docs/images
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from figure_files import save_matplotlib  # noqa: E402

NAMES = {"streets": "Missing crossings (audit)", "income": "GDP per capita", "road_deaths": "Road deaths",
         "trust": "Societal trust", "urbanisation": "Urban share"}
BAR = "#2a6fbb"
LAW = {"Statutory offence": "#2a6fbb", "Regulated or not an offence": "#d97a1e", "No rule set": "#9a9a9a"}
LABELS = {"Denmark", "Singapore", "New Zealand", "Australia", "Ireland", "Algeria", "Gambia", "Argentina", "Canada",
          "Estonia", "Norway", "Japan", "Bangladesh", "India", "Czechia", "Indonesia"}


def law_group(row) -> str:
    if pd.isna(row.illegal):
        return "No rule set"
    return "Statutory offence" if row.illegal == 1 else "Regulated or not an offence"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--report", type=Path, default=Path("docs/streets_or_culture.json"))
    parser.add_argument("--countries", type=Path, default=Path("docs/streets_or_culture_countries.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("docs/images"))
    arguments = parser.parse_args()
    report = json.loads(arguments.report.read_text(encoding="utf-8"))
    split = report["variance_split"]
    shares = pd.Series(split["ols_shapley_share_of_explained"]).sort_values()
    total = split["ols_r2_all_five"]
    data = pd.read_csv(arguments.countries).dropna(subset=["trust_pct"])
    data = data[data.observed_over_expected > 0]
    data["law"] = data.apply(law_group, axis=1)
    data["shown"] = data.country.replace({"Gambia": "The Gambia"})
    out = arguments.output_dir / "streets_or_culture"

    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 5.4), dpi=200, gridspec_kw={"width_ratios": [1, 1.5]})
    names = [NAMES[k] for k in shares.index]
    left.barh(names, 100 * shares.values, color=BAR, height=0.55)
    for k, v in enumerate(shares.values):
        left.text(100 * v + 0.8, k, f"{100 * v:.0f}%", va="center", fontsize=9, color="0.2")
    left.set_xlabel(f"Share of the explained variance (%; all five explain {100 * total:.0f}%)")
    left.set_xlim(0, 100 * shares.max() + 9)
    left.set_title("(a) What explains the differences between countries", loc="left", fontsize=11)
    for side in ("top", "right"):
        left.spines[side].set_visible(False)
        right.spines[side].set_visible(False)
    right.axhline(1, color="0.55", lw=1, ls="--", zorder=1)
    for group, colour in LAW.items():
        part = data[data.law == group]
        right.scatter(part.trust_pct, part.observed_over_expected, s=38, color=colour, edgecolor="white",
                      linewidth=0.7, label=group, zorder=3)
    for _, row in data[data.country.isin(LABELS)].iterrows():
        right.annotate(row.shown, (row.trust_pct, row.observed_over_expected), xytext=(4, 2),
                       textcoords="offset points", fontsize=7.5, color="0.25")
    right.set_yscale("log")
    right.set_yticks([0.1, 0.25, 0.5, 1, 2, 4])
    right.set_yticklabels(["0.1", "0.25", "0.5", "1", "2", "4"])
    right.set_xlabel("Most people can be trusted (%)")
    right.set_ylabel("Unmarked crossings / predicted from the streets")
    right.set_title("(b) Above or below what the streets predict", loc="left", fontsize=11)
    right.legend(frameon=False, fontsize=8.5, loc="lower right")
    right.grid(axis="y", color="0.92", lw=0.6)
    fig.tight_layout()
    save_matplotlib(fig, out.with_suffix(".png"))
    plt.close(fig)

    page = make_subplots(rows=1, cols=2, column_widths=[0.4, 0.6], horizontal_spacing=0.12,
                         subplot_titles=("(a) What explains the differences between countries",
                                         "(b) Above or below what the streets predict"))
    page.add_trace(go.Bar(x=100 * shares.values, y=names, orientation="h", marker_color=BAR, showlegend=False,
                          text=[f"{100 * v:.0f}%" for v in shares.values], textposition="outside",
                          hovertemplate="%{y}: %{x:.0f}% of the explained variance<extra></extra>"), 1, 1)
    for group, colour in LAW.items():
        part = data[data.law == group]
        page.add_trace(go.Scatter(
            x=part.trust_pct, y=part.observed_over_expected, mode="markers", name=group,
            marker={"size": 9, "color": colour, "line": {"color": "white", "width": 1}}, text=part.shown,
            hovertemplate="%{text}<br>trust %{x:.0f}%<br>%{y:.2f} x the streets' prediction<extra></extra>"), 1, 2)
    page.add_hline(y=1, line={"color": "#8c8c8c", "dash": "dash", "width": 1}, row=1, col=2)
    page.update_xaxes(title_text=f"Share of the explained variance (%; all five explain {100 * total:.0f}%)",
                      row=1, col=1)
    page.update_xaxes(title_text="Most people can be trusted (%)", row=1, col=2)
    page.update_yaxes(type="log", title_text="Unmarked crossings / predicted from the streets", row=1, col=2)
    page.update_layout(template="simple_white", height=520, width=1250, legend={"x": 0.75, "y": 0.05},
                       title="Streets and wealth, not trust or the law")
    page.write_html(out.with_suffix(".html"), include_plotlyjs=True)
    print("wrote", out.with_suffix(".png"), out.with_suffix(".html"), len(data), "countries in (b)",
          np.round(shares, 3).to_dict())


if __name__ == "__main__":
    main()
