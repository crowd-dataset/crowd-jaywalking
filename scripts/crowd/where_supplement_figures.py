"""Two supplementary figures drawn from results already computed; no estimate is made here.

1. where_not_on_road: per country, the share of the sampled unmarked crossings that two vision-language models
   coded as not on a road (car park, yard, square), against provision (share of audited street windows with a
   crossing facility, Qwen audit). Left: primary coding model; right: second coding model. Model-coded, not
   hand-checked. Inputs: the country table of the where-analysis (n per country, provision, income group) and the
   per-country shares of both coding models written by where_correction.py.
2. spacing_linear: localities' unmarked share against the spacing of formal crossings (road length per marked or
   signalised crossing node within 5 km), with the within-country curve of the linear model for the typical
   country and its 90% band, as written by crossing_spacing.py. The points are raw locality shares and still carry
   between-country differences in level that the within-country curve removes.

    uv run --no-project -p 3.12 --with 'pandas>=3' --with statsmodels --with scipy --with matplotlib --with plotly \
        python scripts/crowd/where_supplement_figures.py --output-dir work/manuscript_figures
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import primary_figures as pf  # noqa: E402
from crossing_spacing import INCOME_ORDER, spacing_m  # noqa: E402
from osm_provision_models import keep_multi, locality_table, mapping_population, with_x  # noqa: E402

plt, go, make_subplots = pf.plt, pf.go, pf.make_subplots
ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "work"
COLOURS = dict(zip(INCOME_ORDER, ["#D55E00", "#E69F00", "#56B4E9", "#0072B2"]))  # Okabe-Ito
SHORT = dict(zip(INCOME_ORDER, ["Low income", "Lower middle", "Upper middle", "High income"]))
CODERS = {"primary coding model": "Qwen3.8-27B coding", "second coding model": "Gemma 4 31B coding"}


def not_on_road(out: Path, where: Path = RES / "where") -> None:
    ct = pd.read_csv(where / "analysis_all/country_not_a_road.csv")
    shares = pd.read_csv(where / "correction/correction_country_shares.csv")
    fig, axes = plt.subplots(1, 2, figsize=(180 * pf.MM, 75 * pf.MM), sharey=True, constrained_layout=True)
    html = make_subplots(rows=1, cols=2, subplot_titles=list(CODERS.values()), shared_yaxes=True)
    for k, (coder, title) in enumerate(CODERS.items()):
        f = shares[shares.coder == coder][["country", "f_not_on_road"]]
        d = ct.merge(f, on="country", how="inner")
        ax = axes[k]
        for group in INCOME_ORDER:
            g = d[d.wb_income_group == group]
            ax.scatter(100 * g.provision, 100 * g.f_not_on_road, s=g.n * 0.9, color=COLOURS[group], alpha=0.8,
                       edgecolor="white", linewidth=0.4, label=f"{SHORT[group]} ({len(g)})")
            html.add_trace(go.Scatter(
                x=100 * g.provision, y=100 * g.f_not_on_road, mode="markers", name=SHORT[group],
                legendgroup=group, showlegend=k == 0, text=g.country, customdata=g.n,
                hovertemplate="%{text}<br>provision %{x:.1f}%<br>not on a road %{y:.1f}%"
                              "<br>%{customdata} sampled<extra></extra>",
                marker=dict(size=np.sqrt(g.n) * 2, color=COLOURS[group], opacity=0.8)), row=1, col=k + 1)
        ax.set_title(title, loc="left")
        ax.set_xlabel("Audited street windows with a crossing facility (%)")
        html.update_xaxes(title_text="Audited street windows with a crossing facility (%)", row=1, col=k + 1)
    axes[0].set_ylabel("Sampled unmarked crossings coded not on a road (%)")
    html.update_yaxes(title_text="Coded not on a road (%)", row=1, col=1)
    legend = axes[0].legend(frameon=False, loc="upper left")
    for handle in legend.legend_handles:
        handle.set_sizes([18])
    pf.save(fig, html, out, "where_not_on_road")


def spacing(out: Path, osm_path: Path = RES / "map/D_osm_locality_measures.csv",
            localities: Path = RES / "localities/J_localities_primary_qwen.csv",
            measures: Path = RES / "country_measures/country_measures.csv",
            spacing_dir: Path = RES / "spacing") -> None:
    osm = pd.read_csv(osm_path)
    d = keep_multi(with_x(locality_table(osm, localities, mapping_population(ROOT / "mapping.csv"), 5)))
    d = d.merge(pd.read_csv(measures)[["country", "wb_income_group"]], on="country", how="left")
    d["spacing_m"] = spacing_m(d.xo)
    cv = pd.read_csv(spacing_dir / "spacing_curve.csv")
    cv = cv[(cv["shape"] == "linear") & cv.inside_p5_p95.astype(bool)].sort_values("spacing_m")
    p5, p95 = cv.spacing_m.min(), cv.spacing_m.max()
    fig, ax = plt.subplots(figsize=(120 * pf.MM, 80 * pf.MM), constrained_layout=True)
    html = go.Figure()
    for group in list(INCOME_ORDER) + [None]:
        g = d[d.wb_income_group.isna()] if group is None else d[d.wb_income_group == group]
        if g.empty:
            continue
        colour, label = ("#999999", "not classified") if group is None else (COLOURS[group], SHORT[group])
        ax.scatter(g.spacing_m, g.u, s=1 + 0.25 * g.judged, color=colour, alpha=0.45, linewidth=0,
                   label=f"{label} ({len(g)})")
        html.add_trace(go.Scatter(x=g.spacing_m, y=g.u, mode="markers", name=label, text=g.country,
                                  marker=dict(size=2 + 0.9 * np.sqrt(g.judged), color=colour, opacity=0.45)))
    ax.fill_between(cv.spacing_m, cv.low, cv.high, color="#000000", alpha=0.15, linewidth=0)
    ax.plot(cv.spacing_m, cv.share, color="#000000", lw=1.2,
            label=f"linear model, typical country ({cv.typical_country.iloc[0]})")
    html.add_trace(go.Scatter(x=cv.spacing_m, y=cv.share, mode="lines", line=dict(color="#000000"),
                              name="linear model, typical country"))
    for v in (p5, p95):
        ax.axvline(v, color="#777777", lw=0.5, ls=":")
    ax.set_xscale("log")
    ax.set_xlim(50, 4e6)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("Road length per marked or signalised crossing node within 5 km (m), log scale")
    ax.set_ylabel("Unmarked share of judged crossings")
    legend = ax.legend(frameon=False, loc="upper left", fontsize=6)
    for handle in legend.legend_handles[:-1]:
        handle.set_sizes([14])
    html.update_xaxes(type="log", title_text="Road length per formal crossing node within 5 km (m)")
    html.update_yaxes(title_text="Unmarked share of judged crossings")
    pf.save(fig, html, out, "spacing_linear")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--where", type=Path, default=RES / "where",
                        help="folder with analysis_all/ and correction/ of the where analysis")
    parser.add_argument("--osm", type=Path, default=RES / "map/D_osm_locality_measures.csv")
    parser.add_argument("--localities", type=Path, default=RES / "localities/J_localities_primary_qwen.csv")
    parser.add_argument("--measures", type=Path, default=RES / "country_measures/country_measures.csv")
    parser.add_argument("--spacing", type=Path, default=RES / "spacing", help="folder with spacing_curve.csv")
    args = parser.parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    not_on_road(out, args.where)
    spacing(out, args.osm, args.localities, args.measures, args.spacing)


if __name__ == "__main__":
    main()
