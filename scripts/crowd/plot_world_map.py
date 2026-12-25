"""World maps of jaywalking and of streets without a crossing, countries in four groups of equal size.

  world_map_jaywalking_and_streets   top: unmarked share of judged crossings (u); middle: share of audited street
                         windows without a crossing facility (s, one audit model); the 67 countries are ranked on each
                         and cut into four groups, with the same four colours on both maps. Bottom: mean unmarked
                         share of the countries in each group of streets. Countries without data are grey. png, pdf
                         and html with Plotly embedded; the values of every country and group are printed.

    uv run --no-project -p 3.12 --with 'pandas>=3' --with plotly --with kaleido \
        python scripts/crowd/plot_world_map.py --countries work/countries/A1_countries_{audit}.csv --output-dir OUT
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

sys.path.insert(0, str(Path(__file__).resolve().parent))

from figure_files import save_plotly  # noqa: E402

GROUPS = ["Lowest", "Low", "High", "Highest"]
COLOURS = ["#FFE08A", "#FDA23F", "#DE4A26", "#7F0A24"]  # light to dark, so the order survives greyscale
NO_DATA = "#E6E6E6"
SMALL = ["SGP", "HKG"]  # too small to see on a world map: drawn as a dot as well
NAME = "world_map_jaywalking_and_streets"


def grouped(countries: pd.DataFrame, iso: pd.DataFrame) -> pd.DataFrame:
    """One row per country with u, s and its group (0 to 3) on each; ties are broken by the order of the table."""
    t = countries[["country", "unmarked", "judged", "none", "windows"]].merge(iso, on="country", how="left")
    if t.iso3.isna().any():
        raise ValueError(f"no ISO code: {sorted(t.country[t.iso3.isna()])}")
    t["u"], t["s"] = t.unmarked / t.judged, t.none / t.windows
    for column in ("u", "s"):
        t[f"group_{column}"] = pd.qcut(t[column].rank(method="first"), 4, labels=False)
    return t


def percent(value: float) -> str:
    """Share as a whole percentage; shares under 10% keep one decimal."""
    return f"{100 * value:.1f}%" if 0 < value < 0.0995 else f"{100 * value:.0f}%"


def add_map(figure: go.Figure, t: pd.DataFrame, column: str, what: str, row: int) -> None:
    """One map: a trace per group, so that the legend names the groups and their range."""
    for g, (group, colour) in enumerate(zip(GROUPS, COLOURS)):
        d = t[t[f"group_{column}"] == g]
        label = f"{group} ({percent(d[column].min())} to {percent(d[column].max())})"
        hover = [f"{c}: {percent(v)} {what}" for c, v in zip(d.country, d[column])]
        figure.add_trace(go.Choropleth(
            locations=d.iso3, z=[g] * len(d), zmin=0, zmax=3, colorscale=[[0, colour], [1, colour]], showscale=False,
            text=hover, hoverinfo="text", marker_line=dict(color="white", width=0.4)), row=row, col=1)
        dots = d[d.iso3.isin(SMALL)]
        figure.add_trace(go.Scattergeo(
            locations=dots.iso3, mode="markers", showlegend=False, hoverinfo="skip",
            marker=dict(size=7, color=colour, line=dict(color="white", width=0.8))), row=row, col=1)
        figure.add_trace(go.Scattergeo(
            lon=[None], lat=[None], mode="markers", name=label, legend="legend" if row == 1 else "legend2",
            marker=dict(size=13, color=colour, symbol="square")), row=row, col=1)


def draw(t: pd.DataFrame) -> go.Figure:
    figure = make_subplots(
        rows=3, cols=1, row_heights=[0.42, 0.42, 0.16], vertical_spacing=0.045,
        specs=[[{"type": "geo"}], [{"type": "geo"}], [{"type": "xy"}]],
        subplot_titles=["<b>How often people jaywalk</b>", "<b>How often streets have no crossing</b>",
                        "<b>Of every 100 people crossing, how many jaywalk</b>"])
    add_map(figure, t, "u", "of crossings unmarked", 1)
    add_map(figure, t, "s", "of street views without a crossing", 2)
    figure.add_trace(go.Scattergeo(lon=[None], lat=[None], mode="markers", name="No data", legend="legend",
                                   marker=dict(size=13, color=NO_DATA, symbol="square")), row=1, col=1)
    means = t.groupby("group_s").u.mean()
    figure.add_trace(go.Bar(
        x=[100 * means[g] for g in range(4)],
        y=GROUPS,
        orientation="h", marker_color=COLOURS, text=[f"{100 * means[g]:.0f}" for g in range(4)],
        textposition="outside", cliponaxis=False, showlegend=False, hoverinfo="x"), row=3, col=1)
    figure.update_geos(projection_type="natural earth", resolution=50, showframe=False, showcoastlines=False,
                       showcountries=True, countrycolor="white", countrywidth=0.4, showland=True, landcolor=NO_DATA,
                       showocean=False, showlakes=False, lataxis_range=[-56, 78], lonaxis_range=[-170, 180])
    figure.update_xaxes(visible=False, range=[0, 62], row=3, col=1)
    figure.update_yaxes(autorange="reversed", showline=False, ticks="", automargin=False, row=3, col=1)
    figure.update_xaxes(domain=[0.36, 1], row=3, col=1)
    figure.add_annotation(text="Countries grouped by how often<br>streets have no crossing:", x=0, y=0.075,
                          xref="paper", yref="paper", xanchor="left", yanchor="middle", align="left",
                          showarrow=False, font=dict(size=14))
    legend = dict(x=0.0, xanchor="left", yanchor="bottom", bgcolor="rgba(255,255,255,0)", font=dict(size=13),
                  itemsizing="constant")
    figure.update_layout(template="simple_white", width=900, height=1010, bargap=0.25,
                         margin=dict(l=10, r=10, t=30, b=10), font=dict(family="Arial, sans-serif", size=14),
                         legend=dict(y=0.625, **legend), legend2=dict(y=0.205, **legend))
    return figure


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--countries", default="work/countries/A1_countries_{audit}.csv")
    parser.add_argument("--audit", default="qwen", help="audit model of the street shares")
    parser.add_argument("--mapping", type=Path, default=Path("mapping.csv"), help="country names and ISO codes")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    iso = pd.read_csv(args.mapping, usecols=["country", "iso3"]).drop_duplicates("country")
    t = grouped(pd.read_csv(args.countries.format(audit=args.audit)), iso)
    figure = draw(t)
    save_plotly(figure, args.output_dir / f"{NAME}.png", scale=2)
    figure.write_html(args.output_dir / f"{NAME}.html", include_plotlyjs=True)
    print(f"World map groups ({len(t)} countries, street shares of the {args.audit} audit):")
    for g, d in t.groupby("group_s"):
        print(f"  streets without a crossing, {GROUPS[g].lower()} ({percent(d.s.min())} to {percent(d.s.max())}, "
              f"{len(d)} countries): mean unmarked share {100 * d.u.mean():.1f}%, "
              f"median {100 * d.u.median():.1f}%")
    same = (t.group_u == t.group_s).sum()
    near = ((t.group_u - t.group_s).abs() <= 1).sum()
    print(f"  countries in the same group on both maps: {same}; in the same or the next group: {near}")
    for r in t.sort_values("u").itertuples():
        print(f"  {r.country}: unmarked share {percent(r.u)} ({GROUPS[r.group_u].lower()}), streets without a "
              f"crossing {percent(r.s)} ({GROUPS[r.group_s].lower()})")


if __name__ == "__main__":
    main()
