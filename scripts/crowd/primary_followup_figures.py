"""Redrawn figures of the primary analysis: the unmarked share against streets with labels that cover no point and no
other label, and the label-error figure with four forms of error (scripts/crowd/primary_followup.py).

  unmarked_share_against_streets_labelled   as unmarked_share_against_streets; labels stacked with leader lines,
                          checked for overlap after layout.
  label_error_forms_a_to_d   beta and the slope in percentage points against the parameter of each form (A constant
                          sensitivity, B mechanism, C constant predictive value, D adverse), countries with controls
                          and localities within country; JAAD's estimates marked where a form has one.

    uv run --no-project -p 3.12 --with 'pandas>=3' --with statsmodels --with scipy --with matplotlib --with plotly \
        python scripts/crowd/primary_followup_figures.py --output-dir OUT [--jaad FILE]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.text import Text

sys.path.insert(0, str(Path(__file__).resolve().parent))

import primary_figures as pf  # noqa: E402
from primary_analysis import AUDITS, logit_h  # noqa: E402

plt, go, make_subplots = pf.plt, pf.go, pf.make_subplots
STACK = pf.POOREST + ["India"]
LOW = {"Brazil": 0.042, "Germany": 0.024, "United States": 0.0135}  # label heights, empty corner of the plot


def wilson(k: int, n: int) -> list:
    z = 1.959964
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [max(0.0, centre - half), min(1.0, centre + half)]


def stacked(ax, fh, t, uh, audit, i, lines) -> None:
    """Labels of the facility-poorest countries stacked at the left of their cluster, others in empty corners."""
    leader = dict(arrowstyle="-", lw=0.4, color="#666666", shrinkA=0, shrinkB=3)
    ax.annotate("u = s:\ncrossing at\nrandom moments", (0.24, 0.24), xytext=(0.165, 0.11), textcoords="data",
                fontsize=7, color="#555555", arrowprops=leader)
    ax.text(0.905, 0.075, lines[1][3].replace(", ", ",\n"), fontsize=7, color="#555555", ha="left")
    ax.text(0.985, 0.0045, lines[2][3], fontsize=7, color="#000000", ha="right")
    pts = {c: (float(t.s[t.country == c].iloc[0]), float(uh[t.index[t.country == c][0]])) for c in t.country}
    order = sorted(STACK, key=lambda c: -pts[c][1])
    ys = 1 / (1 + np.exp(-np.linspace(lg(0.985), lg(0.40), len(order))))
    for name, y in zip(order, ys):
        ax.annotate(name, pts[name], xytext=(0.66, y), textcoords="data", fontsize=7, ha="right", va="center",
                    arrowprops=leader)
    for name, y in LOW.items():
        ax.annotate(name, pts[name], xytext=(0.86, y), textcoords="data", fontsize=7, ha="left", va="center",
                    arrowprops=leader)
    ax.annotate("Japan", pts["Japan"], xytext=(-6, 0), textcoords="offset points", fontsize=7, ha="right",
                va="center")
    ax.annotate("Taiwan (u = 0)", pts["Taiwan"], xytext=(6, 0), textcoords="offset points", fontsize=7,
                ha="left", va="center")
    for name in STACK + list(LOW) + ["Japan", "Taiwan"]:
        fh.add_annotation(x=float(lg(pts[name][0])), y=float(lg(pts[name][1])), text=name, showarrow=True,
                          arrowhead=0, ax=-40, ay=-20, font=dict(size=10), row=1, col=i + 1)


def lg(p):
    return pf.lg(p)


def check_overlaps(fig, axes) -> None:
    """Report any text box that covers a marker or another text box (display coordinates, after layout)."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    problems = []
    for ax in axes:
        texts = [a for a in ax.texts if a.get_text()]
        boxes = [Text.get_window_extent(a, r).expanded(1.02, 1.05) for a in texts]  # text only, no leader
        pts = []
        for coll in ax.lines:
            if coll.get_marker() not in (None, "None", "") and coll.get_linestyle() in ("None", "", " "):
                xy = np.c_[np.asarray(coll.get_xdata(), float), np.asarray(coll.get_ydata(), float)]
                pts.append(ax.transData.transform(xy))
        pts = np.vstack(pts) if pts else np.empty((0, 2))
        rad = 3.2 * fig.dpi / 72 / 2
        for a, b in zip(texts, boxes):
            hit = ((pts[:, 0] > b.x0 - rad) & (pts[:, 0] < b.x1 + rad) & (pts[:, 1] > b.y0 - rad)
                   & (pts[:, 1] < b.y1 + rad)).sum()
            if hit:
                problems.append(f"{ax.get_title(loc='left')}: '{a.get_text()[:25]}' covers {hit} point(s)")
        for j in range(len(texts)):
            for k in range(j + 1, len(texts)):
                if boxes[j].overlaps(boxes[k]):
                    problems.append(f"{ax.get_title(loc='left')}: '{texts[j].get_text()[:20]}' and "
                                    f"'{texts[k].get_text()[:20]}' overlap")
    print("label overlap check:", problems or "none")


# ---------------------------------------------------------------- label forms

def jaad_marks(path: Path) -> dict:
    if not path.is_file():
        return {}
    j = json.loads(path.read_text())
    lx = j["label_x_designated"]
    nd_c, nd_j = lx["COMPLIANT"]["ND"], lx["JAYWALKING"]["ND"]
    se = nd_j / (nd_c + nd_j)
    view = j["label_x_designated_x_in_view"]
    none_c = sum(v for k, v in view.items() if k.startswith("COMPLIANT") and k.endswith("none in view"))
    none_j = sum(v for k, v in view.items() if k.startswith("JAYWALKING") and k.endswith("none in view"))
    in_view_c = sum(v for k, v in view.items() if k.startswith("COMPLIANT") and k.endswith("marking or light in view"))
    c_total = j["f_compliant_called_ND"]["n"]
    return {"A": [("JAAD designation", se, wilson(nd_j, nd_c + nd_j)),
                  ("JAAD scene", none_j / (none_c + none_j), wilson(none_j, none_c + none_j))],
            "C": [("JAAD designation", j["f_compliant_called_ND"]["estimate"], j["f_compliant_called_ND"]["wilson95"]),
                  ("JAAD scene", none_c / c_total, wilson(none_c, c_total))],
            "D": [("JAAD: 0 of %d wrong where a marking is in view (upper limit)" % in_view_c, 0.0,
                   wilson(0, in_view_c))]}


FORMS = {"A": ("A: constant sensitivity Se\n(specificity 1)", "Se, share of jaywalking\nlabelled jaywalking"),
         "B": ("B: mechanism, e1 (no JAAD estimate)\nsolid e0 = 0, dashed e0 = 0.05", "e1"),
         "C": ("C: constant predictive value f", "f, share of 'at a marking'\nlabels wrong"),
         "D": ("D: adverse, f0 (band: JAAD upper\nlimit where a marking is in view)", "f0")}
ROWS = (("country_controls", "beta", "β, countries\nwith controls"),
        ("within", "beta", "β, localities\nwithin country"),
        ("country_controls", "pp", "points per 10 points,\ncountries with controls"),
        ("within", "pp", "points per 10 points,\nlocalities within country"))


def label_error_forms(grid: pd.DataFrame, marks: dict, out: Path) -> None:
    fig, axes = plt.subplots(4, 4, figsize=(180 * pf.MM, 175 * pf.MM), constrained_layout=True, sharex="col")
    fh = make_subplots(rows=4, cols=4, horizontal_spacing=0.05, vertical_spacing=0.06,
                       subplot_titles=[FORMS[f][0].replace("\n", " ") if r == 0 else "" for r in range(4)
                                       for f in FORMS])
    for c, form in enumerate(FORMS):
        seconds = {"A": [1.0], "B": [0.0, 0.05]}.get(form, [np.nan])
        for r, (target, est, ylabel) in enumerate(ROWS):
            ax = axes[r, c]
            for audit, col in pf.AUDIT_COLOURS.items():
                for second, ls in zip(seconds, ("-", "--")):
                    g = grid[(grid.audit_model == audit) & (grid.form == form) & (grid.target == target)]
                    g = g[g.second.isna()] if np.isnan(second) else g[np.isclose(g.second, second)]
                    g = g.sort_values("parameter")
                    lab = audit.capitalize() if ls == "-" else None
                    ax.plot(g.parameter, g[est], color=col, ls=ls, lw=1.1, label=lab)
                    ax.fill_between(g.parameter, g[est + "_low"], g[est + "_high"], color=col, alpha=0.16, lw=0)
                    fh.add_trace(go.Scatter(x=g.parameter, y=g[est], mode="lines",
                                            name=f"{audit} {form} {second}", showlegend=False,
                                            line=dict(color=col, dash="solid" if ls == "-" else "dash")),
                                 row=r + 1, col=c + 1)
                    fh.add_trace(go.Scatter(x=np.r_[g.parameter, g.parameter[::-1]],
                                            y=np.r_[g[est + "_high"], g[est + "_low"][::-1]], fill="toself",
                                            line=dict(width=0), showlegend=False, hoverinfo="skip",
                                            fillcolor=pf.rgba(col, 0.16)), row=r + 1, col=c + 1)
            ax.axhline(0, color="#555555", lw=0.6, ls=":")
            if est == "beta":
                ax.axhline(1, color="#555555", lw=0.6, ls=":")
                if c == 0:
                    ax.text(0.98, 1.02, "β = 1", transform=ax.get_yaxis_transform(), fontsize=7, ha="right",
                            va="bottom", color="#555555")
                    ax.text(0.98, 0.02, "β = 0", transform=ax.get_yaxis_transform(), fontsize=7, ha="right",
                            va="bottom", color="#555555")
            for k, (lab, value, ci) in enumerate(marks.get(form, [])):
                ax.axvspan(ci[0], ci[1], color="#bbbbbb", alpha=0.35 if k == 0 else 0.2, lw=0, zorder=0)
                ax.axvline(value, color="#000000", lw=0.6, ls="-." if k == 0 else (0, (1, 1)))
            if r == 0:
                ax.set_title(FORMS[form][0], loc="left", fontsize=7)
            if r == 3:
                ax.set_xlabel(FORMS[form][1])
            if c == 0:
                ax.set_ylabel(ylabel)
            if form == "A":
                ax.set_xlim(1.0, 0.3)
            elif form == "B":
                ax.set_xlim(0, 0.95)
            else:
                ax.set_xlim(0, 0.5)
    h, lab = axes[0, 0].get_legend_handles_labels()
    h += [plt.Line2D([], [], color="#000000", lw=0.6, ls="-."),
          plt.Line2D([], [], color="#000000", lw=0.6, ls=(0, (1, 1)))]
    lab += ["JAAD, legal designation (grey: 95% interval)", "JAAD, marking or light in view"]
    fig.legend(h, lab, loc="outside lower center", ncol=4, frameon=False)
    fh.update_layout(width=1500, height=1300)
    pf.save(fig, fh, out, "label_error_forms_a_to_d")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    res = Path("work")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--grid", type=Path, help="label_forms_grid.csv (default: OUT/followup/)")
    parser.add_argument("--jaad", type=Path, default=res / "map/N_jaad_label_errors.json")
    parser.add_argument("--countries", default=str(res / "countries/A1_countries_{audit}.csv"))
    args = parser.parse_args()
    out = args.output_dir
    models = pd.read_csv(out / "primary_models.csv")
    tables = {}
    for audit in AUDITS:
        t = pd.read_csv(args.countries.format(audit=audit))
        t["u"] = t.unmarked / t.judged
        t["x"] = logit_h(t.none, t.windows)
        tables[audit] = t
    pf.share_against_streets(tables, models, out, placer=stacked, name="unmarked_share_against_streets_labelled",
                             ylim=(0.0008, 0.985), check=check_overlaps)
    marks = jaad_marks(args.jaad)
    print("JAAD marks:", json.dumps(marks) if marks else "file not found, no marks drawn")
    label_error_forms(pd.read_csv(args.grid or out / "followup" / "label_forms_grid.csv"), marks, out)


if __name__ == "__main__":
    main()
