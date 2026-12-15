"""Bound on the where shares for the final unmarked crossings that lie outside the where sample's frame.

The sample was drawn from the unmarked crossings of the data release (scripts/crowd/where_sample.py); with the rules
of the final data in force some final unmarked crossings are not in that frame (final_data.py part coverage,
where_frame_by_country.csv: per country the final unmarked count N_c and those outside the frame O_c). The coded
sample stands for the N_c - O_c crossings in the frame. Whatever the O_c crossings are, the country's share among all
N_c lies between (1 - f_c) p_c and (1 - f_c) p_c + f_c, f_c = O_c / N_c, with p_c the sample's share. Applied per coded
crossing (y -> (1 - f_c) y, and + f_c), with the weights of where_analysis.py, this gives the range of each weighted
share, pooled and by income group, for both coding models. Descriptive bound, no sampling error.

    uv run --no-project -p 3.12 --with 'pandas>=3' --with statsmodels --with scipy python \\
        scripts/crowd/where_frame_bound.py --answers A --items I --sample S --frame F --output-dir OUT
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from full_precision import keep, write_rows  # noqa: E402
from where_analysis import D, INCOME, PRIMARY, SECOND, WORDING, load, outcomes, weighted_share  # noqa: E402


def bounds(frame: pd.DataFrame, f: pd.Series) -> list[dict]:
    """Rows (income_group, n, countries, estimate, low, high, shift_down, shift_up) of the weighted share; frame has
    y, weight, country, wb_income_group; f is the share outside the frame by country."""
    share = frame["country"].map(f).fillna(0.0).to_numpy(float)
    y, w = frame["y"].to_numpy(float), frame["weight"].to_numpy(float)
    rows = []
    for group in [*INCOME, "all"]:
        m = np.ones(len(frame), bool) if group == "all" else (frame["wb_income_group"] == group).to_numpy()
        if not m.any():
            continue
        est = weighted_share(y[m], w[m])
        low = weighted_share((1 - share[m]) * y[m], w[m])
        high = weighted_share((1 - share[m]) * y[m] + share[m], w[m])
        rows.append({"income_group": group, "n": int(m.sum()), "countries": int(frame.loc[m, "country"].nunique()),
                     "estimate": est, "low": low, "high": high, "points_down": 100 * (est - low),
                     "points_up": 100 * (high - est), "points_max": 100 * max(est - low, high - est)})
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--answers", type=Path, required=True)
    p.add_argument("--items", type=Path, default=D / "main_sample_items.csv")
    p.add_argument("--sample", type=Path, default=D / "sample.csv")
    p.add_argument("--frame", type=Path, required=True, help="final_data/where_frame_by_country.csv")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--full-precision-dir", type=Path, help="also write the table unrounded into this folder")
    args = p.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    fr = pd.read_csv(args.frame)
    f = pd.Series((fr.outside_frame / fr.final_unmarked).to_numpy(), index=fr.country.to_numpy())
    table = load(args.answers, args.items, args.sample)
    valid = table["error"] == ""
    sample = table[valid & table["item_id"].str.startswith("s") & (table["wording"] == WORDING)]
    rows = []
    for model in (PRIMARY, SECOND):
        coded = sample[sample["model"] == model].reset_index(drop=True)
        for name, frame in outcomes(coded).items():
            rows += [{"outcome": name, "coding_model": model, **r} for r in bounds(frame.reset_index(drop=True), f)]
    rows = [{k: keep(v, 4) if isinstance(v, float) else v for k, v in r.items()} for r in rows]
    write_rows(args.full_precision_dir, "where_frame_bound.csv", rows)
    out = pd.DataFrame(rows)
    out.to_csv(args.output_dir / "where_frame_bound.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
