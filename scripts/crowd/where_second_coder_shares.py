"""Where unmarked crossings happen: the weighted shares by income group with the second coding model's codes.

The same estimator, sample, weights, bootstrap (whole countries, same seed and draws) and outcomes as the shares of
the primary coding model in scripts/crowd/where_analysis.py (shares_by_income.csv), on the crossings the second
model coded. Model-coded, not hand-checked. Writes shares_by_income_second_coder.csv.

    uv run --no-project -p 3.12 --with 'pandas>=3' --with statsmodels --with scipy \\
        python scripts/crowd/where_second_coder_shares.py --answers work/where/answers_all.csv \\
        --output-dir OUT
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from where_analysis import (D, DRAWS, ROOT, SECOND, SEED, WORDING, add_x, cluster_draws, load,  # noqa: E402
                            outcomes, provision, shares_by_income)
from full_precision import write_rows  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--answers", type=Path, required=True)
    p.add_argument("--items", type=Path, default=D / "main_sample_items.csv")
    p.add_argument("--sample", type=Path, default=D / "sample.csv")
    p.add_argument("--countries", type=Path, default=ROOT / "work/countries/A1_countries_qwen.csv",
                   help="provision of the primary audit model, as in where_analysis.py (used only to check that "
                        "every country has one, as there)")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--draws", type=int, default=DRAWS)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--full-precision-dir", type=Path,
                   help="also write the tables the manuscript reads, unrounded, into this "
                        "folder (the results root's full_precision/, not copied into docs/)")
    args = p.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    table = load(args.answers, args.items, args.sample)
    valid = table["error"] == ""
    sample = table[valid & table["item_id"].str.startswith("s") & (table["wording"] == WORDING)]
    second = sample[sample["model"] == SECOND].reset_index(drop=True)
    prov = provision(args.countries)
    rows = []
    for name, f in outcomes(second).items():
        frame = add_x(f.reset_index(drop=True), prov)
        rows += [{"outcome": name, "coding_model": SECOND, **r}
                 for r in shares_by_income(frame, cluster_draws(frame, args.draws, args.seed))]
    out = pd.DataFrame(rows)
    out.to_csv(args.output_dir / "shares_by_income_second_coder.csv", index=False)
    write_rows(args.full_precision_dir, "shares_by_income_second_coder.csv", rows)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
