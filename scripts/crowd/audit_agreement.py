"""Agreement of the two audit models on the windows both answered, and the windows file for the second model's models.

Writes `audit_gemma_agreement.json` (Cohen's kappa and raw agreement per coded item, shares without a facility,
facility classes cross-tabulated) and `audit_windows_both.csv` (the windows both models answered), with which
`audit_analysis.py` and Gemma's answers give `audit_models_gemma.json`:

    uv run --with pandas --with statsmodels --with scipy python scripts/crowd/audit_agreement.py \
        results/audit_windows.csv <qwen answers> <gemma answers> --output-dir docs
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from audit_analysis import read_answers  # noqa: E402
from exclusions import read_windows  # noqa: E402
from full_precision import keep, write_json  # noqa: E402

ITEMS = (("no_facility", "no_facility"), ("facility_classes", "facility"), ("demand", "demand"),
         ("needs_crossing", "needs_crossing"), ("urban", "urban"), ("wide_road", "wide_road"))


def kappa(a: pd.Series, b: pd.Series) -> dict:
    observed = float((a.values == b.values).mean())
    pa, pb = a.value_counts(normalize=True), b.value_counts(normalize=True)
    expected = float(sum(pa.get(k, 0) * pb.get(k, 0) for k in set(pa.index) | set(pb.index)))
    return {"kappa": keep((observed - expected) / (1 - expected), 3), "agreement": keep(observed, 3)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("windows", type=Path)
    parser.add_argument("qwen", type=Path)
    parser.add_argument("gemma", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("docs"))
    parser.add_argument("--windows-out", type=Path, help="where to write the windows both answered "
                                                         "(default: <output-dir>/audit_windows_both.csv)")
    parser.add_argument("--full-precision-dir", type=Path,
                        help="also write the tables the manuscript reads, unrounded, into this "
                             "folder (the results root's full_precision/, not copied into docs/)")
    args = parser.parse_args()
    windows = read_windows(args.windows)
    q, g = read_answers(windows, args.qwen), read_answers(windows, args.gemma)
    both = q.merge(g, on="clip_id", suffixes=("_q", "_g"))
    out = {"windows_both": len(both), "countries": int(both.country_q.nunique())}
    for name, column in ITEMS:
        out[name] = kappa(both[f"{column}_q"].astype(str), both[f"{column}_g"].astype(str))
    out["share_no_facility"] = {"qwen": keep(float(both.no_facility_q.mean()), 3),
                                "gemma": keep(float(both.no_facility_g.mean()), 3)}
    out["facility_crosstab_qwen_x_gemma"] = {f"{a}|{b}": int(n) for (a, b), n in
                                             both.groupby(["facility_q", "facility_g"]).size().items()}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "audit_gemma_agreement.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    write_json(args.full_precision_dir, "audit_gemma_agreement.json", out, indent=1)
    target = args.windows_out or args.output_dir / "audit_windows_both.csv"
    windows[windows.clip_id.isin(both.clip_id)].to_csv(target, index=False)
    print(json.dumps({k: v for k, v in out.items() if k != "facility_crosstab_qwen_x_gemma"}))


if __name__ == "__main__":
    main()
