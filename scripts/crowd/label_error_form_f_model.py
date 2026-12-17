"""Label-error form F (error in the audit's "no facility" label) in the locality multilevel model.

The model of locality_multilevel.py with the audit's misclassification in its measurement part: the windows of an
audited segment are Binomial(windows, Se s + (1 - Sp)(1 - s)), s the true share without a facility, Se =
P(model none | none), Sp = P(model facility | facility). Everything else (outcome part, priors, chains, seed, centre)
is that script's primary specification (outcome binomial, predictor "none", default priors). Reported: the between-
and within-country odds ratios per 10 points of the true share, with 95% intervals, the diagnostics and the time;
beside them the uncorrected values of the same model from that script's J_multilevel.json (--reference).

One cell (Se, Sp) per call, one output file per cell; Se and Sp are scalars here (rates per unit are accepted by the
model for a run by thirds of the units).

    uv run --no-project -p 3.12 --with 'pandas>=3' --with statsmodels --with scipy --with numpyro --with jax \
        python scripts/crowd/label_error_form_f_model.py --se 0.95 --sp 1.0 --audit-model qwen \
        --windows W --summaries S... --output-dir OUT [--reference J_multilevel.json]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from locality_multilevel import (PRIORS, SEED, build, diagnostics, fit, interval, load_segments,  # noqa: E402
                                 load_windows, ratio)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--se", type=float, required=True)
    parser.add_argument("--sp", type=float, required=True)
    parser.add_argument("--audit-model", default="qwen")
    parser.add_argument("--windows", type=Path, default=Path("results/audit_windows.csv"))
    parser.add_argument("--summaries", nargs="+", type=Path,
                        default=sorted(Path("run_summaries").glob("summary_*.json")))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--reference", type=Path, help="J_multilevel.json of locality_multilevel.py")
    parser.add_argument("--warmup", type=int, default=1000)
    parser.add_argument("--draws", type=int, default=1000)
    args = parser.parse_args()
    if args.se + args.sp <= 1:
        raise SystemExit("Se + Sp must exceed 1")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    segments = load_segments(args.summaries)
    d = build(segments, load_windows(args.windows, args.audit_model), "none")
    rates = {"se": args.se, "sp": args.sp}
    mcmc, seconds = fit(d, SEED, args.warmup, args.draws, outcome="binomial", provision=True, prior="default",
                        rates=rates)
    s = {k: np.asarray(v) for k, v in mcmc.get_samples().items()}
    out = {"form": "F", "se": args.se, "sp": args.sp, "audit_model": args.audit_model,
           "specification": "locality_multilevel.py primary (binomial outcome, predictor none, default priors) with "
                            "the audit windows ~ Binomial(n, Se s + (1 - Sp)(1 - s))",
           "localities": d["n_localities"], "countries": d["n_countries"], "audited_segments": d["n_segments"],
           "between_per_10_points": ratio(s["b_between"]), "within_per_10_points": ratio(s["b_within"]),
           "sigma": {k: interval(s[k]) for k in ("su", "sv", "sa", "se", "sg")},
           "diagnostics": diagnostics(mcmc), "seconds": round(seconds, 1), "minutes": round(seconds / 60, 2),
           "settings": {"seed": SEED, "chains": 4, "warmup": args.warmup, "draws": args.draws,
                        "priors": PRIORS["default"]}}
    if args.reference and args.reference.is_file():
        ref = json.loads(args.reference.read_text())[args.audit_model]["primary"]
        out["uncorrected"] = {k: ref[k] for k in ("between_per_10_points", "within_per_10_points", "seconds")}
    name = f"form_f_model_{args.audit_model}_se{args.se:g}_sp{args.sp:g}.json"
    (args.output_dir / name).write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("se", "sp", "between_per_10_points", "within_per_10_points", "minutes")}),
          flush=True)


if __name__ == "__main__":
    main()
