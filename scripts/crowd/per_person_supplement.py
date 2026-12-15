"""Per-person rows of counted runs that the per-person table lacks, rebuilt from the runs' own details.

A few runs wrote per_person_results.csv before they had finished; the segments they completed afterwards have their
details JSON (in results_all.pkl "details") but no per-person rows, so the run each summary counted is missing from
the table for them. This script finds the segments whose counted run is not in the table (status missing in
scripts/crowd/counted_runs.py, and zero segments with stage 1 crossings and no row of any run),
takes the details of a run of that segment whose person decisions give the summary's counts, rebuilds the rows
exactly as the pipeline writes per_person_results.csv (CrowdAnalysisRunner._rebuild_tables), adds machine, run and
the location columns of the table, and writes them to a supplementary file next to the pickle. results_all.pkl is
not changed.

    uv run --no-project -p 3.12 --with 'pandas>=3' --with joblib --with numpy --with scikit-learn --with pyyaml \
        --with opencv-python-headless python scripts/crowd/per_person_supplement.py \
        ~/crowd-jaywalking-results/results_all.pkl paper_data/stats/summary_*.json \
        --output ~/crowd-jaywalking-results/per_person_supplement.csv
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "crowd"))
from counted_runs import counted_runs, load_summaries  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pickle", type=Path)
    parser.add_argument("summaries", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    from scripts.crowd.crowd_analysis import CrowdAnalysisRunner

    segments, runs_of = load_summaries(arguments.summaries)
    data = pd.read_pickle(arguments.pickle)
    table = data["per_person"]
    status = counted_runs(table, segments, runs_of)
    # counted run not in the table: segments with crossings (missing), and segments with stage 1 crossings but no
    # judged one whose run has no row at all (zero, no fallback)
    missing = {k for k, c in status.items() if c.status == "missing"
               or (c.status == "zero" and c.fallback is None and int(segments[k]["detected"]) > 0)}
    columns = ["continent", "country", "iso3", "city", "state"]
    location = table.drop_duplicates("video_key").set_index("video_id")[columns]
    location = location[~location.index.duplicated()]
    rows, found = [], {}
    for (machine, run, key), payload in sorted(data["details"].items()):
        if key not in missing or key in found or "result" not in payload:
            continue
        labels = Counter(d["label"] for d in payload["result"]["person_decisions"])
        s = segments[key]
        if (labels["JAYWALKING"], labels["COMPLIANT"]) != (int(s["jaywalking"]), int(s["compliant"])):
            continue
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / f"{key}.json").write_text(json.dumps(payload), encoding="utf-8")
            _, people = CrowdAnalysisRunner._rebuild_tables(SimpleNamespace(details=Path(folder)))
        frame = pd.DataFrame(people).assign(machine=machine, run=run)
        if int(frame.predicted_crossing.astype(bool).sum()) != int(s["detected"]):
            continue
        rows.append(frame)
        found[key] = (machine, run)
    out = pd.concat(rows, ignore_index=True)
    for column in location.columns:
        if column not in out or out[column].isna().all():
            out[column] = out.video_id.map(location[column])
    out = out[[c for c in table.columns if c in out.columns]]
    arguments.output.write_text(out.to_csv(index=False), encoding="utf-8")
    judged = out[out.jaywalking_label.isin(["JAYWALKING", "COMPLIANT"])].jaywalking_label.value_counts().to_dict()
    print(f"{len(found)} of {len(missing)} missing segments rebuilt from {sorted(set(found.values()))}: "
          f"{len(out)} rows, judged {judged}; not found: {sorted(missing - set(found))}")


if __name__ == "__main__":
    main()
