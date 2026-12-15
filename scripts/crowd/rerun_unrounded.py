"""Run one command of the final-run driver again with its csv tables written at full precision, to settle a tie on a
value that its writer stores with six significant digits (pandas float_format "%.6g").

The command is read from the first line of the driver's log of that command (OUTPUT_ROOT/logs/NN_name.log); its
--output-dir is replaced by a new folder, the rules of the run are put in force as the driver did, and every
DataFrame.to_csv of the run writes without float_format. Nothing of the results root is changed.

    python scripts/crowd/rerun_unrounded.py --log OUTPUT_ROOT/logs/25_osm_provision_models.log \\
        --rules RULES.json --output-dir FOLDER

The value is then read from FOLDER (same file name, same row and column as in the results root).
"""
from __future__ import annotations

import argparse
import os
import runpy
import shlex
import sys
from pathlib import Path


def command(log: Path, output_dir: Path) -> list[str]:
    """The script and its arguments from the log's first line, with --output-dir replaced."""
    argv = shlex.split(log.read_text(encoding="utf-8").split("\n", 1)[0])[1:]
    if "--output-dir" not in argv:
        raise SystemExit(f"{log}: the command has no --output-dir")
    i = argv.index("--output-dir")
    argv[i + 1] = str(output_dir)
    return argv


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--log", type=Path, required=True)
    p.add_argument("--rules", type=Path, help="rules file of the run (default: configs/final_rules.json's flag)")
    p.add_argument("--output-dir", type=Path, required=True)
    a = p.parse_args()
    argv = command(a.log, a.output_dir.resolve())
    if a.rules:
        os.environ["CROWD_FINAL_RULES"] = str(a.rules.resolve())
    os.environ.setdefault("CROWD_FINAL_RULES_CACHE", str(a.log.resolve().parents[1] / "cache"))
    a.output_dir.mkdir(parents=True, exist_ok=True)
    import pandas as pd
    to_csv = pd.DataFrame.to_csv

    def unrounded(self, *args, **kwargs):
        kwargs.pop("float_format", None)
        return to_csv(self, *args, **kwargs)

    pd.DataFrame.to_csv = unrounded
    sys.argv = argv
    sys.path.insert(0, str(Path(argv[0]).parent))
    runpy.run_path(argv[0], run_name="__main__")


if __name__ == "__main__":
    main()
