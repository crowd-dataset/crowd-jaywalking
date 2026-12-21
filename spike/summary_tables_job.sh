#!/bin/sh
# CPU job on Spike for analyses of summary tables (run inside the pod, from the unpacked bundle folder).
# The bundle (spike/submit_summary_tables.sh) holds scripts/crowd/, configs/, mapping.csv, in/ (the input tables) and
# commands.txt (one analysis command per line, run with the pinned environment below). Outputs go to $OUT; the last
# line of the log is SUMMARY_DONE or SUMMARY_FAILED.
set -u
OUT=$1
mkdir -p "$OUT"
export UV_CACHE_DIR=/tmp/uv-cache UV_PYTHON_INSTALL_DIR=/tmp/uv-python OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  MKL_NUM_THREADS=1 MPLBACKEND=Agg OUT
status=0
while IFS= read -r line; do
  [ -n "$line" ] || continue
  echo "$(date '+%F %T') $line"
  eval "nice -n 10 uv run --no-project -p 3.12.13 --with pandas==3.1.2 --with statsmodels==0.15.0 \
    --with scipy==1.18.1 --with numpy==2.5.5 --with plotly==7.2.0 --with matplotlib==3.11.2 python $line" || status=1
done < commands.txt
tar -czf "$OUT.tgz" -C "$OUT" .
if [ "$status" = 0 ]; then echo SUMMARY_DONE; else echo SUMMARY_FAILED; fi
