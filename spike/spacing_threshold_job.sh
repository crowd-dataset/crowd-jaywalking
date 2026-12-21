#!/bin/sh
# CPU job on Spike: scripts/crowd/spacing_threshold.py on the summary tables in the bundle (BUNDLE: a tar with
# scripts/crowd/, configs/, mapping.csv and in/ = the OSM locality measures, the locality table and the map
# analysis' country tables). Python and packages pinned to the versions of the laptop run. Outputs go to a new folder
# on the volume and are copied to alam-spacing-threshold/$JOB_NAME/ in the bucket; the log ends with SPACING_DONE or
# SPACING_FAILED, and the job exits non-zero on failure.
set -u
WORK=/mnt/globalwalk/crowd-jaywalking
OUT=$WORK/spacing_threshold/$JOB_NAME
# the pod user cannot write into alam-jobs/ (read-only for it); it makes its own alam-* folder in the bucket
BUCKET_OUT=/mnt/globalwalk/bucket/external-bucket/alam-spacing-threshold/$JOB_NAME
# everything is printed (runai logs show it) and kept in the bucket folder
mkdir -p "$BUCKET_OUT" || { echo "cannot make $BUCKET_OUT"; exit 1; }
LOG=$BUCKET_OUT/job.log
fail() { echo "$(date '+%F %T') $1" | tee -a "$LOG"; echo "SPACING_FAILED" | tee -a "$LOG"; exit 1; }
echo "$(date '+%F %T') start $JOB_NAME as $(id -un), $(nproc) cores, $(uv --version 2>&1)" | tee -a "$LOG"
mkdir -p "$OUT" || fail "cannot make $OUT"
B=/tmp/b
mkdir -p "$B" && tar -xf "$BUNDLE" -C "$B" 2>/dev/null || fail "cannot unpack the bundle"
EXTRA=${EXTRA:-}
cd "$B" || fail "no bundle folder"
export UV_CACHE_DIR=/tmp/uv-cache UV_PYTHON_INSTALL_DIR=/tmp/uv-python OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  MKL_NUM_THREADS=1 MPLBACKEND=Agg
nice -n 10 uv run --no-project -p 3.12.13 --with pandas==3.1.2 --with statsmodels==0.15.0 --with scipy==1.18.1 \
  --with numpy==2.5.5 --with plotly==7.2.0 --with matplotlib==3.11.2 \
  python scripts/crowd/spacing_threshold.py --osm in/D_osm_locality_measures.csv \
  --localities in/J_localities_primary_qwen.csv --country-table "in/D_countries_{audit}.csv" \
  --mapping mapping.csv --output-dir "$OUT" $EXTRA 2>&1 | tee "$OUT/spacing_threshold.log" | tee -a "$LOG"

cp "$OUT"/* "$BUCKET_OUT/" || fail "cannot copy the outputs to the bucket"
[ -s "$OUT/spacing_threshold.csv" ] || fail "spacing_threshold.py wrote no table"
echo "$(date '+%F %T') SPACING_DONE" | tee -a "$LOG"
