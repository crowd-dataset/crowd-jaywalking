#!/bin/bash
# GPU job on Spike: the redrawn pictures of sampled crossings are put beside the kept ones
# (spike/where_redraw_assemble.py, copies only) and coded with the frozen wording by spike/where_main_job.sh,
# unchanged: its item lists are the redrawn rows only (main_sample_items.csv, audit_prompt_300.csv) and an empty
# JAAD list. Output as that job's: answers_table.csv in alam-where/$JOB.tar; also missing.csv of the assembly.
# Exit non-zero when an answer is missing (where_main_job.sh) or when a redrawn crossing has no pictures without a
# reason given by the redraw job (items the redraw job lists as not shown are reported in missing.csv, not a failure).
set -u
WORK=/mnt/globalwalk/crowd-jaywalking
JOB=${RUNAI_JOB_NAME:-${JOB_NAME:-local}}
W=$WORK/where/$JOB
L=$WORK/where/$JOB-bundle
mkdir -p "$WORK/logs" "$L" "$W/frames"
echo "$(date "+%F %T") job $JOB: assembling from $REDRAW" >> "$WORK/logs/$JOB.log"
cp "$BUNDLE"/where_prompt.py "$BUNDLE"/where_client.py "$BUNDLE"/where_audit_client.py "$BUNDLE"/where_main_job.sh "$L/"
"$WORK/audit/serve-venv/bin/python" "$BUNDLE/where_redraw_assemble.py" "$REDRAW" "$WORK/where/sample_frames" \
  "$BUNDLE" "$L" >> "$WORK/logs/$JOB.log" 2>&1 || { echo "assembly failed" >> "$WORK/logs/$JOB.log"; exit 1; }
SUMMARY=$(grep '^ASSEMBLE' "$WORK/logs/$JOB.log" | tail -1)
UNACCOUNTED=$(echo "$SUMMARY" | awk '{print $4}' | tr -d ';')
echo "item_id,frames" > "$L/jaad_test_items.csv"
touch "$W/frames/.done"   # no JAAD pictures in this job
cp "$L/missing.csv" "$W/missing.csv"
BUNDLE="$L" JAAD_TAR=none bash "$L/where_main_job.sh"
CODE=$?
cp "$L/missing.csv" /mnt/globalwalk/bucket/external-bucket/alam-where/"$JOB".missing.csv 2>/dev/null
echo "$(date "+%F %T") $SUMMARY; coding exit $CODE; unaccounted $UNACCOUNTED" | tee -a "$WORK/logs/$JOB.log"
[ "$CODE" = 0 ] && [ "${UNACCOUNTED:-1}" = 0 ] || exit 1
