#!/bin/sh
# Submit spike/where_lanes_job.sh (the lanes-only request) as a Run:ai GPU workload (run on the Mac, from the
# repository folder).
#   spike/submit_where_lanes.sh NAME dev            every lanes wording on JAAD's development half, both models
#   spike/submit_where_lanes.sh NAME pass WORDING   one wording (its hash is computed here and checked in the job)
#                                                   on the sampled crossings with pictures and JAAD's test half
# Item lists from work/where_sample; JAAD's pictures are already in the bucket (development half in
# alam-jobs/crowd-jay-where-dev2/, test half in alam-jobs/crowd-jay-where-jaad-test/), the sample's on the volume.
# The result is printed to the workload's log at the end:
#   GODEBUG=tlsmlkem=0 runai training logs NAME -p globalwalk | sed -n '/^LANES_RESULT_BEGIN/,/^LANES_RESULT_END/p'
# Nothing secret is passed.
set -eu
NAME=$1 MODE=$2 WORDING=${3:--}
D=work/where_sample
B=/mnt/globalwalk/bucket/external-bucket/alam-jobs
VSA=${VLM_STREET_AUDIT:-$HOME/Repos/vlm-street-audit}/src
T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
cp spike/where_prompt.py spike/where_lanes_prompt.py spike/where_lanes_client.py spike/where_audit_client.py \
  spike/where_lanes_job.sh scripts/crowd/where_lanes_tables.py scripts/crowd/where_dev_tables.py "$T/"
cp "$D/jaad/jaad_items.csv" "$T/"
FROZEN=-
case $MODE in
  dev)
    python3 - "$D/jaad/jaad_items.csv" > "$T/jaad_dev_items.csv" <<'PY'
import csv, sys
rows = [r for r in csv.DictReader(open(sys.argv[1], encoding="utf-8")) if r["half"] == "development"]
writer = csv.writer(sys.stdout, lineterminator="\n")
writer.writerow(["item_id", "frames"])
writer.writerows([r["item_id"], r["frames"]] for r in rows)
PY
    JAAD_TAR=$B/crowd-jay-where-dev2/jaad_dev.tar ;;
  pass)
    FROZEN=$(PYTHONPATH="$VSA:spike" uv run --no-project -p 3.12 python -c \
      "import sys, where_lanes_prompt as w; print(w.prompt_version(sys.argv[1]))" "$WORDING")
    echo "wording $WORDING, hash $FROZEN"
    cp "$D/main_sample_items.csv" "$D/jaad_test_items.csv" "$T/"
    JAAD_TAR=$B/crowd-jay-where-jaad-test/jaad_test.tar ;;
  *) echo "MODE is dev or pass"; exit 1 ;;
esac
export AWS_REQUEST_CHECKSUM_CALCULATION=when_required AWS_RESPONSE_CHECKSUM_VALIDATION=when_required
aws s3 cp --recursive --endpoint-url https://s3.spike.tue.nl "$T" "s3://external-bucket/alam-jobs/$NAME/" \
  --only-show-errors
GODEBUG=tlsmlkem=0 runai training submit "$NAME" -p globalwalk \
  -i harbor.spike.tue.nl/globalwalk/crowd-jaywalking:spike-v1 -g 1 \
  --cpu-core-request 8 --cpu-memory-request 64G --preemptibility preemptible --working-dir /app \
  --existing-pvc claimname=globalwalk,path=/mnt/globalwalk \
  -e JOB_NAME="$NAME" -e BUNDLE="$B/$NAME" -e JAAD_TAR="$JAAD_TAR" -e MODE="$MODE" \
  -e WORDING="$WORDING" -e FROZEN="$FROZEN" \
  --command -- /bin/bash "$B/$NAME/where_lanes_job.sh"
