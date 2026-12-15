#!/bin/sh
# Submit spike/where_redraw_code_job.sh as a Run:ai GPU workload (run on the Mac, from the repository folder): the
# redrawn pictures of sampled crossings are assembled beside the kept ones and coded with the frozen wording.
#   spike/submit_where_redraw_code.sh NAME REDRAW_JOB
#     NAME        workload name, used once (crowd-jay-...)
#     REDRAW_JOB  the redraw job whose output is <WORK>/missing_clips/REDRAW_JOB/ (time*/stills, time*/not_shown.csv)
# The wording is the frozen one (plain); its hash is computed here and checked in the job. Nothing secret is passed.
set -eu
NAME=$1 REDRAW_JOB=$2
WORDING=plain
D=work/where_sample
VSA=${VLM_STREET_AUDIT:-$HOME/Repos/vlm-street-audit}/src
FROZEN=$(PYTHONPATH="$VSA:spike" uv run --no-project -p 3.12 python -c \
  "import sys, where_prompt as w; print(w.prompt_version(sys.argv[1]))" "$WORDING")
[ "$FROZEN" = 3d9eef8cb172 ] || { echo "wording hash $FROZEN is not the frozen 3d9eef8cb172"; exit 1; }
T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
cp spike/where_prompt.py spike/where_client.py spike/where_audit_client.py spike/where_main_job.sh \
  spike/where_redraw_assemble.py spike/where_redraw_code_job.sh "$T/"
cp "$D/main_sample_items.csv" "$D/audit_prompt_300.csv" "$D/redraw/items_key.csv" "$D/redraw/time_claims.csv" "$T/"
export AWS_REQUEST_CHECKSUM_CALCULATION=when_required AWS_RESPONSE_CHECKSUM_VALIDATION=when_required
aws s3 cp --recursive --endpoint-url https://s3.spike.tue.nl "$T" "s3://external-bucket/alam-jobs/$NAME/" \
  --only-show-errors
B=/mnt/globalwalk/bucket/external-bucket/alam-jobs
GODEBUG=tlsmlkem=0 runai training submit "$NAME" -p globalwalk \
  -i harbor.spike.tue.nl/globalwalk/crowd-jaywalking:spike-v1 -g 1 \
  --cpu-core-request 8 --cpu-memory-request 64G --preemptibility preemptible --working-dir /app \
  --existing-pvc claimname=globalwalk,path=/mnt/globalwalk \
  -e JOB_NAME="$NAME" -e BUNDLE="$B/$NAME" -e WORDING="$WORDING" -e FROZEN="$FROZEN" \
  -e REDRAW="/mnt/globalwalk/crowd-jaywalking/missing_clips/$REDRAW_JOB" \
  --command -- /bin/bash "$B/$NAME/where_redraw_code_job.sh"
