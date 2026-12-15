#!/bin/sh
# Submit spike/where_main_job.sh (the main coding of where people cross with one frozen wording) as a Run:ai GPU
# workload (run on the Mac, from the repository folder).
#   spike/submit_where_main.sh NAME WORDING
#     NAME     workload name, used once (crowd-jay-...)
#     WORDING  plain, person_first or evidence_first (spike/where_prompt.py)
# Its hash (text and schema) is computed here and checked again in the job. Item lists from
# work/where_sample (scripts/crowd/where_main_items.py, jaad_test_items.csv); the sample's pictures are
# already on the volume (spike/where_assemble.sh), JAAD's test half in the bucket. Nothing secret is passed.
set -eu
NAME=$1 WORDING=$2
D=work/where_sample
VSA=${VLM_STREET_AUDIT:-$HOME/Repos/vlm-street-audit}/src
FROZEN=$(PYTHONPATH="$VSA:spike" uv run --no-project -p 3.12 python -c \
  "import sys, where_prompt as w; print(w.prompt_version(sys.argv[1]))" "$WORDING")
echo "wording $WORDING, hash $FROZEN"
T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
cp spike/where_prompt.py spike/where_client.py spike/where_audit_client.py spike/where_main_job.sh "$T/"
cp "$D/main_sample_items.csv" "$D/audit_prompt_300.csv" "$D/jaad_test_items.csv" "$T/"
export AWS_REQUEST_CHECKSUM_CALCULATION=when_required AWS_RESPONSE_CHECKSUM_VALIDATION=when_required
aws s3 cp --recursive --endpoint-url https://s3.spike.tue.nl "$T" "s3://external-bucket/alam-jobs/$NAME/" \
  --only-show-errors
B=/mnt/globalwalk/bucket/external-bucket/alam-jobs
GODEBUG=tlsmlkem=0 runai training submit "$NAME" -p globalwalk \
  -i harbor.spike.tue.nl/globalwalk/crowd-jaywalking:spike-v1 -g 1 \
  --cpu-core-request 8 --cpu-memory-request 64G --preemptibility preemptible --working-dir /app \
  --existing-pvc claimname=globalwalk,path=/mnt/globalwalk \
  -e JOB_NAME="$NAME" -e BUNDLE="$B/$NAME" -e JAAD_TAR="$B/crowd-jay-where-jaad-test/jaad_test.tar" \
  -e WORDING="$WORDING" -e FROZEN="$FROZEN" \
  --command -- /bin/bash "$B/$NAME/where_main_job.sh"
