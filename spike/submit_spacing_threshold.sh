#!/bin/sh
# Submit spike/spacing_threshold_job.sh as a Run:ai CPU workload (run on the Mac, from the repository folder).
#   spike/submit_spacing_threshold.sh NAME RUN_ROOT OSM
#     NAME      workload name, used once (crowd-jay-...)
#     RUN_ROOT  output root of redo_all.py whose localities/ and map/ tables are used
#     OSM       OpenStreetMap locality measures (D_osm_locality_measures.csv)
# Only summary tables and code go to the bucket (alam-jobs/NAME/bundle.tar); nothing secret is passed. The pod writes
# its outputs and job.log to alam-spacing-threshold/NAME/ (fetch: aws s3 cp --recursive
# s3://external-bucket/alam-spacing-threshold/NAME/ DIR --endpoint-url https://s3.spike.tue.nl).
set -eu
NAME=$1 RUN=$2 OSM=$3
T=$(mktemp -d)
trap 'rm -rf "$T" "$T.tar"' EXIT
mkdir -p "$T/scripts" "$T/in"
cp -R scripts/crowd "$T/scripts/" && rm -rf "$T/scripts/crowd/__pycache__"
cp -R configs "$T/" && cp mapping.csv "$T/"
cp "$OSM" "$RUN/localities/J_localities_primary_qwen.csv" "$RUN/map/D_countries_qwen.csv" \
  "$RUN/map/D_countries_gemma.csv" "$T/in/"
cp spike/spacing_threshold_job.sh "$T/job.sh"
export AWS_REQUEST_CHECKSUM_CALCULATION=when_required AWS_RESPONSE_CHECKSUM_VALIDATION=when_required
COPYFILE_DISABLE=1 tar -cf "$T.tar" -C "$T" . && aws s3 cp --endpoint-url https://s3.spike.tue.nl "$T.tar" \
  "s3://external-bucket/alam-jobs/$NAME/bundle.tar" --only-show-errors
BUNDLE=/mnt/globalwalk/bucket/external-bucket/alam-jobs/$NAME/bundle.tar
GODEBUG=tlsmlkem=0 runai training submit "$NAME" -p globalwalk \
  -i harbor.spike.tue.nl/globalwalk/crowd-jaywalking:spike-v1 \
  --cpu-core-request 4 --cpu-memory-request 16G --preemptibility non-preemptible --working-dir /app \
  --existing-pvc claimname=globalwalk,path=/mnt/globalwalk \
  -e JOB_NAME="$NAME" -e BUNDLE="$BUNDLE" \
  --command -- /bin/sh -c 'mkdir -p /tmp/j && tar -xf "$BUNDLE" -C /tmp/j ./job.sh 2>/dev/null; sh /tmp/j/job.sh'
