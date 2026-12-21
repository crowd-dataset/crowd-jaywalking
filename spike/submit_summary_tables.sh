#!/bin/sh
# Run analyses of summary tables on Spike (run on the Mac, from the repository folder; TU/e network or VPN).
#   spike/submit_summary_tables.sh NAME COMMANDS FILE...
#     NAME      workload name, used once (crowd-jay-...)
#     COMMANDS  file with one command per line (script and arguments, relative to the bundle; outputs under $OUT)
#     FILE...   input tables, copied to in/ under their own names
# The bundle (code, configs, mapping.csv, the input tables and the commands) goes through the storage gateway to the
# bucket's alam-jobs/NAME/bundle.tgz, which the pod can read. The pod runs spike/summary_tables_job.sh and writes
# job.log, exit, marker (SUMMARY_DONE or SUMMARY_FAILED) and out.tgz into alam-summary-tables/NAME/, a bucket folder
# it makes itself (a pod cannot write into folders made through the gateway), and then ends. Fetch with
#   aws s3 cp s3://external-bucket/alam-summary-tables/NAME/ DIR --recursive --endpoint-url https://s3.spike.tue.nl
# (streaming the bundle in through "runai training exec -i" delivered an empty file, 2026-12-21). Nothing secret is
# passed.
set -eu
NAME=$1 COMMANDS=$2
shift 2
T=$(mktemp -d)
trap 'rm -rf "$T" "$T.tgz"' EXIT
mkdir -p "$T/scripts" "$T/in"
cp -R scripts/crowd "$T/scripts/" && rm -rf "$T/scripts/crowd/__pycache__"
cp -R configs "$T/" && cp mapping.csv "$T/" && cp "$COMMANDS" "$T/commands.txt"
cp spike/summary_tables_job.sh "$T/job.sh"
for f in "$@"; do cp "$f" "$T/in/"; done
export AWS_REQUEST_CHECKSUM_CALCULATION=when_required AWS_RESPONSE_CHECKSUM_VALIDATION=when_required
COPYFILE_DISABLE=1 tar -czf "$T.tgz" -C "$T" scripts configs mapping.csv commands.txt job.sh in
aws s3 cp --endpoint-url https://s3.spike.tue.nl "$T.tgz" "s3://external-bucket/alam-jobs/$NAME/bundle.tgz" \
  --only-show-errors
GODEBUG=tlsmlkem=0 runai training submit "$NAME" -p globalwalk \
  -i harbor.spike.tue.nl/globalwalk/crowd-jaywalking:spike-v1 \
  --cpu-core-request 2 --cpu-memory-request 8G --preemptibility non-preemptible --working-dir /app \
  --existing-pvc claimname=globalwalk,path=/mnt/globalwalk -e JOB_NAME="$NAME" \
  --command -- /bin/sh -c 'B=/mnt/globalwalk/bucket/external-bucket; D=$B/alam-summary-tables/$JOB_NAME;
    mkdir -p $D /tmp/b && tar -xzf $B/alam-jobs/$JOB_NAME/bundle.tgz -C /tmp/b && cd /tmp/b &&
    sh job.sh /tmp/out > $D/job.log 2>&1; echo $? > $D/exit; cp /tmp/out.tgz $D/out.tgz 2>/dev/null;
    tail -1 $D/job.log > $D/marker'
