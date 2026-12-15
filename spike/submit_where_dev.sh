#!/bin/sh
# Submit spike/where_dev_job.sh as a Run:ai GPU workload (run on the Mac, from the repository folder).
#   spike/submit_where_dev.sh NAME ITEMS
#     NAME   workload name, used once (crowd-jay-...)
#     ITEMS  item list (item_id, frames: paths separated by ";", relative to this computer's
#            ~/crowd-jaywalking-results), for example from scripts/crowd/where_items.py
# The pictures named in ITEMS that are on this computer are copied into a tar under the same relative paths; the tar,
# the item list and the two scripts go to the bucket (alam-jobs/NAME/), which the pod reads. Pictures that are not
# on this computer (JAAD's, made elsewhere) must be put into the same bucket folder as another .tar before the job
# starts. Nothing secret is passed.
set -eu
NAME=$1 ITEMS=$2
export ROOT=${ROOT:-$HOME/crowd-jaywalking-results}
T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
python3 - "$ITEMS" > "$T/files.txt" <<'PY'
import csv, os, sys
for row in csv.DictReader(open(sys.argv[1], encoding="utf-8")):
    for f in row["frames"].split(";"):
        if f and os.path.isfile(os.path.join(os.environ["ROOT"], f)):
            print(f)
PY
COPYFILE_DISABLE=1 tar --no-mac-metadata --no-xattrs -cf "$T/frames.tar" -C "$ROOT" -T "$T/files.txt"
cp "$ITEMS" "$T/items.csv"
cp spike/where_prompt.py spike/where_client.py spike/where_dev_job.sh "$T/"
rm "$T/files.txt"
export AWS_REQUEST_CHECKSUM_CALCULATION=when_required AWS_RESPONSE_CHECKSUM_VALIDATION=when_required
aws s3 cp --recursive --endpoint-url https://s3.spike.tue.nl "$T" "s3://external-bucket/alam-jobs/$NAME/" \
  --only-show-errors
BUNDLE=/mnt/globalwalk/bucket/external-bucket/alam-jobs/$NAME
GODEBUG=tlsmlkem=0 runai training submit "$NAME" -p globalwalk \
  -i harbor.spike.tue.nl/globalwalk/crowd-jaywalking:spike-v1 -g 1 \
  --cpu-core-request 8 --cpu-memory-request 64G --preemptibility preemptible --working-dir /app \
  --existing-pvc claimname=globalwalk,path=/mnt/globalwalk \
  -e JOB_NAME="$NAME" -e BUNDLE="$BUNDLE" \
  --command -- /bin/bash "$BUNDLE/where_dev_job.sh"
