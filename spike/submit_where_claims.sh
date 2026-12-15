#!/bin/sh
# Submit spike/where_claims_job.sh as a Run:ai GPU workload (run on the Mac, from the repository folder): the frozen
# wording of spike/where_prompt.py on the hand check's claims, from their kept context pictures on this computer.
#   spike/submit_where_claims.sh NAME ITEMS
#     NAME   workload name, used once (crowd-jay-...)
#     ITEMS  item list (item_id, frames relative to ~/crowd-jaywalking-results), scripts/crowd/where_claims_items.py
# The pictures go to the bucket (alam-jobs/NAME/frames.tar) with the item list and the two scripts. No file-server
# read; nothing of the review form is read or changed. Nothing secret is passed.
set -eu
NAME=$1 ITEMS=$2
WORDING=plain
export ROOT=${ROOT:-$HOME/crowd-jaywalking-results}
VSA=${VLM_STREET_AUDIT:-$HOME/Repos/vlm-street-audit}/src
FROZEN=$(PYTHONPATH="$VSA:spike" uv run --no-project -p 3.12 python -c \
  "import sys, where_prompt as w; print(w.prompt_version(sys.argv[1]))" "$WORDING")
[ "$FROZEN" = 3d9eef8cb172 ] || { echo "wording hash $FROZEN is not the frozen 3d9eef8cb172"; exit 1; }
T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
python3 - "$ITEMS" > "$T/files.txt" <<'PY'
import csv, os, sys
missing = 0
for row in csv.DictReader(open(sys.argv[1], encoding="utf-8")):
    frames = [f for f in row["frames"].split(";") if f]
    missing += not frames
    for f in frames:
        if not os.path.isfile(os.path.join(os.environ["ROOT"], f)):
            sys.exit(f"missing picture {f}")
        print(f)
if missing:
    sys.exit(f"{missing} items without pictures")
PY
COPYFILE_DISABLE=1 tar --no-mac-metadata --no-xattrs -cf "$T/frames.tar" -C "$ROOT" -T "$T/files.txt"
rm "$T/files.txt"
cp "$ITEMS" "$T/items.csv"
cp spike/where_prompt.py spike/where_client.py spike/where_claims_job.sh "$T/"
export AWS_REQUEST_CHECKSUM_CALCULATION=when_required AWS_RESPONSE_CHECKSUM_VALIDATION=when_required
aws s3 cp --recursive --endpoint-url https://s3.spike.tue.nl "$T" "s3://external-bucket/alam-jobs/$NAME/" \
  --only-show-errors
B=/mnt/globalwalk/bucket/external-bucket/alam-jobs/$NAME
GODEBUG=tlsmlkem=0 runai training submit "$NAME" -p globalwalk \
  -i harbor.spike.tue.nl/globalwalk/crowd-jaywalking:spike-v1 -g 1 \
  --cpu-core-request 8 --cpu-memory-request 64G --preemptibility preemptible --working-dir /app \
  --existing-pvc claimname=globalwalk,path=/mnt/globalwalk \
  -e JOB_NAME="$NAME" -e BUNDLE="$B" -e WORDING="$WORDING" -e FROZEN="$FROZEN" \
  --command -- /bin/bash "$B/where_claims_job.sh"
