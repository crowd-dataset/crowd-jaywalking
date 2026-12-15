#!/bin/bash
# Submit spike/duplicate_boxes_job.sh as a Run:ai workload without restarts (run on the Mac, from the repository).
#   spike/submit_duplicate_boxes.sh NAME LISTS_DIR [ONLY...]
#     NAME       workload name, used once (crowd-jay-...)
#     LISTS_DIR  folder with segments_to_read.csv and pairs_to_measure.csv (scripts/crowd/duplicate_pairs.py list)
#     ONLY       optional video keys: the lists are cut to these segments (a test)
# Settings by environment: READERS (default 2), FIRST (comma-separated keys read first). Nothing secret is passed.
set -euo pipefail
NAME=$1 LISTS=$2
shift 2
ONLY="$*"
T=$(mktemp -d)
trap 'rm -rf "$T" "$T.tar"' EXIT
COPYFILE_DISABLE=1 tar --no-xattrs --exclude __pycache__ -czf "$T/code.tar.gz" default.config scripts/__init__.py scripts/core scripts/crossing \
  scripts/crowd/__init__.py scripts/crowd/crowd_source.py scripts/crowd/crowd_tracks.py scripts/crowd/duplicate_pairs.py \
  spike/duplicate_boxes.py
python3 - "$LISTS" "$T" $ONLY <<'PY'
import csv, sys
source, target, only = sys.argv[1], sys.argv[2], set(sys.argv[3:])
for name in ("segments_to_read.csv", "pairs_to_measure.csv"):
    rows = [r for r in csv.DictReader(open(f"{source}/{name}")) if not only or r["video_key"] in only]
    with open(f"{target}/{name}", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(name, len(rows))
PY
export AWS_REQUEST_CHECKSUM_CALCULATION=when_required AWS_RESPONSE_CHECKSUM_VALIDATION=when_required
COPYFILE_DISABLE=1 tar --no-xattrs -cf "$T.tar" -C "$T" .
aws s3 cp --endpoint-url https://s3.spike.tue.nl "$T.tar" "s3://external-bucket/alam-jobs/$NAME/bundle.tar" --only-show-errors
aws s3 cp --endpoint-url https://s3.spike.tue.nl spike/duplicate_boxes_job.sh \
  "s3://external-bucket/alam-jobs/$NAME/duplicate_boxes_job.sh" --only-show-errors
B=/mnt/globalwalk/bucket/external-bucket/alam-jobs/$NAME
GODEBUG=tlsmlkem=0 runai training submit "$NAME" -p globalwalk \
  -i harbor.spike.tue.nl/globalwalk/crowd-jaywalking:spike-v1 --cpu-core-request 4 --cpu-memory-request 16G \
  --preemptibility preemptible --backoff-limit 0 --restart-policy Never --working-dir /app \
  --existing-pvc claimname=globalwalk,path=/mnt/globalwalk \
  -e JOB_NAME="$NAME" -e BUNDLE="$B/bundle.tar" -e READERS="${READERS:-2}" -e FIRST="${FIRST:-}" \
  --command -- /bin/bash "$B/duplicate_boxes_job.sh"
