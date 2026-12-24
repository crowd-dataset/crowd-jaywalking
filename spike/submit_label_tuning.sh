#!/bin/sh
# Submit spike/label_tuning_spike_job.sh (the street-audit settings for one audit model) as a Run:ai GPU workload
# (run on the Mac, from the repository folder).
#   spike/submit_label_tuning.sh NAME MODEL CHECKPOINT REVISION HOST DIR
#     NAME   workload name, used once (crowd-jay-...)
#     HOST   machine that holds the cut media and the item list: DIR/out/audit_media/{frames,video},
#            DIR/inputs/audit_sample.csv, and the street-audit package in ~/alam/vlm-street-audit/src
# MODEL_SHA256 (environment): file with the sha256 of the model weights, checked on Spike.
# The media are streamed from HOST into the bucket (nothing is stored on the Mac). The bundle carries two stand-ins
# for the media cutter's imports (only its frame names are used on Spike). Nothing secret is passed.
set -eu
NAME=$1 MODEL=$2 CHECKPOINT=$3 REVISION=$4 HOST=$5 DIR=$6
MAX_LEN=${MAX_LEN:-16384}
T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
cp spike/label_tuning_spike_job.sh spike/label_tuning_audit_client.py spike/label_tuning_audit_media.py "$T/"
cp "${MODEL_SHA256:?set MODEL_SHA256 to the file with the model checksums}" "$T/model_sha256.txt"
printf 'cut = remote = None  # stand-in: frames are cut already\n' > "$T/audit_frames.py"
printf 'SCALE = ffmpeg = None  # stand-in: videos are cut already\n' > "$T/review_clips.py"
ssh "$HOST" "cat $DIR/inputs/audit_sample.csv" > "$T/audit_sample.csv"
ssh "$HOST" "tar -C ~/alam/vlm-street-audit -cf - --exclude=__pycache__ src" > "$T/src.tar"
export AWS_REQUEST_CHECKSUM_CALCULATION=when_required AWS_RESPONSE_CHECKSUM_VALIDATION=when_required
S3="s3://external-bucket/alam-jobs/$NAME"
aws s3 cp --recursive --endpoint-url https://s3.spike.tue.nl "$T" "$S3/" --only-show-errors
ssh "$HOST" "tar -C $DIR/out/audit_media -cf - frames video media_status.csv" \
  | aws s3 cp - "$S3/audit_media.tar" --endpoint-url https://s3.spike.tue.nl --expected-size 4000000000 \
  --only-show-errors
B=/mnt/globalwalk/bucket/external-bucket/alam-jobs
GODEBUG=tlsmlkem=0 runai training submit "$NAME" -p globalwalk \
  -i harbor.spike.tue.nl/globalwalk/crowd-jaywalking:spike-v1 -g 1 \
  --cpu-core-request 8 --cpu-memory-request 64G --preemptibility preemptible --working-dir /app \
  --existing-pvc claimname=globalwalk,path=/mnt/globalwalk \
  -e JOB_NAME="$NAME" -e BUNDLE="$B/$NAME" -e MODEL="$MODEL" -e CHECKPOINT="$CHECKPOINT" \
  -e REVISION="$REVISION" -e MAX_LEN="$MAX_LEN" \
  --command -- /bin/bash "$B/$NAME/label_tuning_spike_job.sh"
