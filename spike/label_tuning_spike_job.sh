#!/bin/bash
# GPU job on Spike: the street-audit settings of spike/label_tuning_audit_client.py for one audit model, with the
# frames and videos cut on a local machine (spike/label_tuning_audit_media.py, packed as audit_media.tar in the
# bundle). Served as on the local machine (spike/label_tuning_gpu_job.sh): vLLM from the audit's serving venv,
# --gpu-memory-utilization 0.85, --max-model-len $MAX_LEN, image 10 and video 1 per prompt, 16 at a time.
# Before serving: the model files' sha256 against the copy manifest of the run's models (model_sha256.txt, Spike
# paths), and the audit prompt's hash. Resumable (answers that exist are skipped, so a moved job goes on).
# Answers packed into the bucket as alam-tune/$JOB.tar (a folder the pod makes itself, as one made through S3 is not
# writable from a pod), with the log; the job exits non-zero when the client fails.
set -u
WORK=/mnt/globalwalk/crowd-jaywalking
A=$WORK/audit
JOB=${JOB_NAME:?}
W=$WORK/tune/$JOB
OUT=/mnt/globalwalk/bucket/external-bucket/alam-tune
MODEL=${MODEL:?} CHECKPOINT=${CHECKPOINT:?} REVISION=${REVISION:?}
MAX_LEN=${MAX_LEN:-16384}
AUDIT_PROMPT=96eb454ada88
export HF_HOME="$WORK/hf" HF_HUB_OFFLINE=1
mkdir -p "$WORK/logs" "$W/code" "$W/media" "$OUT"
exec >> "$WORK/logs/$JOB.log" 2>&1
echo "$(date "+%F %T") job $JOB started on $(hostname), $MODEL $CHECKPOINT@$REVISION, max-model-len $MAX_LEN"
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader
cp "$BUNDLE"/*.py "$BUNDLE"/*.csv "$BUNDLE/model_sha256.txt" "$W/code/" || exit 1
tar -xf "$BUNDLE/src.tar" -C "$W/code" || exit 1
[ -f "$W/media/.done" ] || { tar -xf "$BUNDLE/audit_media.tar" -C "$W/media" && touch "$W/media/.done"; } || exit 1
echo "$(date "+%F %T") media: $(ls "$W/media/frames" | wc -l) windows, $(ls "$W/media/video" | wc -l) videos"

SNAP="$HF_HOME/hub/models--${CHECKPOINT/\//--}/snapshots/$REVISION"
n=0 bad=0
while read -r sum size path; do
  case "$path" in "$SNAP"/*.safetensors|"$SNAP"/*.json) ;; *) continue ;; esac
  n=$((n + 1))
  [ "$(sha256sum "$path" | cut -d' ' -f1)" = "$sum" ] || { bad=$((bad + 1)); echo "sha256 differs: $path"; }
done < "$W/code/model_sha256.txt"
echo "$(date "+%F %T") sha256: $n files, $bad differ"
{ [ "$n" -gt 0 ] && [ "$bad" = 0 ]; } || { echo "model files differ from the run's"; exit 1; }

PY="$A/serve-venv/bin/python"
export PYTHONPATH="$W/code/src:$W/code"
"$PY" -c "import vllm, sys; from vlm_street_audit.vlm import prompt_version as p; print('vllm', vllm.__version__, \
'audit prompt', p('audit')); sys.exit(p('audit') != sys.argv[1])" "$AUDIT_PROMPT" || { echo "prompt differs"; exit 1; }

export PATH="$A/serve-venv/bin:$PATH" CC=gcc VLLM_USE_FLASHINFER_SAMPLER=0
"$A/serve-venv/bin/vllm" serve "$CHECKPOINT" --revision "$REVISION" --served-model-name "$MODEL" \
  --host 127.0.0.1 --port 8000 --gpu-memory-utilization 0.85 --max-model-len "$MAX_LEN" \
  --limit-mm-per-prompt '{"image": 10, "video": 1}' --seed 0 --max-num-seqs 16 \
  --attention-backend TRITON_ATTN --enforce-eager --max-num-batched-tokens 16384 \
  --structured-outputs-config '{"backend": "xgrammar", "disable_any_whitespace": true}' \
  >> "$WORK/logs/$JOB-vllm.log" 2>&1 &
SERVER=$!
for i in $(seq 1 360); do
  curl -sf http://127.0.0.1:8000/v1/models > /dev/null && break
  kill -0 $SERVER 2>/dev/null || { echo "vllm exited, see $JOB-vllm.log"; exit 1; }
  sleep 10
done
echo "$(date "+%F %T") server up"
"$PY" -u "$W/code/label_tuning_audit_client.py" "$W/code/audit_sample.csv" "$W/media" "$W/answers" \
  --model "$MODEL" --checkpoint "$CHECKPOINT@$REVISION" --base-url http://127.0.0.1:8000 --parallel 16
status=$?
kill $SERVER; wait $SERVER 2>/dev/null
tar -cf "$OUT/$JOB.tar" -C "$W" answers && cp "$WORK/logs/$JOB.log" "$OUT/$JOB.log"
echo "$(date "+%F %T") job ended, client status $status"
exit $status
