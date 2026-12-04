#!/bin/bash
# The independent infrastructure audit on Spike: cut the frames of the audit windows (CPU, downloads), then serve
# the street-audit VLM with vLLM and code every window. Everything lives under $WORK/audit, so a restarted job goes
# on where it stopped:
#   audit_windows.csv          scripts/crowd/sample_audit_windows.py
#   vlm-street-audit/          a copy of that repository (src, configs, serve) at the commit given in the notes
#   frames/<clip_id>/          five frames per window          answers/<model>/<clip_id>.json   one answer per window
# Run in the crowd-jaywalking image (it has the CROWD download code and secret); vLLM goes into its own venv.
# STEP=frames (a CPU job: downloads and frames, and installs vLLM) or STEP=vlm (a GPU job: the answers), so the
# GPU is not held idle while videos download (globalwalk stops jobs whose GPU idles).
set -u
WORK=${WORK:-/mnt/globalwalk/crowd-jaywalking}
A=$WORK/audit
JOB=${RUNAI_JOB_NAME:-local}
MODEL=${MODEL:-qwen3.8-27b}
CHECKPOINT=${CHECKPOINT:-RedHatAI/Qwen3.8-27B-INT4}
REVISION=${REVISION:-91bd022d5b49442a868bc35008f6c21e1860edfa}
export HF_HOME="$WORK/hf"
mkdir -p "$WORK/logs" "$A/frames" "$A/dl"
exec >> "$WORK/logs/$JOB.log" 2>&1
echo "$(date "+%F %T") job $JOB started, model $MODEL"

STEP=${STEP:?set STEP=frames or STEP=vlm}
if [ "$STEP" = frames ]; then
# vLLM in its own environment (vlm-street-audit/serve pins vllm 0.32.0), kept on the volume.
# Its Python goes on the volume too (UV_PYTHON_INSTALL_DIR), or the venv breaks in the next pod.
export UV_PYTHON_INSTALL_DIR="$A/uv-python"
if ! "$A/serve-venv/bin/python" -c "import vllm" 2>/dev/null; then
  rm -rf "$A/serve-venv"
  (cd "$A/vlm-street-audit/serve" && UV_PROJECT_ENVIRONMENT="$A/serve-venv" UV_CACHE_DIR="$A/uv-cache" \
    uv sync --frozen --python 3.12 --managed-python) || { echo "vllm install failed"; exit 1; }
fi

cd /app && cp "$A/audit_frames.py" spike/ && cp -r "$WORK"/overlay/scripts/* scripts/ 2>/dev/null
python -u spike/audit_frames.py "$A/audit_windows.csv" "$A/frames" --downloads "$A/dl" --workers "${FRAME_WORKERS:-16}" \
  --shard "${SHARD:-0}" --shards "${SHARDS:-1}" \
  || echo "$(date "+%F %T") frames step failed"
echo "$(date "+%F %T") EXIT 0"
exit 0
fi

# vLLM builds some kernels at start (needs ninja and a C compiler); the venv's bin holds ninja.
export PATH="$A/serve-venv/bin:$PATH" CC=gcc VLLM_USE_FLASHINFER_SAMPLER=0
[ -x "$A/serve-venv/bin/ninja" ] || UV_CACHE_DIR="$A/uv-cache" uv pip install --python "$A/serve-venv/bin/python" ninja
# The Mallorca paper's serving flags (Triton attention, eager), with more requests at once.
"$A/serve-venv/bin/vllm" serve "$CHECKPOINT" --revision "$REVISION" --served-model-name "$MODEL" \
  --host 127.0.0.1 --port 8000 --gpu-memory-utilization 0.85 --max-model-len 16384 \
  --limit-mm-per-prompt '{"image": 10, "video": 0}' --seed 0 --max-num-seqs 32 \
  --attention-backend TRITON_ATTN --enforce-eager --max-num-batched-tokens 16384 \
  --structured-outputs-config '{"backend": "xgrammar", "disable_any_whitespace": true}' \
  >> "$WORK/logs/$JOB-vllm.log" 2>&1 &
SERVER=$!
for i in $(seq 1 180); do
  curl -sf http://127.0.0.1:8000/v1/models > /dev/null && break
  kill -0 $SERVER 2>/dev/null || { echo "vllm exited, see $JOB-vllm.log"; exit 1; }
  sleep 10
done
echo "$(date "+%F %T") server up"
# Frames may still be arriving: answer what is there, and again every 5 minutes until all $SHARDS frame shards
# have ended and nothing is left to answer.
while :; do
  out=$(PYTHONPATH="$A/vlm-street-audit/src" "$A/serve-venv/bin/python" -u "$A/audit_client.py" "$A/audit_windows.csv" \
    "$A/frames" "$A/answers/$MODEL" --model "$MODEL" --checkpoint "$CHECKPOINT@$REVISION" 2>&1)
  echo "$out" | tail -3
  ended=$(ls "$A"/frames_done_*_of_"${SHARDS:-1}" 2>/dev/null | wc -l)
  if [ "$ended" -ge "${SHARDS:-1}" ] && echo "$out" | grep -q "^0 windows to answer"; then break; fi
  sleep 300
done
kill $SERVER
echo "$(date "+%F %T") EXIT 0"
