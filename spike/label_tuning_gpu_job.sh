#!/bin/bash
# The GPU part of the comparison of label settings with the hand check, on a local GPU machine (tmux job with an end
# marker). MODE=audit: serve each street-audit model in turn with vLLM (vlm-street-audit's serving flags, video input
# allowed) and ask spike/label_tuning_audit_client.py's settings; MODE=crossing: spike/label_tuning_crossing_client.py
# (stage 2's model in this process). Before anything, the model files' sha256 are compared with the run's (a file
# "sha256  size  path" per line, the copy manifest of the run's models), and the GPU must have enough memory free, else the
# job ends as failed without starting (it never stops other jobs).
#
#   WORK=~/alam/crowd-jay-tune-2026-12-22 MODE=audit bash spike/label_tuning_gpu_job.sh
# Writes $WORK/out/gpu_$MODE/{log.txt,END} (or out/$OUT_NAME); answers in answers/ there. Audit mode: AUDIT_MODELS
# (names, default both), GPU_UTIL (default 0.85) and MAX_LEN (default 16384) change what is served. Crossing mode:
# ITEMS (item list), SETTINGS (names, default all), FREE_MIB, RESTARTS.
set -u
WORK=${WORK:?}
MODE=${MODE:?set MODE=audit or MODE=crossing}
OUT=$WORK/out/${OUT_NAME:-gpu_$MODE}
GPU_UTIL=${GPU_UTIL:-0.85} MAX_LEN=${MAX_LEN:-16384}
mkdir -p "$OUT"
exec >> "$OUT/log.txt" 2>&1
end() { echo "$1 $(date '+%F %T') $2" > "$OUT/END"; echo "$(date '+%F %T') END $1 $2"; exit 0; }
echo "$(date '+%F %T') $MODE started"
HF=${HF_HOME:-$HOME/.cache/huggingface}/hub
NVSMI=$(command -v nvidia-smi || echo /usr/lib/wsl/lib/nvidia-smi)
VENV=${VENV:-$HOME/alam/crowd-jaywalking/.venv}
SERVE=${SERVE:-$HOME/alam/vlm-street-audit/serve/.venv}
AUDIT_SRC=${AUDIT_SRC:-$HOME/alam/vlm-street-audit/src}

check_sha() {  # $1 = snapshot folder under the HF cache; every manifest line for it must match
  local n=0 bad=0
  while read -r sum size path; do
    local rel=${path#*/hub/}
    [ "${rel#"$1"}" = "$rel" ] && continue
    case "$rel" in *.safetensors|*.json) ;; *) continue ;; esac  # weights and configs; not README or LICENSE
    n=$((n + 1))
    [ "$(sha256sum "$HF/$rel" | cut -d' ' -f1)" = "$sum" ] || { bad=$((bad + 1)); echo "sha256 differs: $rel"; }
  done < "$WORK/inputs/model_sha256.txt"
  echo "$(date '+%F %T') sha256 $1: $n files, $bad differ"
  [ "$n" -gt 0 ] && [ "$bad" = 0 ]
}
free_mib() { "$NVSMI" --query-gpu=memory.free --format=csv,noheader,nounits | head -1; }
# vLLM needs its share of the whole GPU (--gpu-memory-utilization) free
need_mib() { "$NVSMI" --query-gpu=memory.total --format=csv,noheader,nounits | head -1 | awk -v u="$GPU_UTIL" '{print int($1 * u)}'; }

if [ "$MODE" = audit ]; then
  [ "$(cat "$WORK/out/audit_media/END" 2>/dev/null | cut -d' ' -f1)" = done ] || end failed "audit media not done"
  for spec in "qwen3.8-27b RedHatAI/Qwen3.8-27B-INT4 91bd022d5b49442a868bc35008f6c21e1860edfa" \
              "gemma4-31b google/gemma-4-31B-it-qat-w4a16-ct 52f3f65bc7a02d555763bc923bd1d9094898219d"; do
    set -- $spec
    MODEL=$1 CHECKPOINT=$2 REVISION=$3
    case " ${AUDIT_MODELS:-$MODEL} " in *" $MODEL "*) ;; *) continue ;; esac
    echo "$(date '+%F %T') $MODEL: gpu-memory-utilization $GPU_UTIL, max-model-len $MAX_LEN"
    check_sha "models--${CHECKPOINT/\//--}/snapshots/$REVISION" || end failed "model files differ from the run's"
    [ "$(free_mib)" -ge "$(need_mib)" ] || end failed "GPU has $(free_mib) MiB free, needs $(need_mib)"
    export PATH="$SERVE/bin:$PATH" CC=gcc VLLM_USE_FLASHINFER_SAMPLER=0 HF_HUB_OFFLINE=1
    "$SERVE/bin/vllm" serve "$CHECKPOINT" --revision "$REVISION" --served-model-name "$MODEL" \
      --host 127.0.0.1 --port 8011 --gpu-memory-utilization "$GPU_UTIL" --max-model-len "$MAX_LEN" \
      --limit-mm-per-prompt '{"image": 10, "video": 1}' --seed 0 --max-num-seqs 16 \
      --attention-backend TRITON_ATTN --enforce-eager --max-num-batched-tokens 16384 \
      --structured-outputs-config '{"backend": "xgrammar", "disable_any_whitespace": true}' \
      >> "$OUT/vllm_$MODEL.log" 2>&1 &
    SERVER=$!
    for i in $(seq 1 120); do
      curl -sf http://127.0.0.1:8011/v1/models > /dev/null && break
      kill -0 $SERVER 2>/dev/null || end failed "vllm exited for $MODEL, see vllm_$MODEL.log"
      sleep 10
    done
    echo "$(date '+%F %T') $MODEL server up"
    PYTHONPATH="$AUDIT_SRC" "$SERVE/bin/python" -u "$WORK/code/spike/label_tuning_audit_client.py" \
      "$WORK/inputs/audit_sample.csv" "$WORK/out/audit_media" "$OUT/answers" --model "$MODEL" \
      --checkpoint "$CHECKPOINT@$REVISION" --base-url http://127.0.0.1:8011 --parallel 16
    kill $SERVER; wait $SERVER 2>/dev/null; sleep 20
  done
  end done "audit models ${AUDIT_MODELS:-both}"
fi

if [ "$MODE" = crossing ]; then
  [ "$(cat "$WORK/out/crossing_media/END" 2>/dev/null | cut -d' ' -f1)" = done ] || end failed "crossing media not done"
  check_sha "models--Qwen--Qwen3-VL-8B-Instruct/snapshots/0c351dd01ed87e9c1b53cbc748cba10e6187ff3b" \
    || end failed "model files differ from the run's"
  # The client exits 3 after an error so that the model is loaded again in a fresh process (at most RESTARTS
  # times); before each start the GPU must have FREE_MIB free (waits up to 10 min, logging what uses it).
  cd "$WORK/code" || end failed "no code folder"
  restarts=0
  while true; do
    waited=0
    until [ "$(free_mib)" -ge "${FREE_MIB:-20480}" ]; do
      [ "$waited" -ge 600 ] && end failed "GPU has $(free_mib) MiB free, needs ${FREE_MIB:-20480}"
      [ "$waited" = 0 ] && "$NVSMI" --query-gpu=memory.used,memory.free --format=csv,noheader
      sleep 30; waited=$((waited + 30))
    done
    echo "$(date '+%F %T') client starts, $(free_mib) MiB free (restart $restarts)"
    HF_HUB_OFFLINE=1 "$VENV/bin/python" -u spike/label_tuning_crossing_client.py "${ITEMS:-$WORK/inputs/crossing_items.csv}" \
      "$WORK/out/crossing_media" "$WORK/stored" "$OUT/answers" ${SETTINGS:+--settings $SETTINGS}
    status=$?
    [ "$status" = 3 ] || break
    restarts=$((restarts + 1))
    [ "$restarts" -gt "${RESTARTS:-100}" ] && end failed "more than ${RESTARTS:-100} restarts"
  done
  errors=$(grep -c '"label": "error"' "$OUT/answers/answers.jsonl" 2>/dev/null)
  [ "$status" = 0 ] && grep -q CLIENT_DONE "$OUT/log.txt" \
    && end done "stage 2 settings, $restarts restarts, ${errors:-0} items failed twice" \
    || end failed "client failed (status $status)"
fi
end failed "unknown MODE $MODE"
