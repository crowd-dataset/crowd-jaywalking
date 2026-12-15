#!/bin/bash
# GPU job on Spike: the lanes-only request (spike/where_lanes_prompt.py), both audit models, served as the street
# audit (spike/where_dev_job.sh: same venv, checkpoints, revisions and flags).
#   MODE=dev   every lanes wording on JAAD's development half (jaad_dev_items.csv; pictures $JAAD_TAR), and the
#              street audit's unchanged prompt on the same people (primary model, spike/where_audit_client.py, a
#              diagnostic); at the end the job tabulates against JAAD (scripts/crowd/where_lanes_tables.py).
#   MODE=pass  ONE wording ($WORDING, hash $FROZEN checked here) on the sampled crossings whose pictures are in
#              <WORK>/where/sample_frames (main_sample_items.csv) and on JAAD's test half (jaad_test_items.csv;
#              pictures $JAAD_TAR); tabulated against JAAD on the test half.
# Output: answers.jsonl (item, model, wording, prompt version, answer, error), the result file lanes_result.txt
# (also printed to the workload's log between LANES_RESULT_BEGIN and LANES_RESULT_END, for `runai training logs`),
# packed into the bucket as alam-where/$JOB.tar. Exits non-zero when any item with pictures lacks a valid answer.
set -u
exec 3>&1
WORK=/mnt/globalwalk/crowd-jaywalking
A=$WORK/audit
JOB=${RUNAI_JOB_NAME:-${JOB_NAME:-local}}
W=$WORK/where/$JOB
OUT=/mnt/globalwalk/bucket/external-bucket/alam-where
AUDIT_PROMPT=96eb454ada88
MODE=${MODE:?set MODE}
export HF_HOME="$WORK/hf"
mkdir -p "$WORK/logs" "$W/frames" "$W/code" "$OUT"
exec >> "$WORK/logs/$JOB.log" 2>&1
echo "$(date "+%F %T") job $JOB started, mode $MODE, wording ${WORDING:--}"
cp "$BUNDLE"/*.py "$BUNDLE"/*.csv "$W/code/" || exit 1
[ -f "$W/frames/.done" ] || { tar -xf "$JAAD_TAR" -C "$W/frames" && touch "$W/frames/.done"; } || exit 1
PY="$A/serve-venv/bin/python"
export PYTHONPATH="$A/vlm-street-audit/src:$W/code"
"$PY" - "$W" "$MODE" "${WORDING:-}" "${FROZEN:-}" "$AUDIT_PROMPT" <<'PY' || { echo "items or prompt check failed"; exit 1; }
import csv, re, sys
from pathlib import Path
from vlm_street_audit.vlm import prompt_version as audit_version
import where_lanes_prompt as lp
w, mode, wording, frozen, audit = Path(sys.argv[1]), *sys.argv[2:]
print("lanes prompts", {k: lp.prompt_version(k) for k in lp.WORDINGS}, "audit", audit_version("audit"))
if audit_version("audit") != audit or (mode == "pass" and lp.prompt_version(wording) != frozen):
    sys.exit("prompt hash differs")
frames = w / "frames"
number = lambda p: int(re.search(r"frame_(\d+)_", p).group(1))
items = []
if mode == "dev":
    for r in csv.DictReader(open(w / "code/jaad_dev_items.csv", encoding="utf-8")):
        names = r["frames"].split(";")
        items.append({"item_id": r["item_id"], "frames": r["frames"],
                      "seconds": round(max(number(names[-1]) - number(names[0]), 1) / 30.0, 3)})  # JAAD: 30 fps
else:
    (frames / "sample").is_symlink() or (frames / "sample").symlink_to(w.parent / "sample_frames")
    for r in csv.DictReader(open(w / "code/main_sample_items.csv", encoding="utf-8")):
        if not r["folder"]:
            continue
        found = sorted((frames / "sample" / r["folder"]).glob("frame_*_context.jpg"), key=lambda p: number(p.name))
        if len(found) != int(r["expected_frames"]):
            sys.exit(f"{r['item_id']}: {len(found)} pictures, expected {r['expected_frames']}")
        items.append({"item_id": r["item_id"], "frames": ";".join(str(p.relative_to(frames)) for p in found),
                      "seconds": ""})
    for r in csv.DictReader(open(w / "code/jaad_test_items.csv", encoding="utf-8")):
        items.append({"item_id": r["item_id"], "frames": r["frames"], "seconds": ""})
missing = [i["item_id"] for i in items if not all((frames / f).is_file() for f in i["frames"].split(";"))]
if missing:
    sys.exit(f"{len(missing)} items without their pictures, first {missing[:3]}")
with open(w / "items.csv", "w", newline="", encoding="utf-8") as handle:
    writer = csv.DictWriter(handle, fieldnames=["item_id", "frames", "seconds"])
    writer.writeheader()
    writer.writerows(items)
print(len(items), "items")
PY
if [ "$MODE" = dev ]; then WORDINGS="per_direction wide_or_not markings_first"; else WORDINGS=$WORDING; fi
export PATH="$A/serve-venv/bin:$PATH" CC=gcc VLLM_USE_FLASHINFER_SAMPLER=0

serve() {  # model name, checkpoint, revision
  echo "$(date "+%F %T") serving $1"
  "$A/serve-venv/bin/vllm" serve "$2" --revision "$3" --served-model-name "$1" \
    --host 127.0.0.1 --port 8000 --gpu-memory-utilization 0.85 --max-model-len 16384 \
    --limit-mm-per-prompt '{"image": 10, "video": 0}' --seed 0 --max-num-seqs 32 \
    --attention-backend TRITON_ATTN --enforce-eager --max-num-batched-tokens 16384 \
    --structured-outputs-config '{"backend": "xgrammar", "disable_any_whitespace": true}' \
    >> "$WORK/logs/$JOB-$1-vllm.log" 2>&1 &
  SERVER=$!
  for i in $(seq 1 360); do
    curl -sf http://127.0.0.1:8000/v1/models > /dev/null && break
    kill -0 $SERVER 2>/dev/null || { echo "vllm exited, see $JOB-$1-vllm.log"; return 1; }
    sleep 10
  done
  echo "$(date "+%F %T") server up"
}
stop() { kill $SERVER; wait $SERVER 2>/dev/null; echo "$(date "+%F %T") $1 done"; }
ask() {  # model, checkpoint@revision
  for pass in 1 2; do
    # shellcheck disable=SC2086
    "$PY" -u "$W/code/where_lanes_client.py" "$W/items.csv" "$W/frames" "$W/answers/$1" --model "$1" \
      --checkpoint "$2" --wordings $WORDINGS 2>&1 | tail -3
  done
}
Q=RedHatAI/Qwen3.8-27B-INT4 QR=91bd022d5b49442a868bc35008f6c21e1860edfa
G=google/gemma-4-31B-it-qat-w4a16-ct GR=52f3f65bc7a02d555763bc923bd1d9094898219d
if serve qwen3.8-27b $Q $QR; then
  ask qwen3.8-27b "$Q@$QR"
  if [ "$MODE" = dev ]; then
    for pass in 1 2; do
      "$PY" -u "$W/code/where_audit_client.py" "$W/items.csv" "$W/frames" "$W/answers/qwen3.8-27b" \
        --model qwen3.8-27b --checkpoint "$Q@$QR" 2>&1 | tail -3
    done
  fi
  stop qwen3.8-27b
fi
if serve gemma4-31b $G $GR; then ask gemma4-31b "$G@$GR"; stop gemma4-31b; fi
"$PY" - "$W" "$MODE" $WORDINGS <<'PY'
import csv, json, sys
from pathlib import Path
w, mode, wordings = Path(sys.argv[1]), sys.argv[2], sys.argv[3:]
plan = [(m, x) for m in ("qwen3.8-27b", "gemma4-31b") for x in wordings]
plan += [("qwen3.8-27b", "audit")] if mode == "dev" else []
items = [r["item_id"] for r in csv.DictReader(open(w / "items.csv", encoding="utf-8"))]
short = 0
with open(w / "answers.jsonl", "w", encoding="utf-8") as out:
    for model, wording in plan:
        good = 0
        for item in items:
            f = w / "answers" / model / wording / f"{item}.json"
            d = json.loads(f.read_text()) if f.is_file() else {}
            good += d.get("answer") is not None
            out.write(json.dumps({"item_id": item, "model": model, "wording": wording,
                                  "prompt_version": d.get("prompt_version", ""), "answer": d.get("answer"),
                                  "error": d.get("error") or ("" if d.get("answer") else "no answer"),
                                  "finish_reason": d.get("finish_reason", "")}, ensure_ascii=False) + "\n")
        print(f"{model} {wording}: {good} of {len(items)} valid")
        short += len(items) - good
open(w / "short.txt", "w").write(str(short))
PY
SHORT=$(cat "$W/short.txt" 2>/dev/null || echo 1)
if [ "$MODE" = dev ]; then TAB="--half development --audit"; else TAB="--half test --wordings $WORDING"; fi
# shellcheck disable=SC2086
"$PY" "$W/code/where_lanes_tables.py" "$W/answers.jsonl" "$W/code/jaad_items.csv" "$W/result" $TAB \
  > /dev/null || echo "tabulation failed"
{ echo "LANES_RESULT_BEGIN $JOB $(date "+%F %T")"; echo "answers missing or invalid: $SHORT"
  cat "$W/result/lanes_result.txt" 2>/dev/null || echo "no result file"; echo "LANES_RESULT_END"; } \
  | tee "$W/lanes_result_print.txt" >&3
cp "$W/lanes_result_print.txt" "$OUT/$JOB.result.txt" 2>/dev/null
(cd "$W" && tar -cf "$OUT/$JOB.tar.part" answers.jsonl items.csv result code && cd "$OUT" \
  && mv "$JOB.tar.part" "$JOB.tar" && sha256sum "$JOB.tar" > "$JOB.tar.sha256") && echo "packed $OUT/$JOB.tar" \
  || echo "packing failed"
if [ "$SHORT" != 0 ]; then echo "$(date "+%F %T") WHERE_LANES_INCOMPLETE: $SHORT answers missing or invalid"; exit 1; fi
echo "$(date "+%F %T") WHERE_LANES_DONE"
