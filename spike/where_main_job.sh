#!/bin/bash
# GPU job on Spike: the main coding of where people cross with ONE frozen wording ($WORDING, its hash $FROZEN):
#   - the sampled crossings whose pictures are assembled in <WORK>/where/sample_frames (main_sample_items.csv),
#   - JAAD's test half (jaad_test_items.csv; pictures from alam-jobs/crowd-jay-where-jaad-test/jaad_test.tar),
#   both audit models; and the street audit's unchanged prompt (spike/where_audit_client.py) on the crossings of
#   audit_prompt_300.csv that have pictures, primary model only.
# Served as the street audit (spike/where_dev_job.sh). Answers in $W/answers/<model>/<wording|audit>/<item>.json and
# one table $W/answers_table.csv (item, model, wording, prompt version, every code, evidence, error), packed with
# the item lists into the bucket as alam-where/$JOB.tar. Nothing is tabulated here. The job exits non-zero when any
# item with pictures lacks a valid answer.
set -u
WORK=/mnt/globalwalk/crowd-jaywalking
A=$WORK/audit
JOB=${RUNAI_JOB_NAME:-${JOB_NAME:-local}}
W=$WORK/where/$JOB
OUT=/mnt/globalwalk/bucket/external-bucket/alam-where
AUDIT_PROMPT=96eb454ada88
WORDING=${WORDING:?set WORDING}
FROZEN=${FROZEN:?set FROZEN}
export HF_HOME="$WORK/hf"
mkdir -p "$WORK/logs" "$W/frames" "$W/code" "$OUT"
exec >> "$WORK/logs/$JOB.log" 2>&1
echo "$(date "+%F %T") job $JOB started, wording $WORDING ($FROZEN)"
cp "$BUNDLE"/*.py "$BUNDLE"/*.csv "$W/code/" || exit 1
[ -f "$W/frames/.done" ] || { tar -xf "$JAAD_TAR" -C "$W/frames" && touch "$W/frames/.done"; } || exit 1
ln -sfn "$WORK/where/sample_frames" "$W/frames/sample"
PY="$A/serve-venv/bin/python"
export PYTHONPATH="$A/vlm-street-audit/src:$W/code"
"$PY" - "$W" "$WORDING" "$FROZEN" "$AUDIT_PROMPT" <<'PY' || { echo "item lists or prompt check failed"; exit 1; }
import csv, re, sys
from pathlib import Path
from vlm_street_audit.vlm import prompt_version as audit_version
import where_prompt
w, wording, frozen, audit = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]
print("prompt", wording, where_prompt.prompt_version(wording), "audit", audit_version("audit"))
if where_prompt.prompt_version(wording) != frozen or audit_version("audit") != audit:
    sys.exit("prompt hash differs from the frozen one")
frames = w / "frames"
def pictures(folder):
    found = sorted((frames / "sample" / folder).glob("frame_*_context.jpg"),
                   key=lambda p: int(re.search(r"frame_(\d+)_", p.name).group(1)))
    return found
items, audit_items = [], []
for name, target in (("main_sample_items.csv", items), ("audit_prompt_300.csv", audit_items)):
    for r in csv.DictReader(open(w / "code" / name, encoding="utf-8")):
        if not r["folder"]:
            continue
        found = pictures(r["folder"])
        if len(found) != int(r["expected_frames"]):
            sys.exit(f"{r['item_id']}: {len(found)} pictures, expected {r['expected_frames']}")
        first, last = (int(re.search(r"frame_(\d+)_", p.name).group(1)) for p in (found[0], found[-1]))
        target.append({"item_id": r["item_id"], "frames": ";".join(str(p.relative_to(frames)) for p in found),
                       "seconds": round(max(last - first, 1) / float(r["fps"]), 3)})
for r in csv.DictReader(open(w / "code" / "jaad_test_items.csv", encoding="utf-8")):
    items.append({"item_id": r["item_id"], "frames": r["frames"], "seconds": ""})
for name, rows in (("items.csv", items), ("audit_items.csv", audit_items)):
    with open(w / name, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["item_id", "frames", "seconds"])
        writer.writeheader()
        writer.writerows(rows)
print(len(items), "items,", len(audit_items), "audit-prompt items")
PY
export PATH="$A/serve-venv/bin:$PATH" CC=gcc VLLM_USE_FLASHINFER_SAMPLER=0

serve() {  # model name, checkpoint, revision; then the commands of "ask"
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
    "$PY" -u "$W/code/where_client.py" "$W/items.csv" "$W/frames" "$W/answers/$1" --model "$1" --checkpoint "$2" \
      --wordings "$WORDING" 2>&1 | tail -3
  done
}
Q=RedHatAI/Qwen3.8-27B-INT4 QR=91bd022d5b49442a868bc35008f6c21e1860edfa
G=google/gemma-4-31B-it-qat-w4a16-ct GR=52f3f65bc7a02d555763bc923bd1d9094898219d
if serve qwen3.8-27b $Q $QR; then
  ask qwen3.8-27b "$Q@$QR"
  for pass in 1 2; do
    "$PY" -u "$W/code/where_audit_client.py" "$W/audit_items.csv" "$W/frames" "$W/answers/qwen3.8-27b" \
      --model qwen3.8-27b --checkpoint "$Q@$QR" 2>&1 | tail -3
  done
  stop qwen3.8-27b
fi
if serve gemma4-31b $G $GR; then ask gemma4-31b "$G@$GR"; stop gemma4-31b; fi
"$PY" - "$W" "$WORDING" <<'PY'
import csv, json, sys
from pathlib import Path
w, wording = Path(sys.argv[1]), sys.argv[2]
rows, short = [], 0
plan = [("qwen3.8-27b", wording, "items.csv"), ("gemma4-31b", wording, "items.csv"),
        ("qwen3.8-27b", "audit", "audit_items.csv")]
for model, kind, name in plan:
    for item in (r["item_id"] for r in csv.DictReader(open(w / name, encoding="utf-8"))):
        f = w / "answers" / model / kind / f"{item}.json"
        d = json.loads(f.read_text()) if f.is_file() else {}
        a = d.get("answer")
        short += a is None
        row = {"item_id": item, "model": model, "wording": kind, "prompt_version": d.get("prompt_version", ""),
               "error": d.get("error") or ("" if a else "no answer"), "finish_reason": d.get("finish_reason", "")}
        if a and kind != "audit":
            row.update({**a["road"], **a["person"]})
        elif a:
            row.update({"road_type": a["scene"]["road_type"], "number_of_lanes": a["road"]["number_of_lanes"],
                        "median": a["road"]["median"], "pedestrian_fencing": a["road"]["pedestrian_fencing"],
                        "zebra_crossing_visible": a["scene"]["zebra_crossing_visible"],
                        "traffic_signal_visible": a["scene"]["traffic_signal_visible"]})
        rows.append(row)
fields = ["item_id", "model", "wording", "prompt_version", "road_type", "zebra_crossing_visible",
          "traffic_signal_visible", "number_of_lanes", "median", "pedestrian_fencing", "crossed", "junction",
          "lanes_crossed", "evidence", "finish_reason", "error"]
with open(w / "answers_table.csv", "w", newline="", encoding="utf-8") as handle:
    writer = csv.DictWriter(handle, fieldnames=fields, restval="")
    writer.writeheader()
    writer.writerows(rows)
print(len(rows), "rows in answers_table.csv,", short, "without a valid answer")
open(w / "short.txt", "w").write(str(short))
PY
(cd "$W" && tar -cf "$OUT/$JOB.tar.part" answers_table.csv items.csv audit_items.csv code && cd "$OUT" \
  && mv "$JOB.tar.part" "$JOB.tar" && sha256sum "$JOB.tar" > "$JOB.tar.sha256") && echo "packed $OUT/$JOB.tar" \
  || echo "packing failed"
SHORT=$(cat "$W/short.txt" 2>/dev/null || echo 1)
if [ "$SHORT" != 0 ]; then echo "$(date "+%F %T") WHERE_MAIN_INCOMPLETE: $SHORT answers missing or invalid"; exit 1; fi
echo "$(date "+%F %T") WHERE_MAIN_DONE"
