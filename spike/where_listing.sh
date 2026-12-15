#!/bin/sh
# Read-only listing on the Spike volume (CPU pod, no download, no file-server read), written to the bucket:
#   evidence.txt  every kept person folder of the jaywalking runs: <run>/evidence/<video_key>/<folder> <context frames>
#   jaad.txt      what the JAAD folder holds (folders, file counts by kind, one annotation example of each kind)
#   models.txt    whether the street-audit vLLM environment and the two audit models are cached on the volume
# OUT is the bucket folder seen by the pod (/mnt/globalwalk/bucket/external-bucket/...).
set -u
WORK=/mnt/globalwalk/crowd-jaywalking
JAAD=/mnt/globalwalk/jaad
OUT=${OUT:?set OUT}
mkdir -p "$OUT"
echo "$(date '+%F %T') start"
cd "$WORK/results" && for d in */evidence/*/person_*; do
  [ -d "$d" ] && echo "$d $(ls "$d" | grep -c '_context\.jpg$')"
done > "$OUT/evidence.txt"
echo "evidence folders: $(wc -l < "$OUT/evidence.txt")"
{
  echo "== $JAAD, depth 2"; find "$JAAD" -maxdepth 2 -type d | sort
  echo "== files by top folder and extension"
  find "$JAAD" -type f | awk -F/ '{n=split($NF,a,"."); print $5, (n>1?a[n]:"-")}' | sort | uniq -c
  echo "== other JAAD folders on the volume (depth 3)"
  find /mnt/globalwalk -maxdepth 3 -iname '*jaad*' 2>/dev/null
  for k in annotations annotations_attributes annotations_appearance annotations_traffic annotations_vehicle; do
    f=$(ls "$JAAD/$k" 2>/dev/null | head -1)
    [ -n "$f" ] && { echo "== example $k/$f (first 60 lines)"; head -60 "$JAAD/$k/$f"; }
  done
  for f in "$JAAD"/split_ids/*/* "$JAAD"/*.txt "$JAAD"/*.py; do [ -f "$f" ] && echo "== $f: $(wc -l < "$f") lines"; done
} > "$OUT/jaad.txt" 2>&1
{
  ls -d "$WORK"/audit/serve-venv/bin/vllm "$WORK"/hf/hub/models--* 2>&1
  du -sh "$WORK"/hf/hub/models--* 2>&1
  "$WORK"/audit/serve-venv/bin/python -c "import vllm; print('vllm', vllm.__version__)" 2>&1 | tail -1
  ls "$WORK"/audit/vlm-street-audit 2>&1 | head; ls "$WORK"/logs | grep -i "gemma-vlm\|audit-vlm" 2>&1
  grep -h "vllm serve\|served-model-name\|Starting vLLM\|mm_processor\|non-default args" \
    "$WORK"/logs/crowd-jay-gemma-vlm-vllm.log 2>/dev/null | head -5 | cut -c1-600
} > "$OUT/models.txt" 2>&1
echo "$(date '+%F %T') LISTING_DONE"
