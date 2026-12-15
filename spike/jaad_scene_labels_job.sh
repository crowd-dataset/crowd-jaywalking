#!/bin/sh
# CPU job on Spike: JAAD's scene annotation for the people stage 2 labelled on JAAD (spike/jaad_scene_labels.py).
# The script and the person table come base64+gzip in SCRIPT_B64 and PERSONS_B64. JAAD's annotation folders are
# used from the project volume if they are there; otherwise only annotations/ and annotations_traffic/ are taken from
# the public JAAD repository (MIT licence, no clips) and kept in $KEEP for later use. The result goes to $OUT.
set -eu
W=/tmp/jaad-labels
KEEP=/mnt/globalwalk/jaad
OUT=/mnt/globalwalk/crowd-jaywalking/jaad_scene_labels
mkdir -p "$W" "$OUT"
cd "$W"
PY=$(command -v python3 || echo /app/.venv/bin/python)
echo "$(date '+%F %T') start, python $PY"
echo "$PERSONS_B64" | base64 -d | gunzip > persons.csv
echo "$SCRIPT_B64" | base64 -d | gunzip > jaad_scene_labels.py
echo "JAAD folders already on the volume (depth 3):"
timeout 300 find /mnt/globalwalk -maxdepth 3 -iname '*jaad*' 2>/dev/null || true
J=""
for d in "$KEEP" /mnt/globalwalk/JAAD /mnt/globalwalk/crowd-jaywalking/jaad /mnt/globalwalk/crowd-jaywalking/data/JAAD; do
  if [ -d "$d/annotations_traffic" ] && [ -d "$d/annotations" ]; then J="$d"; break; fi
done
if [ -z "$J" ]; then
  echo "fetching JAAD annotation folders from the public repository"
  "$PY" - <<'EOF'
import io, tarfile, urllib.request
url = "https://codeload.github.com/ykotseruba/JAAD/tar.gz/refs/heads/JAAD_2.0"
data = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "research-client"}), timeout=600).read()
with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
    members = [m for m in tar.getmembers() if m.isfile() and m.name.split("/")[1:2] in (["annotations"], ["annotations_traffic"])]
    for m in members:
        m.name = "JAAD/" + "/".join(m.name.split("/")[1:])
    tar.extractall("/tmp/jaad-labels", members=members)
print(len(members), "annotation files")
EOF
  J="$W/JAAD"
  mkdir -p "$KEEP" && cp -r "$J/annotations" "$J/annotations_traffic" "$KEEP/" && echo "annotation folders kept in $KEEP"
fi
echo "JAAD root: $J"
"$PY" jaad_scene_labels.py persons.csv "$J" "$OUT/jaad_scene_labels.csv"
echo "per-person table: $OUT/jaad_scene_labels.csv"
echo "$(date '+%F %T') done"
