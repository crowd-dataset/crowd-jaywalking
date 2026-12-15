#!/bin/sh
# CPU job on Spike: JAAD's per-pedestrian attributes and scene tags for the people stage 2 labelled on JAAD.
# Scripts and the person table come base64+gzip in SCENE_B64, ATTR_B64 and PERSONS_B64. JAAD's annotations/ and
# annotations_traffic/ are read from $KEEP (kept there by the scene-label job); annotations_attributes/ is taken from
# the public JAAD repository (MIT licence, annotation files only, no clips) if it is not there yet, and kept in $KEEP.
set -eu
W=/tmp/jaad-attrs
KEEP=/mnt/globalwalk/jaad
OUT=/mnt/globalwalk/crowd-jaywalking/jaad_scene_labels
mkdir -p "$W" "$OUT"
cd "$W"
PY=$(command -v python3 || echo /app/.venv/bin/python)
echo "$(date '+%F %T') start"
echo "$PERSONS_B64" | base64 -d | gunzip > persons.csv
echo "$SCENE_B64" | base64 -d | gunzip > jaad_scene_labels.py
echo "$ATTR_B64" | base64 -d | gunzip > jaad_attribute_labels.py
if [ ! -d "$KEEP/annotations_attributes" ]; then
  echo "fetching annotations_attributes from the public JAAD repository"
  "$PY" - <<'EOF'
import io, tarfile, urllib.request
url = "https://codeload.github.com/ykotseruba/JAAD/tar.gz/refs/heads/JAAD_2.0"
data = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "research-client"}), timeout=600).read()
with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
    members = [m for m in tar.getmembers() if m.isfile() and m.name.split("/")[1:2] == ["annotations_attributes"]]
    for m in members:
        m.name = "/".join(m.name.split("/")[1:])
    tar.extractall("/mnt/globalwalk/jaad", members=members)
print(len(members), "attribute files")
EOF
fi
ls "$KEEP"
"$PY" jaad_attribute_labels.py persons.csv "$KEEP" "$OUT/jaad_attribute_labels.csv"
echo "$(date '+%F %T') done"
