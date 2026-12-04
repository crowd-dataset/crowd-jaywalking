"""Draw a stratified sample of unmarked-crossing claims for human validation, and write a labelling page.

Population: the people stage 2 labelled JAYWALKING in the segments the country tables count (crossed the road without a zebra crossing, signal or crossing
sign in view) in the finished runs, each segment counted once. Sample: --per-continent claims at random from
each continent (all of them where there are fewer), so the precision can be reported per region. For each claim
the page shows the six evidence frames the VLM judged on (the person boxed), the zoom of the middle frame and the
trajectory, and asks two questions:
  1. Does the boxed person cross the carriageway (the part of the road for vehicles)?   yes / no / can't tell
  2. Where they cross, is there a zebra crossing, a pedestrian signal or a crossing sign?   yes / no / can't tell
A claim is correct when the answers are yes and no. Each rater's answers stay in their browser and are
exported as a CSV (rater name in the file); claims are shown in a fixed random order, the stage 2 label is not.

Evidence folders missing locally (runs whose evidence was not copied) are listed in missing_evidence.txt; copy them
in and run again with the same seed to keep the sample.

    uv run python scripts/crowd/make_validation_sample.py ~/crowd-jaywalking-results \
        --summaries paper_data/stats/summary_*.json --output ~/crowd-jaywalking-results/validation
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import random
import shutil
from collections import defaultdict
from pathlib import Path, PureWindowsPath

MACHINE_ORDER = ["spike", "spark", "wsl5090"]


def claims(root: Path, runs: set[str], keys: set[str]) -> list[dict]:
    found, seen = [], set()
    for machine in MACHINE_ORDER:
        for run in sorted(p for p in (root / machine).glob("*") if (p / "details").is_dir() and p.name in runs):
            for path in sorted((run / "details").glob("*.json")):
                payload = json.loads(path.read_text(encoding="utf-8"))
                key = payload["video_key"]
                if key in seen or key not in keys:
                    continue
                seen.add(key)
                video_path = payload["result"]["video_path"]
                stem = (PureWindowsPath(video_path) if "\\" in video_path else Path(video_path)).stem
                meta = payload.get("segment", {}).get("metadata", {})
                for person in payload["result"]["person_decisions"]:
                    if person["label"] == "JAYWALKING":
                        found.append({"machine": machine, "run": run.name, "video_key": key, "stem": stem,
                                      "person_id": person["person_id"], "country": meta.get("country", ""),
                                      "continent": meta.get("continent", "Unknown"),
                                      "locality": meta.get("locality", "")})
    return found


def evidence_folder(root: Path, claim: dict) -> Path | None:
    base = root / claim["machine"] / claim["run"] / "evidence" / claim["stem"]
    return next(iter(sorted(base.glob(f"person_{claim['person_id']}_transition_*"))), None)


PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Crossing validation</title><style>
body{font:15px/1.45 system-ui,sans-serif;margin:0;background:#f6f6f4;color:#222}
header{position:sticky;top:0;background:#fff;border-bottom:1px solid #ddd;padding:10px 16px;z-index:2;display:flex;
gap:12px;align-items:center;flex-wrap:wrap}
main{max-width:1200px;margin:0 auto;padding:16px}
.claim{background:#fff;border:1px solid #ddd;border-radius:8px;padding:12px;margin:0 0 20px}
.frames{display:grid;grid-template-columns:repeat(auto-fill,minmax(260px,1fr));gap:6px}
.frames img{width:100%;border-radius:4px;cursor:zoom-in}.q{margin:10px 0 0}.q b{display:block;margin-bottom:4px}
label{margin-right:16px;white-space:nowrap}.done{border-color:#2a7d4f}
#big{position:fixed;inset:0;background:rgba(0,0,0,.85);display:none;align-items:center;justify-content:center;z-index:9}
#big img{max-width:96vw;max-height:94vh}</style></head><body>
<header><b>Crossing validation</b><span id="count"></span>
<label>Rater <input id="rater" placeholder="your name"></label><button id="export">Export CSV</button></header>
<main><p>For each person in the red box: <b>1.</b> Do they cross the carriageway (the part of the road for vehicles,
not a footway, car park or square)? <b>2.</b> Where they cross, is there a zebra crossing, a pedestrian signal or a
crossing sign? Click a frame to enlarge it. Answers are kept in this browser; export them when you are done.</p>
@@CLAIMS@@</main><div id="big"><img alt=""></div>
<script>
const KEY='crossing-validation-v1';let a={};try{a=JSON.parse(localStorage.getItem(KEY)||'{}')}catch(e){}
const save=()=>{try{localStorage.setItem(KEY,JSON.stringify(a))}catch(e){}};
const n=document.querySelectorAll('.claim').length;
function count(){let d=0;document.querySelectorAll('.claim').forEach(c=>{const v=a[c.id]||{};
const ok=v.q1&&(v.q1!=='yes'||v.q2);c.classList.toggle('done',!!ok);d+=ok?1:0});
document.getElementById('count').textContent=d+' of '+n+' answered'}
document.querySelectorAll('input[type=radio]').forEach(r=>{const v=a[r.name.split('|')[0]]||{};
if(v[r.name.split('|')[1]]===r.value)r.checked=true;r.onchange=()=>{const[id,q]=r.name.split('|');
a[id]=a[id]||{};a[id][q]=r.value;save();count()}});
const rater=document.getElementById('rater');try{rater.value=localStorage.getItem(KEY+'-rater')||''}catch(e){}
rater.oninput=()=>{try{localStorage.setItem(KEY+'-rater',rater.value)}catch(e){}};
document.getElementById('export').onclick=()=>{const rows=[['claim_id','rater','crosses_carriageway',
'crossing_facility_at_crossing']];document.querySelectorAll('.claim').forEach(c=>{const v=a[c.id]||{};
rows.push([c.id,rater.value,v.q1||'',v.q2||''])});const blob=new Blob([rows.map(r=>r.join(',')).join('\\n')],
{type:'text/csv'});const l=document.createElement('a');l.href=URL.createObjectURL(blob);
l.download='validation_'+(rater.value||'rater').replace(/\\W+/g,'_')+'.csv';l.click()};
const big=document.getElementById('big');document.querySelectorAll('.frames img').forEach(i=>i.onclick=()=>{
big.firstElementChild.src=i.src;big.style.display='flex'});big.onclick=()=>big.style.display='none';count();
</script></body></html>"""


def radio(claim_id: str, question: str, values: list[tuple[str, str]]) -> str:
    return "".join(f'<label><input type="radio" name="{claim_id}|{question}" value="{v}"> {t}</label>'
                   for v, t in values)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", type=Path, help="folder with spike/, spark/ and wsl5090/ result copies")
    parser.add_argument("--summaries", nargs="+", type=Path, required=True,
                        help="the run summaries of the country tables: only their runs and segments are drawn")
    parser.add_argument("--per-continent", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()

    runs, keys = set(), set()
    for path in arguments.summaries:
        part = json.loads(path.read_text(encoding="utf-8"))
        runs.update(part["failed_by_run"])
        keys.update(s["video_key"] for s in part["segments"])
    pool = claims(arguments.root, runs, keys)
    by_continent = defaultdict(list)
    for claim in pool:
        by_continent[claim["continent"]].append(claim)
    rng = random.Random(arguments.seed)
    sample = []
    for name in sorted(by_continent):
        group = by_continent[name]
        for claim in rng.sample(group, min(arguments.per_continent, len(group))):
            sample.append(dict(claim, population=len(group)))
    rng.shuffle(sample)

    images = arguments.output / "img"
    images.mkdir(parents=True, exist_ok=True)
    blocks, rows, missing = [], [], []
    for number, claim in enumerate(sample, start=1):
        claim_id = f"c{number:03d}"
        folder = evidence_folder(arguments.root, claim)
        frames = sorted(folder.glob("frame_*_context.jpg")) if folder else []
        if not frames:
            missing.append(f"{claim['machine']}/{claim['run']}/evidence/{claim['stem']}/person_{claim['person_id']}_*")
            continue
        middle = frames[len(frames) // 2].name.replace("_context", "_focus")
        trajectory = frames[-1].name.replace("_context", "_trajectory")
        shown = []
        for k, name in enumerate([f.name for f in frames] + [middle, trajectory]):
            if (folder / name).is_file():
                target = images / f"{claim_id}_{k}.jpg"
                shutil.copyfile(folder / name, target)
                shown.append(f'<img loading="lazy" src="img/{target.name}" alt="">')
        blocks.append(f'<section class="claim" id="{claim_id}"><b>{claim_id}</b><div class="frames">{"".join(shown)}'
                      f'</div><div class="q"><b>1. Does the boxed person cross the carriageway?</b>'
                      f'{radio(claim_id, "q1", [("yes", "Yes"), ("no", "No"), ("unclear", "Cannot tell")])}</div>'
                      f'<div class="q"><b>2. If so, is there a zebra crossing, pedestrian signal or crossing sign '
                      f'where they cross?</b>{radio(claim_id, "q2", [("yes", "Yes"), ("no", "No"), ("unclear", "Cannot tell")])}'
                      f'</div></section>')
        rows.append({"claim_id": claim_id, **{k: claim[k] for k in ("continent", "country", "locality", "machine",
                                                                     "run", "video_key", "person_id", "population")}})
    (arguments.output / "index.html").write_text(PAGE.replace("@@CLAIMS@@", "\n".join(blocks)), encoding="utf-8")
    with (arguments.output / "sample.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (arguments.output / "missing_evidence.txt").write_text("\n".join(missing) + "\n", encoding="utf-8")
    sizes = {k: len(v) for k, v in sorted(by_continent.items())}
    print(f"{len(pool)} claims by continent {sizes}; {len(rows)} on the page, {len(missing)} without local evidence")
    print(html.escape(str(arguments.output / 'index.html')))


if __name__ == "__main__":
    main()
