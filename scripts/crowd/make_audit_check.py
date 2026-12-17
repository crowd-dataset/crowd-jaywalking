"""Check the street audit by hand: draw windows, write a labelling page, score the raters against the VLM.

The audit (spike/audit_client.py) codes each 10-second window's crossing facility from five frames. This draws
--per-country answered windows at random from each country (seed 0), so the check covers every country, and asks
raters the audit's two questions without showing the VLM's answer:
  1. Is there a purpose-built pedestrian crossing in view in any frame?
     none / marked (zebra, no signal) / signalised / other (bridge, underpass, raised table) / can't tell
  2. Would people walking here need to cross this road (things to reach on both sides)?   yes / no / can't tell
The analysis uses "no facility" (question 1 is none), so agreement is reported on that, and on all four classes.

    # 1. the sample (writes <out>/sample.csv, which spike/audit_frames.py reads to cut the frames again)
    python3 -I scripts/crowd/make_audit_check.py sample results/audit_windows.csv <answers folder> --output <out>
    # 2. the page, once the frames are in <out>/frames/<clip_id>/frame_00N.jpg
    python3 -I scripts/crowd/make_audit_check.py page --output <out>
    # 3. agreement: each rater against the VLM, and the raters with each other
    python3 -I scripts/crowd/make_audit_check.py score <out>/sample.csv audit_check_*.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

FACILITY = [("none", "None"), ("marked", "Marked (zebra, no signal)"), ("signalised", "Signalised"),
            ("other", "Other (bridge, underpass, raised)"), ("unclear", "Can't tell")]
DEMAND = [("yes", "Yes"), ("no", "No"), ("unclear", "Can't tell")]
VLM_CLASS = {"none": "none", "marked": "marked", "marked_with_refuge": "marked", "signalised": "signalised",
             "signalised_with_refuge": "signalised", "grade_separated": "other", "raised": "other"}

PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width">
<title>Street audit check</title><style>
body{font:14px/1.45 system-ui,sans-serif;margin:0;background:#f6f6f4;color:#222}
header{position:sticky;top:0;background:#fff;border-bottom:1px solid #ddd;padding:10px 16px;display:flex;gap:16px;
align-items:center;flex-wrap:wrap;z-index:2}main{max-width:1200px;margin:0 auto;padding:16px}
.w{background:#fff;border:1px solid #ddd;border-radius:8px;padding:12px;margin:0 0 20px}
.frames{display:grid;grid-template-columns:repeat(auto-fill,minmax(220px,1fr));gap:6px}
.frames img{width:100%;border-radius:4px;cursor:zoom-in}.q{margin:10px 0 0}.q b{display:block;margin-bottom:4px}
label{margin-right:16px;white-space:nowrap}.done{border-color:#2a7d4f}
#big{position:fixed;inset:0;background:rgba(0,0,0,.85);display:none;align-items:center;justify-content:center;z-index:9}
#big img{max-width:96vw;max-height:94vh}</style></head><body>
<header><b>Street audit check</b><span id="count"></span>
<label>Rater <input id="rater" placeholder="your name"></label><button id="export">Export CSV</button></header>
<main><p>Each row is five frames, two seconds apart, from a 10-second stretch of dashcam footage. <b>1.</b> Is a
purpose-built pedestrian crossing in view in any frame (on this road, ahead or beside)? Signalised means it has
pedestrian or traffic signals for it. <b>2.</b> Would people walking here need to cross this road (homes, shops,
stops or paths on both sides)? Click a frame to enlarge it. Answers stay in this browser; export them when done.</p>
@@WINDOWS@@</main><div id="big"><img alt=""></div>
<script>
const KEY='audit-check-v1';let a={};try{a=JSON.parse(localStorage.getItem(KEY)||'{}')}catch(e){}
const save=()=>{try{localStorage.setItem(KEY,JSON.stringify(a))}catch(e){}};
const n=document.querySelectorAll('.w').length;
function count(){let d=0;document.querySelectorAll('.w').forEach(c=>{const v=a[c.id]||{};const ok=v.q1&&v.q2;
c.classList.toggle('done',!!ok);d+=ok?1:0});document.getElementById('count').textContent=d+' of '+n+' answered'}
document.querySelectorAll('input[type=radio]').forEach(r=>{const[id,q]=r.name.split('|');const v=a[id]||{};
if(v[q]===r.value)r.checked=true;r.onchange=()=>{a[id]=a[id]||{};a[id][q]=r.value;save();count()}});
const rater=document.getElementById('rater');try{rater.value=localStorage.getItem(KEY+'-rater')||''}catch(e){}
rater.oninput=()=>{try{localStorage.setItem(KEY+'-rater',rater.value)}catch(e){}};
document.getElementById('export').onclick=()=>{
const rows=[['window_id','rater','crossing_facility','crossing_demand']];
document.querySelectorAll('.w').forEach(c=>{const v=a[c.id]||{};rows.push([c.id,rater.value,v.q1||'',v.q2||''])});
const blob=new Blob([rows.map(r=>r.join(',')).join('\\n')],{type:'text/csv'});const l=document.createElement('a');
l.href=URL.createObjectURL(blob);l.download='audit_check_'+(rater.value||'rater').replace(/\\W+/g,'_')+'.csv';l.click()};
const big=document.getElementById('big');document.querySelectorAll('.frames img').forEach(i=>i.onclick=()=>{
big.firstElementChild.src=i.src;big.style.display='flex'});big.onclick=()=>big.style.display='none';count();
</script></body></html>"""


def radio(window_id: str, question: str, values: list[tuple[str, str]]) -> str:
    return "".join(f'<label><input type="radio" name="{window_id}|{question}" value="{v}"> {t}</label>'
                   for v, t in values)


def kappa(pairs: list[tuple[str, str]]) -> tuple[float, float, int]:
    """Cohen's kappa and raw agreement of label pairs."""
    n = len(pairs)
    if not n:
        return float("nan"), float("nan"), 0
    observed = sum(x == y for x, y in pairs) / n
    left, right = Counter(x for x, _ in pairs), Counter(y for _, y in pairs)
    expected = sum(left[c] * right[c] for c in left) / n / n
    return (observed - expected) / (1 - expected) if expected < 1 else 1.0, observed, n


def sample(arguments: argparse.Namespace) -> None:
    by_country = defaultdict(list)
    with arguments.windows.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            path = arguments.answers / f"{row['clip_id']}.json"
            answer = json.loads(path.read_text(encoding="utf-8")).get("answer") if path.is_file() else None
            if answer:
                row["vlm_facility"] = VLM_CLASS[answer["crossing"]["crossing_facility"]]
                row["vlm_demand"] = "yes" if answer["crossing"]["crossing_demand"] else "no"
                by_country[row["country"]].append(row)
    rng = random.Random(arguments.seed)
    rows = [r for c in sorted(by_country)
            for r in rng.sample(by_country[c], min(arguments.per_country, len(by_country[c])))]
    rng.shuffle(rows)
    for number, row in enumerate(rows, start=1):
        row["window_id"] = f"w{number:03d}"
    arguments.output.mkdir(parents=True, exist_ok=True)
    with (arguments.output / "sample.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["window_id", *list(rows[0])[:-1]])
        writer.writeheader()
        writer.writerows(rows)
    classes = Counter(r["vlm_facility"] for r in rows)
    print(f"{len(rows)} windows from {len(by_country)} countries; VLM classes {classes}")


def page(arguments: argparse.Namespace) -> None:
    with (arguments.output / "sample.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    blocks, missing = [], 0
    for row in rows:
        frames = sorted((arguments.output / "frames" / row["clip_id"]).glob("frame_*.jpg"))
        if not frames:
            missing += 1
            continue
        images = "".join(f'<img loading="lazy" src="frames/{row["clip_id"]}/{f.name}" alt="">' for f in frames)
        wid = row["window_id"]
        blocks.append(f'<section class="w" id="{wid}"><b>{wid}</b><div class="frames">{images}</div>'
                      f'<div class="q"><b>1. Purpose-built pedestrian crossing in view?</b>'
                      f'{radio(wid, "q1", FACILITY)}'
                      f'</div><div class="q"><b>2. Would people walking here need to cross this road?</b>'
                      f'{radio(wid, "q2", DEMAND)}</div></section>')
    (arguments.output / "index.html").write_text(PAGE.replace("@@WINDOWS@@", "\n".join(blocks)), encoding="utf-8")
    print(f"{len(blocks)} windows on the page, {missing} without frames")


def score(arguments: argparse.Namespace) -> None:
    with arguments.sample.open(encoding="utf-8-sig", newline="") as handle:
        vlm = {r["window_id"]: r for r in csv.DictReader(handle)}
    raters = {}
    for path in arguments.ratings:
        with path.open(encoding="utf-8-sig", newline="") as handle:
            rows = [r for r in csv.DictReader(handle) if r["crossing_facility"]]
        # one file per rater (the offline page) or the review form's export with all reviewers in one file
        for name in dict.fromkeys(r["rater"] for r in rows):
            raters[name or path.stem] = {r["window_id"]: r for r in rows if r["rater"] == name}
    report = {}

    def compare(a: dict, b: dict, key_a: str, key_b: str) -> dict:
        shared = [w for w in a if w in b and a[w][key_a] != "unclear" and b[w][key_b] != "unclear"]
        binary = [(a[w][key_a] == "none", b[w][key_b] == "none") for w in shared]
        four = [(a[w][key_a], b[w][key_b]) for w in shared]
        k2, p2, n = kappa(binary)
        k4, p4, _ = kappa(four)
        return {"n": n, "no_facility_kappa": round(k2, 3), "no_facility_agreement": round(p2, 3),
                "four_class_kappa": round(k4, 3), "four_class_agreement": round(p4, 3)}

    for name, answers in raters.items():
        for_vlm = {w: {"crossing_facility": v["vlm_facility"], "crossing_demand": v["vlm_demand"]}
                   for w, v in vlm.items()}
        result = compare(answers, for_vlm, "crossing_facility", "crossing_facility")
        demand = [(answers[w]["crossing_demand"], for_vlm[w]["crossing_demand"]) for w in answers
                  if answers[w]["crossing_demand"] in ("yes", "no")]
        result["demand_kappa"], result["demand_agreement"], _ = (round(x, 3) for x in kappa(demand))
        # How the VLM's "none" holds up: of the windows the VLM codes without a facility, the share the rater agrees.
        coded_none = [w for w in answers
                      if vlm[w]["vlm_facility"] == "none" and answers[w]["crossing_facility"] != "unclear"]
        result["vlm_none_confirmed"] = round(sum(answers[w]["crossing_facility"] == "none" for w in coded_none)
                                             / max(len(coded_none), 1), 3)
        report[f"{name} vs VLM"] = result
    names = list(raters)
    for i, left in enumerate(names):
        for right in names[i + 1:]:
            report[f"{left} vs {right}"] = compare(raters[left], raters[right],
                                                   "crossing_facility", "crossing_facility")
    print(json.dumps(report, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("sample")
    one.add_argument("windows", type=Path)
    one.add_argument("answers", type=Path)
    one.add_argument("--per-country", type=int, default=5)
    one.add_argument("--seed", type=int, default=0)
    one.add_argument("--output", type=Path, required=True)
    two = commands.add_parser("page")
    two.add_argument("--output", type=Path, required=True)
    three = commands.add_parser("score")
    three.add_argument("sample", type=Path)
    three.add_argument("ratings", nargs="+", type=Path)
    arguments = parser.parse_args()
    {"sample": sample, "page": page, "score": score}[arguments.command](arguments)


if __name__ == "__main__":
    main()
