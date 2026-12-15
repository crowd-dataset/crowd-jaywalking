"""Tables of the development stage of the coding of where people cross (answers of spike/where_client.py).

On JAAD's development half (people who cross; jaad_items.csv of scripts/jaad/jaad_crossing_pictures.py), per model
and wording, on videos whose road type is street:
  junction  JAAD's intersection yes -> at_junction, no -> between_junctions; the model's cannot_tell and
            not_applicable are one category of their own ("non_answer"), so they count as disagreement
  lanes     JAAD's num_lanes 1, 2, 3, 4 or more -> lanes_crossed; non-answers as above
Unweighted Cohen's kappa for each, 95% percentile intervals from 2,000 bootstrap draws over people (numpy PCG64, seed
20261210, the same draws for every model and wording), their mean, and the share of non-answers per item. Also, on
all development people, `crossed` = not_a_road against JAAD's parking lots and garages (sensitivity, specificity)
and zebra_crossing_visible against designated (D). The rule of the protocol (primary model, highest mean kappa,
within 0.01 the shortest text) is stated, not applied.

On the pilot: one row per crossing, wording and model; and the answers of the first wordings against the amended
ones (changed answers per item, exploratory).

    PYTHONPATH=~/Repos/vlm-street-audit/src uv run --no-project -p 3.12 --with numpy python \
        scripts/crowd/where_dev_tables.py work/where_sample
"""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "spike"))

PRIMARY, SECOND = "qwen3.8-27b", "gemma4-31b"
MODELS = (PRIMARY, SECOND)
SEED, DRAWS = 20261210, 2000
JUNCTION_CATS = ["at_junction", "between_junctions", "non_answer"]
LANES_CATS = ["1", "2", "3", "4_or_more", "non_answer"]


def kappa(a: list[str], b: list[str]) -> float:
    """Unweighted Cohen's kappa of two equally long label lists."""
    n = len(a)
    cats = sorted(set(a) | set(b))
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[c] * cb[c] for c in cats) / n / n
    return float("nan") if pe == 1 else (po - pe) / (1 - pe)


def jaad_junction(value: str) -> str:
    return {"yes": "at_junction", "no": "between_junctions"}.get(value, "")


def jaad_lanes(value: str) -> str:
    return "4_or_more" if value and int(value) >= 4 else value


def model_junction(value: str) -> str:
    return value if value in ("at_junction", "between_junctions") else "non_answer"


def model_lanes(value: str) -> str:
    return value if value in ("1", "2", "3", "4_or_more") else "non_answer"


def bootstrap(pairs_j, pairs_l, draws: np.ndarray):
    out = []
    for idx in draws:
        kj = kappa([pairs_j[i][0] for i in idx], [pairs_j[i][1] for i in idx])
        kl = kappa([pairs_l[i][0] for i in idx], [pairs_l[i][1] for i in idx])
        out.append((kj, kl, (kj + kl) / 2))
    a = np.array(out)
    return [tuple(np.nanpercentile(a[:, k], [2.5, 97.5])) for k in range(3)]


def write(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def table(rows, true_key, pred_key, true_cats, pred_cats) -> list[dict]:
    c = Counter((r[true_key], r[pred_key]) for r in rows)
    return [{"jaad": t, **{p: c[(t, p)] for p in pred_cats}} for t in true_cats]


def main() -> None:
    import where_prompt

    d = Path(sys.argv[1])
    out = d / "dev2"
    answers = {(r["item_id"], r["model"], r["wording"]): r["answer"]
               for r in map(json.loads, (out / "answers.jsonl").read_text().splitlines())}
    jaad = [r for r in csv.DictReader((d / "jaad/jaad_items.csv").open(encoding="utf-8"))
            if r["half"] == "development"]
    wordings = list(where_prompt.WORDINGS)
    length = {w: len(where_prompt.prompt_text(w, 5)) for w in wordings}

    tidy = []
    for r in jaad:
        for m in MODELS:
            for w in wordings:
                a = answers[(r["item_id"], m, w)]
                tidy.append({"item_id": r["item_id"], "video": r["video"], "model": m, "wording": w,
                             "jaad_road_type": r["road_type"], "jaad_intersection": r["intersection"],
                             "jaad_num_lanes": r["num_lanes"], "jaad_designated": r["designated"],
                             "crossed": a["person"]["crossed"], "junction": a["person"]["junction"],
                             "lanes_crossed": a["person"]["lanes_crossed"],
                             "number_of_lanes": a["road"]["number_of_lanes"], "road_type": a["road"]["road_type"],
                             "zebra_crossing_visible": a["road"]["zebra_crossing_visible"],
                             "evidence": a["person"]["evidence"]})
    write(out / "jaad_dev_answers.csv", tidy)

    street_ids = [r["item_id"] for r in jaad if r["road_type"] == "street"]
    draws = np.random.Generator(np.random.PCG64(SEED)).integers(0, len(street_ids), (DRAWS, len(street_ids)))
    summary, tables = [], {}
    for m in MODELS:
        for w in wordings:
            rows = [t for t in tidy if t["model"] == m and t["wording"] == w]
            st = [t for t in rows if t["jaad_road_type"] == "street"]
            pj = [(jaad_junction(t["jaad_intersection"]), model_junction(t["junction"])) for t in st]
            pl = [(jaad_lanes(t["jaad_num_lanes"]), model_lanes(t["lanes_crossed"])) for t in st]
            kj, kl = kappa(*zip(*pj)), kappa(*zip(*pl))
            (jl, jh), (ll, lh), (ml, mh) = bootstrap(pj, pl, draws)
            park = [t for t in rows if t["jaad_road_type"] in ("parking_lot", "garage")]
            road = [t for t in rows if t["jaad_road_type"] == "street"]
            zebra_d = [t for t in rows if t["jaad_designated"] == "D"]
            zebra_n = [t for t in rows if t["jaad_designated"] == "ND"]
            zk = kappa([t["jaad_designated"] == "D" for t in rows], [bool(t["zebra_crossing_visible"]) for t in rows])
            summary.append({
                "model": m, "wording": w, "prompt_chars": length[w], "n_street": len(st),
                "kappa_junction": round(kj, 3), "junction_lo": round(jl, 3), "junction_hi": round(jh, 3),
                "kappa_lanes": round(kl, 3), "lanes_lo": round(ll, 3), "lanes_hi": round(lh, 3),
                "kappa_mean": round((kj + kl) / 2, 3), "mean_lo": round(ml, 3), "mean_hi": round(mh, 3),
                "agree_junction": round(sum(a == b for a, b in pj) / len(pj), 3),
                "agree_lanes": round(sum(a == b for a, b in pl) / len(pl), 3),
                "nonanswer_junction": round(sum(b == "non_answer" for _, b in pj) / len(pj), 3),
                "nonanswer_lanes": round(sum(b == "non_answer" for _, b in pl) / len(pl), 3),
                "nonanswer_crossed": round(sum(t["crossed"] == "cannot_tell" for t in st) / len(st), 3),
                "n_park": len(park),
                "sens_not_a_road": round(sum(t["crossed"] == "not_a_road" for t in park) / len(park), 3)
                if park else "",
                "spec_not_a_road": round(sum(t["crossed"] != "not_a_road" for t in road) / len(road), 3),
                "n_designated": len(zebra_d), "n_not_designated": len(zebra_n),
                "sens_zebra": round(sum(bool(t["zebra_crossing_visible"]) for t in zebra_d) / len(zebra_d), 3),
                "spec_zebra": round(sum(not t["zebra_crossing_visible"] for t in zebra_n) / len(zebra_n), 3),
                "kappa_zebra": round(zk, 3)})
            for t, (a, b) in zip(st, pj):
                t["_j"], t["_jm"] = a, b
            for t, (a, b) in zip(st, pl):
                t["_l"], t["_lm"] = a, b
            tables[(m, w)] = (table(st, "_j", "_jm", JUNCTION_CATS[:2], JUNCTION_CATS),
                              table(st, "_l", "_lm", LANES_CATS[:4], LANES_CATS))
    write(out / "jaad_dev_kappa.csv", summary)
    with (out / "jaad_dev_tables.txt").open("w", encoding="utf-8") as handle:
        for w in wordings:
            for name, rows in zip(("junction (2x3)", "lanes (4x5)"), tables[(PRIMARY, w)]):
                handle.write(f"{PRIMARY} {w} {name}: rows JAAD, columns model\n")
                for r in rows:
                    handle.write("  " + "  ".join(f"{k}={v}" for k, v in r.items()) + "\n")
    primary = [s for s in summary if s["model"] == PRIMARY]
    best = max(s["kappa_mean"] for s in primary)
    near = sorted((s for s in primary if s["kappa_mean"] >= best - 0.01), key=lambda s: s["prompt_chars"])
    rule = near[0]["wording"]
    dis = [t for t in tidy if t["model"] == PRIMARY and t["wording"] == rule and t["jaad_road_type"] == "street"
           and jaad_junction(t["jaad_intersection"]) != model_junction(t["junction"])]
    write(out / f"junction_disagreements_{rule}.csv",
          [{k: t[k] for k in ("item_id", "video", "jaad_intersection", "jaad_num_lanes", "crossed", "junction",
                              "lanes_crossed", "evidence")} for t in dis])
    (out / "rule.json").write_text(json.dumps({"rule_gives": rule, "best_mean": best,
                                               "within_0.01": [s["wording"] for s in near],
                                               "prompt_chars": length}, indent=1))
    print(f"rule gives {rule} (best mean {best}; within 0.01: {[s['wording'] for s in near]}); "
          f"{len(dis)} junction disagreements")

    pilot = list(csv.DictReader((d / "pilot.csv").open(encoding="utf-8")))
    prows = []
    for r in pilot:
        for w in wordings:
            row = {"item_id": r["item_id"], "crossing_id": r["crossing_id"], "country": r["country"], "wording": w}
            for m in MODELS:
                a = answers[(r["item_id"], m, w)]
                for k in ("crossed", "junction", "lanes_crossed", "evidence"):
                    row[f"{m}_{k}"] = a["person"][k]
                row[f"{m}_number_of_lanes"] = a["road"]["number_of_lanes"]
            prows.append(row)
    write(out / "pilot_answers.csv", prows)
    first = d / "dev_first_wordings" / "answers"
    change = []
    for m in MODELS:
        for w in wordings:
            c = Counter()
            for r in pilot:
                old = json.loads((first / m / w / f"{r['item_id']}.json").read_text())["answer"]["person"]
                new = answers[(r["item_id"], m, w)]["person"]
                for k in ("crossed", "junction", "lanes_crossed"):
                    c[k] += old[k] != new[k]
            change.append({"model": m, "wording": w, "n": len(pilot), **{f"changed_{k}": c[k] for k in
                                                                         ("crossed", "junction", "lanes_crossed")}})
    write(out / "pilot_first_vs_amended.csv", change)
    with (out / "pilot_sheet.txt").open("w", encoding="utf-8") as handle:
        handle.write(f"Pilot, primary model {PRIMARY}: crossed / junction / lanes_crossed per wording\n")
        for n, r in enumerate(pilot, start=1):
            person = {w: answers[(r["item_id"], PRIMARY, w)]["person"] for w in wordings}
            codes = "  ".join(f"{w}: " + "/".join(person[w][k] for k in ("crossed", "junction", "lanes_crossed"))
                              for w in wordings)
            handle.write(f"{n:2d} {r['country']}: {codes}\n   plain evidence: "
                         f"{answers[(r['item_id'], PRIMARY, 'plain')]['person']['evidence']}\n")


if __name__ == "__main__":
    main()
