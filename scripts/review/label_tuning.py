"""Choosing the clip length and prompts of the automatic labels by their agreement with the hand check.

The hand check's items are split in two halves before anything is scored: a tuning half, on which the settings are
compared and one is chosen per task, and a held-out half, on which the chosen setting and the current one are
scored once. The settings are chosen by agreement with the hand check, never by the main result.

Parts
  split   per task, a random 50/50 split of the hand check's items, stratified by the strata the items were drawn in
          (claims: continent, make_validation_sample.py; audit: country, make_audit_check.py; "at a marking": the
          stratum of make_marking_check.py). Within a stratum the items are shuffled (seed 20261222) and the first
          half goes to tuning; when a stratum has an odd number, a draw of the same generator decides which half
          gets the extra item. Reads only the item lists, never an answer. -> split.csv (task, item, stratum, half)
  score   the variants' answers against the hand check's reference (one reviewer: that reviewer's label), on one half,
          with the selection rule fixed in advance (RULE below) -> scores.csv, scores.json; with --choose, the
          winner per task (and audit model) on the tuning half; on the held-out half, the winner and the current
          setting are scored once

Selection rule (fixed before any variant was scored)
  audit    Cohen's kappa on "no facility" (the model's class none against the reference's none, items whose reference
           is unclear left out); ties (equal to three decimals) broken by balanced accuracy ((Se + Sp) / 2)
  claims   precision of the unmarked label: confirmed / (confirmed + not_crossing + at_facility), over the items the
           variant labels unmarked (reference undecided left out)
  marking  share of the "at a marking" labels confirmed: confirmed / decided, over the items the variant labels at a
           marking
  A setting qualifies only if it keeps a decided label for at least 95% of the items the current setting labels on
  the same half (audit: windows with a class; crossings: items given the task's label); ties are then broken by
  higher retention (supervisor's addition of 2026-12-22, made before any variant was scored).
  Also reported, not used for the choice: Se and Sp of "no facility" (audit) and of the unmarked label (crossings)
  per provision stratum (thirds of the countries by the audited share of windows with a facility), and the share of
  items a variant answers.

    uv run --no-project -p 3.12 python scripts/review/label_tuning.py split --answers DIR --output-dir OUT
    uv run --no-project -p 3.12 --with numpy python scripts/review/label_tuning.py score --answers DIR \\
        --split OUT/split.csv --variants VARIANTS.csv --half tuning --output-dir OUT/tuning
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "crowd"))
csv.field_size_limit(sys.maxsize)

SEED = 20261222
TASKS = ("claims", "audit", "marking")
RULE = {
    "audit": "kappa on no facility; tie-break balanced accuracy",
    "claims": "precision of the unmarked label",
    "marking": "share of at-a-marking labels confirmed",
    "all": "qualifies only with retention >= 95% of the current setting's on the same half; ties by retention",
}


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def strata(answers: Path) -> dict[str, dict[str, str]]:
    """{task: {item: stratum}} from the item lists as served and, for "at a marking", the drawn sample."""
    claims = {r["claim_id"]: r["continent"] for r in read_csv(answers / "claims" / "sample.csv")}
    audit = {r["window_id"]: r["country"] for r in read_csv(answers / "audit" / "sample.csv")}
    drawn = {r["claim_id"]: r["stratum"] for r in read_csv(answers / "marking" / "marking_sample.csv")}
    marking = {r["claim_id"]: drawn[r["claim_id"]] for r in read_csv(answers / "marking" / "sample.csv")}
    return {"claims": claims, "audit": audit, "marking": marking}


def split(items: dict[str, str], rng: random.Random) -> dict[str, str]:
    """{item: "tuning" | "held_out"}: within each stratum (sorted, so the result does not depend on file order) a
    shuffle, the first half to tuning; an odd stratum's extra item goes to tuning or held-out by a draw."""
    groups = defaultdict(list)
    for item, stratum in items.items():
        groups[stratum].append(item)
    halves = {}
    for stratum in sorted(groups):
        members = sorted(groups[stratum])
        rng.shuffle(members)
        k = len(members) // 2
        if len(members) % 2 and rng.random() < 0.5:
            k += 1
        for n, item in enumerate(members):
            halves[item] = "tuning" if n < k else "held_out"
    return halves


def write_split(answers: Path, out: Path) -> list[dict]:
    rng = random.Random(SEED)
    rows = []
    for task, items in strata(answers).items():
        halves = split(items, rng)
        rows += [{"task": task, "item": i, "stratum": items[i], "half": halves[i]} for i in sorted(items)]
    out.mkdir(parents=True, exist_ok=True)
    with (out / "split.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["task", "item", "stratum", "half"])
        writer.writeheader()
        writer.writerows(rows)
    return rows


# ---------------------------------------------------------------- scoring

AUDIT_KEYS = {"qwen": "qwen3.8-27b", "gemma": "gemma4-31b"}
POSITIVE = {"claims": "JAYWALKING", "marking": "COMPLIANT"}
GOOD = {"claims": "confirmed", "marking": "confirmed"}
WRONG = {"claims": ("not_crossing", "at_facility"), "marking": ("not_crossing", "no_facility")}


def reviewer_reference(answers: Path, reviewer: str) -> dict[str, dict[str, str]]:
    """{task: {item: label}} of one reviewer (the hand check's reference with one reviewer): claims and "at a
    marking" as hand_check.claim_class / marking_class, audit the facility class (none, marked, signalised, other,
    unclear)."""
    from hand_check import claim_class, marking_class

    out = {}
    for task, convert in (("claims", claim_class), ("marking", marking_class),
                          ("audit", lambda q1, q2: q1)):
        given = json.loads((answers / f"answers_{task}_reviewer_{reviewer}.json").read_text(encoding="utf-8"))
        out[task] = {item: v for item, a in given.items() if (v := convert(a.get("q1", ""), a.get("q2", "")))}
    return out


def kappa(pairs: list[tuple]) -> float:
    from make_audit_check import kappa as k

    return k(pairs)[0]


def wilson(k: int, n: int) -> dict:
    from hand_check import rate

    return rate(k, n)


def bootstrap(items: list, statistic, rng, draws: int = 2000) -> tuple[float, float]:
    import numpy as np

    values = []
    for _ in range(draws):
        sample = [items[i] for i in rng.integers(0, len(items), len(items))]
        v = statistic(sample)
        if v == v:  # not nan
            values.append(v)
    if not values:
        return float("nan"), float("nan")
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


def audit_scores(pairs: list[tuple[str, str, str]], rng) -> dict:
    """pairs (window, reference class, model class) of decided windows: kappa and agreement on "no facility",
    Se, Sp, balanced accuracy; kappa interval by a bootstrap over windows."""
    decided = [(w, r, m) for w, r, m in pairs if r != "unclear" and m]
    flags = [(r == "none", m == "none") for _, r, m in decided]
    none_ = [m for r, m in flags if r]
    fac = [m for r, m in flags if not r]
    se, sp = wilson(sum(none_), len(none_)), wilson(sum(not m for m in fac), len(fac))
    k = kappa(flags) if flags else float("nan")
    low, high = bootstrap(flags, lambda s: kappa(s), rng) if flags else (float("nan"), float("nan"))
    return {"n": len(flags), "kappa_none": k, "kappa_low": low, "kappa_high": high,
            "agreement": sum(a == b for a, b in flags) / len(flags) if flags else float("nan"),
            "sensitivity": se["value"], "se_low": se["low"], "se_high": se["high"], "se_n": se["n"],
            "specificity": sp["value"], "sp_low": sp["low"], "sp_high": sp["high"], "sp_n": sp["n"],
            "balanced_accuracy": (se["value"] + sp["value"]) / 2}


def crossing_scores(task: str, labels: dict[str, str], reference: dict[str, str], items: list[str]) -> dict:
    """The task's selection measure over the items the setting gives the task's label, and how many it keeps."""
    kept = [i for i in items if labels.get(i) == POSITIVE[task]]
    decided = [i for i in kept if reference.get(i) in (GOOD[task], *WRONG[task])]
    good = sum(reference[i] == GOOD[task] for i in decided)
    r = wilson(good, len(decided))
    answered = sum(labels.get(i) not in (None, "error", "no_evidence") for i in items)
    return {"n": len(decided), "measure": r["value"], "low": r["low"], "high": r["high"], "k": good,
            "kept": len(kept), "items": len(items), "answered": answered}


def read_audit_answers(folder: Path, model_key: str) -> dict[str, dict[str, str]]:
    """{setting: {window_id: class}} from label_tuning_audit_client.py's answers (VLM classes as make_audit_check)."""
    from make_audit_check import VLM_CLASS

    out = {}
    for setting_dir in sorted((folder / model_key).glob("*")):
        codes = {}
        for path in setting_dir.glob("*.json"):
            record = json.loads(path.read_text(encoding="utf-8"))
            answer = record.get("answer") or {}
            facility = (answer.get("crossing") or {}).get("crossing_facility")
            if facility:
                codes[record["window_id"]] = VLM_CLASS.get(facility, facility)
        out[setting_dir.name] = codes
    return out


def stored_audit(release: Path, sample: list[dict]) -> dict[str, dict[str, str]]:
    """{model: {window_id: class}} of the run, from the final data's release tables (as hand_check.py)."""
    from hand_check import audit_codes

    codes = audit_codes(release)
    return {m: {r["window_id"]: codes[m][r["clip_id"]][0] for r in sample if r["clip_id"] in codes[m]}
            for m in codes}


def retention(s: dict, task: str) -> int:
    """Items a setting gives a decided label: audit windows with a class (reference decided), or the crossing items
    it gives the task's label."""
    return s["n"] if task == "audit" else s["kept"]


def choose(scores: dict[str, dict], task: str) -> str:
    """The rule (RULE): among the settings that keep a decided label for at least 95% of the items the current
    setting labels on the same half, the highest measure; ties (three decimals) by balanced accuracy (audit), then
    by higher retention."""
    base = scores.get("current")
    floor = 0.95 * retention(base, task) if base else 0

    def key(name):
        s = scores[name]
        first = round(s["kappa_none"], 3) if task == "audit" else round(s["measure"], 3)
        return (first, s["balanced_accuracy"] if task == "audit" else 0, retention(s, task))
    usable = [n for n, s in scores.items() if s["n"] > 0 and n != "stored" and retention(s, task) >= floor]
    return max(sorted(usable), key=key) if usable else ""


def score(args) -> None:
    import numpy as np
    import pandas as pd
    from hand_check import thirds

    rng = np.random.Generator(np.random.PCG64(SEED))
    halves = {(r["task"], r["item"]): r["half"] for r in read_csv(args.split)}
    reference = reviewer_reference(args.answers, args.reviewer)
    audit_sample = read_csv(args.answers / "audit" / "sample.csv")
    country = {r["window_id"]: r["country"] for r in audit_sample}
    items_rows = read_csv(args.items) if args.items else []
    item_country = {r["claim_id"]: r["country"] for r in read_csv(args.answers / "claims" / "sample.csv")}
    item_country.update({r["claim_id"]: r["country"] for r in read_csv(args.answers / "marking" / "sample.csv")})
    third = {m: thirds(pd.read_csv(str(args.countries).format(audit=m))) for m in AUDIT_KEYS}
    rows, report = [], {"half": args.half, "reviewer": args.reviewer, "rule": RULE, "seed": SEED}

    # audit, per model
    stored = stored_audit(args.release, audit_sample)
    for model, key in AUDIT_KEYS.items():
        settings = {"stored": stored[model]}
        if args.audit_answers:
            settings.update(read_audit_answers(args.audit_answers, key))
        windows = sorted(w for w in reference["audit"] if halves.get(("audit", w)) == args.half)
        results = {}
        for name, codes in settings.items():
            if args.only_settings and name not in args.only_settings and name != "stored":
                continue
            pairs = [(w, reference["audit"][w], codes.get(w, "")) for w in windows]
            results[name] = audit_scores(pairs, rng)
            results[name]["windows_answered"] = sum(bool(codes.get(w)) for w in windows)
            for t in ("low", "middle", "high"):
                sub = [p for p in pairs if third[model].get(country[p[0]]) == t]
                s = audit_scores(sub, rng)
                names = ("n", "sensitivity", "se_low", "se_high", "se_n", "specificity", "sp_low", "sp_high", "sp_n")
                results[name].update({f"{t}_{k}": s[k] for k in names})
            rows.append({"task": "audit", "model": model, "setting": name, **results[name]})
        report[f"audit_{model}"] = {"winner_on_this_half": choose(results, "audit")}

    # crossing labels
    labels = defaultdict(dict)  # setting -> item -> label
    for r in items_rows:
        labels["stored"][r["claim_id"]] = r["run_label"]
    if args.crossing_answers:
        for a in map(json.loads, args.crossing_answers.open(encoding="utf-8")):
            labels[a["setting"]][a["claim_id"]] = a["label"]
    for task in ("claims", "marking"):
        items = sorted(i for i in reference[task] if halves.get((task, i)) == args.half)
        results = {}
        for name, given in labels.items():
            if args.only_settings and name not in args.only_settings and name != "stored":
                continue
            results[name] = crossing_scores(task, given, reference[task], items)
            for t in ("low", "middle", "high"):
                sub = [i for i in items if third["qwen"].get(item_country.get(i)) == t]
                s = crossing_scores(task, given, reference[task], sub)
                results[name].update({f"{t}_measure": s["measure"], f"{t}_low": s["low"], f"{t}_high": s["high"],
                                      f"{t}_n": s["n"], f"{t}_kept": s["kept"]})
            rows.append({"task": task, "model": "stage2", "setting": name, **results[name]})
        report[task] = {"winner_on_this_half": choose(results, task)}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    fields = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("task", "model", "setting"), k))
    with (args.output_dir / "scores.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    (args.output_dir / "scores.json").write_text(json.dumps(report, indent=1, default=float) + "\n",
                                                 encoding="utf-8")
    for r in rows:
        main_value = r.get("kappa_none", r.get("measure"))
        print(f"{r['task']} {r['model']} {r['setting']}: {main_value:.3f} (n {r['n']})")
    print(json.dumps(report, indent=1, default=float))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("part", choices=["split", "score"])
    parser.add_argument("--answers", type=Path, required=True, help="the hand check's folder")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--split", type=Path, help="split.csv (score)")
    parser.add_argument("--half", choices=["tuning", "held_out"], default="tuning")
    parser.add_argument("--reviewer", default="1")
    parser.add_argument("--release", type=Path, help="the final data's release tables (the run's audit codes)")
    parser.add_argument("--countries", help="country table per audit model, {audit} for qwen or gemma")
    parser.add_argument("--items", type=Path, help="crossing_items.csv (label_tuning_items.py)")
    parser.add_argument("--audit-answers", type=Path, help="label_tuning_audit_client.py's answers folder")
    parser.add_argument("--crossing-answers", type=Path, help="label_tuning_crossing_client.py's answers.jsonl")
    parser.add_argument("--only-settings", nargs="*", help="score only these settings (the held-out half: the "
                        "winner and the current setting); 'stored' (the run's labels) is always scored")
    args = parser.parse_args()
    if args.part == "split":
        rows = write_split(args.answers, args.output_dir)
        counts = defaultdict(int)
        for r in rows:
            counts[(r["task"], r["half"])] += 1
        print(json.dumps({f"{t}_{h}": n for (t, h), n in sorted(counts.items())}, indent=1))
        sys.stdout.flush()
        return
    score(args)


if __name__ == "__main__":
    main()
