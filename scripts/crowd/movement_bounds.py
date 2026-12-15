"""Largest change that leaving out the excluded segments could make to the movement measures.

The movement measures (sideways speed, stopping, crossing with others, vehicles in view) are stored only as per-country
histograms and counts in the run summaries; the per-crossing values were never kept, and the box files they came from
are gone for the excluded segments (configs/excluded_segments.csv). So the excluded crossings cannot be subtracted
exactly. For every country and group (without a marking, at a marking) this script removes the k crossings of the
excluded segments in the most extreme ways the histogram allows (as if all k had been measured) and reports the range
each statistic of docs/crossing_movement.csv could take, and the same for the pooled shares.

With the rules of the final data in force (scripts/crowd/exclusions.py) the histograms still hold the crossings as
counted, so the bound also covers the other differences between the counted run and the final data, per country and
group: the crossings of the segments left out (labels as counted), the crossings cut out with sped-up or slowed
stretches of segments that stay, and the crossings whose label was corrected (configs/box_timing_corrected_labels.csv):
those that left the group (old label in it, new label not) count as removed, between none and all of them; those that
entered it have no movement value and are added, between none and all of them, with any value the measure allows (the
mean then has no finite upper end). Extra columns and the file <output>_direction.json (with-others share of unmarked
crossers below that of crossers at a marking in every allocation; whether the countries with at least MIN_COMPARED
unmarked crossers can change) are written only then; with the rules off the output is as before.

    uv run --with numpy python scripts/crowd/movement_bounds.py paper_data/stats/summary_*.json \
        --output movement_bounds.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from country_tables import GROUPS, MIN_COMPARED, hist_quantile, merge, wilson  # noqa: E402
from exclusions import excluded_keys, read_rules, state  # noqa: E402
from full_precision import full_path, keep, write_json  # noqa: E402


def mean_range(h: dict, lo: float, step: float, k: int) -> tuple[float, float]:
    """Smallest and largest mean after removing k values from a histogram with a known sum."""
    n, total, counts = h["n"], h["sum"], h["counts"]
    if k == 0 or n - k < 1:
        m = total / n if n else math.nan
        return m, m
    last = len(counts) - 1
    edges = [(lo + step * i, lo + step * (i + 1) if i < last else math.inf) for i in range(len(counts))]
    values_low = [edges[i][0] for i, c in enumerate(counts) for _ in range(c)]  # lower edge of each value, ascending
    values_high = [edges[i][1] for i, c in enumerate(counts) for _ in range(c)]
    # removed sum as small as possible: the k lowest values, each at least its lower edge, and at least what is left
    # when the other n - k are at their upper edges
    low_removed = max(sum(values_low[:k]), total - sum(values_high[k:]))
    high_removed = min(sum(values_high[n - k:]), total - sum(values_low[:n - k]))
    return (total - high_removed) / (n - k), (total - low_removed) / (n - k)


def median_range(h: dict, lo: float, step: float, k: int) -> tuple[float, float]:
    counts = list(h["counts"])

    def drop(order):
        c, left = list(counts), k
        for i in order:
            take = min(left, c[i])
            c[i] -= take
            left -= take
        return hist_quantile({"counts": c}, lo, step, 0.5)

    return drop(range(len(counts) - 1, -1, -1)), drop(range(len(counts)))


def share_range(f: int, n: int, k: int) -> tuple[float, float, float, float]:
    """Range of a share f/n after removing k of the n, with the Wilson interval at each end."""
    if n - k <= 0:
        return (math.nan,) * 4
    lo_f, hi_f = f - min(k, f), f - max(0, k - (n - f))
    p_lo, l_lo, _ = wilson(lo_f, n - k)
    p_hi, _, h_hi = wilson(hi_f, n - k)
    return p_lo, p_hi, l_lo, h_hi


def share_range_added(f: int, n: int, k: int, e: int) -> tuple[float, float, float, float]:
    """Range of f/n after removing up to k of the n and adding up to e new values of either kind (Wilson ends)."""
    lo_n, hi_n = n - min(k, f) + e, n - min(k, n - f) + e
    if lo_n <= 0 or hi_n <= 0:
        return (math.nan,) * 4
    p_lo, l_lo, _ = wilson(f - min(k, f), lo_n)
    p_hi, _, h_hi = wilson(f + e, hi_n)
    return p_lo, p_hi, l_lo, h_hi


def median_range_added(h: dict, lo: float, step: float, k: int, e: int) -> tuple[float, float]:
    """Median after removing k values from the top (bottom) and adding e at the lowest (highest) bin."""
    counts = list(h["counts"])

    def shift(order, add_at):
        c, left = list(counts), k
        for i in order:
            take = min(left, c[i])
            c[i] -= take
            left -= take
        c[add_at] += e
        return hist_quantile({"counts": c}, lo, step, 0.5)

    last = len(counts) - 1
    return shift(range(last, -1, -1), 0), shift(range(last + 1), last)


def mean_range_added(h: dict, lo: float, step: float, k: int, e: int) -> tuple[float, float]:
    """mean_range with up to e values added: at least lo each, no upper limit."""
    if e == 0:
        return mean_range(h, lo, step, k)
    low, _ = mean_range(h, lo, step, k)
    kk = 0 if h["n"] - k < 1 else k
    low = min(low, (low * (h["n"] - kk) + e * lo) / (h["n"] - kk + e)) if h["n"] - kk > 0 else lo
    return low, math.inf


def final_differences(summaries: list[Path], excluded: frozenset) -> dict:
    """{country|label: {"segments_left_out", "stretches", "left", "entered"}} between the counted run (labels as
    counted) and the final data in force; labels JAYWALKING and COMPLIANT."""
    st = state()
    rules = read_rules(st["rules_file"])
    counted, country = {}, {}
    for path in sorted(summaries):
        for seg in json.loads(path.read_text(encoding="utf-8"))["segments"]:
            counted.setdefault(seg["video_key"], seg)
            country.setdefault(seg["video_key"], seg["country"])
    out = defaultdict(lambda: {"segments_left_out": 0, "stretches": 0, "left": 0, "entered": 0})
    field = {"JAYWALKING": "jaywalking", "COMPLIANT": "compliant"}
    corrected = defaultdict(lambda: defaultdict(int))  # key -> label -> net change
    with Path(rules["corrected_labels"]).open(encoding="utf-8") as h:
        for r in csv.DictReader(h):
            key = r["video_key"]
            if key not in counted or key in excluded:
                continue
            for label in field:
                if r["old_label"] == label and r["label"] != label:
                    out[f"{country[key]}|{label}"]["left"] += 1
                    corrected[key][label] -= 1
                elif r["label"] == label and r["old_label"] != label:
                    out[f"{country[key]}|{label}"]["entered"] += 1
                    corrected[key][label] += 1
    for key, seg in counted.items():
        for label, f in field.items():
            if key in excluded:
                out[f"{seg['country']}|{label}"]["segments_left_out"] += int(seg[f])
                continue
            final = st["segments"][key][f]
            cut = int(seg[f]) + corrected[key][label] - int(final)
            if cut < 0:
                raise ValueError(f"{key}: the final data have more {label} crossings than counted and corrected")
            out[f"{seg['country']}|{label}"]["stretches"] += cut
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("summaries", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--full-precision-dir", type=Path,
                        help="also write the tables the manuscript reads, unrounded, into this "
                             "folder (the results root's full_precision/, not copied into docs/)")
    args = parser.parse_args()
    data = merge(sorted(args.summaries))  # the movement histograms are those of the summaries, unchanged
    keys, dropped, seen = excluded_keys(), defaultdict(int), set()
    for path in sorted(args.summaries):
        for s in json.loads(path.read_text(encoding="utf-8"))["segments"]:
            if s["video_key"] in keys and s["video_key"] not in seen:
                seen.add(s["video_key"])
                dropped[f"{s['country']}|JAYWALKING"] += s["jaywalking"]
                dropped[f"{s['country']}|COMPLIANT"] += s["compliant"]
    diff = final_differences(args.summaries, keys) if state() else None
    lo_s, _, step_s = data["bins"]["lateral_speed"]
    lo_v, _, step_v = data["bins"]["vehicles"]
    rows, pooled = [], defaultdict(lambda: [0, 0, 0, 0])  # label -> stopped, in_group, n, k
    pooled_final = defaultdict(lambda: [0, 0])  # label -> removed at most, added at most (rules in force)
    direction = {}
    countries = sorted({key.split("|")[0] for key in data["flags"]})
    for country in countries:
        n_unmarked = data["flags"].get(f"{country}|JAYWALKING", {}).get("n", 0)
        k_unmarked = min(dropped.get(f"{country}|JAYWALKING", 0), n_unmarked)
        for label, group in GROUPS:
            key = f"{country}|{label}"
            flags, movement = data["flags"].get(key), data["movement"].get(key)
            if not flags or flags["n"] == 0:
                continue
            n, k = flags["n"], min(dropped.get(key, 0), flags["n"])
            pooled[label][0] += flags["stopped"]
            pooled[label][1] += flags["in_group"]
            pooled[label][2] += n
            pooled[label][3] += k
            row = {"country": country, "group": group, "people": n, "excluded_crossings_at_most": k,
                   "compared_now": n_unmarked >= MIN_COMPARED,
                   "compared_could_change": (n_unmarked >= MIN_COMPARED) != (n_unmarked - k_unmarked >= MIN_COMPARED)}
            row["lateral_speed_median_min"], row["lateral_speed_median_max"] = median_range(
                movement["lateral_speed"], lo_s, step_s, k)
            row["lateral_speed_mean_min"], row["lateral_speed_mean_max"] = mean_range(
                movement["lateral_speed"], lo_s, step_s, k)
            row["vehicles_mean_min"], row["vehicles_mean_max"] = mean_range(movement["vehicles"], lo_v, step_v, k)
            for flag, name in (("stopped", "stopped"), ("in_group", "with_others")):
                p_lo, p_hi, l_lo, h_hi = share_range(flags[flag], n, k)
                row[f"{name}_pct_min"], row[f"{name}_pct_max"] = 100 * p_lo, 100 * p_hi
                row[f"{name}_low_pct_min"], row[f"{name}_high_pct_max"] = 100 * l_lo, 100 * h_hi
            if diff is not None:
                d = diff[key]
                removed = min(d["segments_left_out"] + d["stretches"] + d["left"], n)
                added = d["entered"]
                pooled_final[label][0] += removed
                pooled_final[label][1] += added
                row.update({"left_out_segments": d["segments_left_out"], "stretches_cut": d["stretches"],
                            "label_left_group": d["left"], "label_entered_group": added,
                            "removed_at_most": removed, "added_at_most": added,
                            "people_min": n - removed, "people_max": n + added})
                row["lateral_speed_median_min_final"], row["lateral_speed_median_max_final"] = median_range_added(
                    movement["lateral_speed"], lo_s, step_s, removed, added)
                row["lateral_speed_mean_min_final"], row["lateral_speed_mean_max_final"] = mean_range_added(
                    movement["lateral_speed"], lo_s, step_s, removed, added)
                row["vehicles_mean_min_final"], row["vehicles_mean_max_final"] = mean_range_added(
                    movement["vehicles"], lo_v, step_v, removed, added)
                for flag, name in (("stopped", "stopped"), ("in_group", "with_others")):
                    p_lo, p_hi, l_lo, h_hi = share_range_added(flags[flag], n, removed, added)
                    row[f"{name}_pct_min_final"], row[f"{name}_pct_max_final"] = 100 * p_lo, 100 * p_hi
                    row[f"{name}_low_pct_min_final"], row[f"{name}_high_pct_max_final"] = 100 * l_lo, 100 * h_hi
                direction.setdefault(country, {})[label] = row
            rows.append(row)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: f"{v:.4f}" if isinstance(v, float) else v for k, v in row.items()})
    full = full_path(args.full_precision_dir, args.output.name)
    if full is not None:
        with full.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    summary = {}
    for label, (stopped, in_group, n, k) in pooled.items():
        summary[label] = {"people": n, "excluded_at_most": k,
                          "stopped_pct": [keep(100 * x, 3) for x in share_range(stopped, n, k)[:2]],
                          "with_others_pct": [keep(100 * x, 3) for x in share_range(in_group, n, k)[:2]],
                          "stopped_pct_now": keep(100 * stopped / n, 3),
                          "with_others_pct_now": keep(100 * in_group / n, 3)}
    if diff is not None:
        for label, (stopped, in_group, n, k) in pooled.items():
            removed, added = pooled_final[label]
            summary[label]["final_data"] = {
                "removed_at_most": removed, "added_at_most": added,
                "stopped_pct": [keep(100 * x, 3) for x in share_range_added(stopped, n, removed, added)[:2]],
                "with_others_pct": [keep(100 * x, 3) for x in share_range_added(in_group, n, removed, added)[:2]]}
        held, could_change, compared = [], [], []
        for country, groups in direction.items():
            u, m = groups.get("JAYWALKING"), groups.get("COMPLIANT")
            if u is None:
                continue
            if u["compared_now"]:
                compared.append(country)
                if m is not None and u["with_others_pct_max_final"] < m["with_others_pct_min_final"]:
                    held.append(country)
            if (u["people_min"] >= MIN_COMPARED) != (u["people_max"] >= MIN_COMPARED):
                could_change.append(country)
        report = {"countries_compared": len(compared), "direction_holds_in_every_allocation": len(held),
                  "direction_not_certain": sorted(set(compared) - set(held)),
                  "countries_whose_comparison_status_could_change": sorted(could_change),
                  "min_compared": MIN_COMPARED}
        args.output.with_name(args.output.stem + "_direction.json").write_text(
            json.dumps(report, indent=1) + "\n", encoding="utf-8")
        print(json.dumps(report))
    args.output.with_suffix(".json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    write_json(args.full_precision_dir, args.output.with_suffix(".json").name, summary, indent=1)
    print(json.dumps(summary))
    print(sum(r["excluded_crossings_at_most"] > 0 for r in rows), "country-groups touched;",
          sum(r["compared_could_change"] for r in rows) // 2, "countries whose comparison status could change")


if __name__ == "__main__":
    main()
