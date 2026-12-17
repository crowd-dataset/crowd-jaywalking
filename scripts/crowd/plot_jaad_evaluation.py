"""The two charts of the evaluation on JAAD in the README, from the saved results of that evaluation.

  evaluation_funnel.png   where the eligible crossers are lost: eligible and proposed (stage1 summary), confirmed by
                          the crossing check (recorded value: matching needs JAAD's annotations), claimed (the audit
                          summaries of the three splits)
  stage1_crowd_city.png   precision and recall of crowd-city's crossing decision alone

    uv run --with matplotlib python scripts/crowd/plot_jaad_evaluation.py --output-dir docs/images
        --stage1 <run>/crowd_city_stage1/summary.json --audits <run>/jaad_person_audit_test/summary.json ...
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RECORDED = Path(__file__).resolve().parents[2] / "configs" / "recorded_results.json"


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def funnel_counts(stage1: dict, audits: list[dict], recorded: dict) -> dict[str, int]:
    claims = recorded["jaad_claims"]
    return {"eligible": stage1["detector"]["jaad_eligible"], "proposed": stage1["detector"]["eligible_found"],
            "confirmed_as_crossing": claims["eligible_confirmed_as_crossing"]["value"],
            "claimed": sum(a["confirmed"] for a in audits), "claims": sum(a["claims"] for a in audits),
            "accepted_by_hand": claims["accepted_by_hand"]["value"]}


def finish(fig, ax, path: Path) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def funnel(n: dict[str, int], path: Path) -> None:
    stages = [("JAAD crossers with no zebra\ncrossing and no traffic light", n["eligible"]),
              ("proposed by stage 1\n(crowd-city detector)", n["proposed"]),
              ("confirmed as crossing by\nthe VLM crossing check", n["confirmed_as_crossing"]),
              ("claimed after the VLM\ninfrastructure check", n["claimed"])]
    fig, ax = plt.subplots(figsize=(9, 3.6), dpi=150)
    for k, ((_, value), colour) in enumerate(zip(stages, ["#b0b7c3", "#7d9cc8", "#4f7fc0", "#2a9d5c"])):
        ax.barh(k, value, color=colour)
        note = (f" (+{n['accepted_by_hand']} claim JAAD does not list: video_0092, correct on review)"
                if k == len(stages) - 1 else "")
        ax.text(value + 1.5, k, f"{value}{note}", va="center", fontsize=10)
    ax.set_yticks(range(len(stages)), [label for label, _ in stages], fontsize=10)
    ax.invert_yaxis()
    ax.set_xlim(0, 125)
    ax.set_xlabel("JAAD pedestrians (train, val, and test splits)")
    correct = n["claimed"] + n["accepted_by_hand"]
    ax.set_title(f"{'No wrong claims: ' if correct == n['claims'] else ''}{correct} of {n['claims']} correct "
                 f"({n['claimed']} confirmed by JAAD, {n['accepted_by_hand']} by manual review)", fontsize=11)
    finish(fig, ax, path)


def stage1_chart(summary: dict, path: Path) -> None:
    rules = [("road_crossing", "road_crossing (default)", "#2a9d5c"),
             ("detector", "detector (older, box only)", "#7d9cc8")]
    metrics = [("precision", "Precision\n(accepted tracks that cross)"), ("recall", "Recall\n(all JAAD crossers)"),
               ("eligible_recall", "Recall\n(crossers with no zebra, no light)")]
    fig, ax = plt.subplots(figsize=(9, 3.8), dpi=150)
    width = 0.36
    for offset, (key, label, colour) in enumerate(rules):
        values = [100 * summary[key][m] for m, _ in metrics]
        bars = ax.bar([i + (offset - 0.5) * width for i in range(len(metrics))], values, width, color=colour,
                      label=label)
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, value + 1.5, f"{value:.1f}%", ha="center", fontsize=9)
    ax.set_xticks(range(len(metrics)), [label for _, label in metrics], fontsize=9)
    ax.set_ylim(0, 112)
    ax.set_ylabel("%")
    ax.set_title(f"crowd-city's crossing decision on JAAD ({summary['videos']} videos, no VLM)", fontsize=11)
    ax.legend(frameon=False, fontsize=9, loc="upper right", bbox_to_anchor=(1.0, 0.92))
    finish(fig, ax, path)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage1", type=Path, required=True)
    p.add_argument("--audits", type=Path, nargs="+", required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    a = p.parse_args()
    stage1 = load(a.stage1)
    n = funnel_counts(stage1, [load(f) for f in a.audits], load(RECORDED))
    print("evaluation_funnel:", n)
    print("stage1_crowd_city:", stage1)
    a.output_dir.mkdir(parents=True, exist_ok=True)
    funnel(n, a.output_dir / "evaluation_funnel.png")
    stage1_chart(stage1, a.output_dir / "stage1_crowd_city.png")


if __name__ == "__main__":
    main()
