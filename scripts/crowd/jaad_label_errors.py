"""Stage 2's crossing label on JAAD against JAAD's own per-pedestrian attribute `designated` (exploratory).

Input: the per-person table written by spike/jaad_attribute_labels.py (stage-2 label per person on 309 JAAD videos,
the JAAD pedestrian it was joined to, JAAD's attributes of that pedestrian, and whether JAAD's scene tags show a
pedestrian crossing or a traffic light on the person's crossing frames). JAAD's `designated` (D or ND) says whether
the pedestrian crossed at a designated crossing; the scene tags say only whether one is in view.

  f            share of COMPLIANT ("at a marking or light") labels whose pedestrian JAAD calls ND, Wilson 95%
  f by scene   the same where a marking or light is in view on the crossing frames, and where none is
  precision    share of JAYWALKING labels whose pedestrian JAAD calls ND

    uv run --with pandas python scripts/crowd/jaad_label_errors.py --output-dir work/map
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from jaad_marking_labels import wilson


COLUMNS = ["video_id", "person_id", "joined", "designated", "jaad_signalized", "jaad_intersection",
           "scene_event_frames"]


def share(k: int, n: int) -> dict:
    low, high = wilson(k, n)
    return {"k": k, "n": n, "estimate": k / n if n else None, "wilson95": [low, high]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--persons", type=Path, default=None)
    arguments = parser.parse_args()
    persons = arguments.persons or arguments.output_dir / "jaad_attribute_labels.csv"
    t = pd.read_csv(persons, dtype=str).fillna("")
    t["designated"] = t.jaad_designated.where(t.jaad_designated.isin(["D", "ND"]), "missing")
    t["in_view"] = t.scene_event_frames.map(
        lambda s: "not joined" if s == "not joined" else "marking or light in view"
        if s in ("zebra", "light", "zebra and light") else "none in view")
    cells = t.groupby(["label", "designated", "in_view"]).size().rename("n").reset_index()
    cells.to_csv(arguments.output_dir / "N_jaad_label_errors.csv", index=False)

    joined = t[t.joined == "yes"]
    compliant = joined[(joined.label == "COMPLIANT") & (joined.designated != "missing")]
    jay = joined[(joined.label == "JAYWALKING") & (joined.designated != "missing")]
    report = {
        "status": "exploratory; JAAD: 309 videos from a few cities in North America and Europe",
        "persons": len(t), "joined": int((t.joined == "yes").sum()), "not_joined": int((t.joined != "yes").sum()),
        "joined_without_designated": int((joined.designated == "missing").sum()),
        "label_x_designated": pd.crosstab(t.label, t.designated).to_dict("index"),
        "label_x_designated_x_in_view": {f"{a}|{b}|{c}": int(n) for a, b, c, n in cells.itertuples(index=False)},
        "f_compliant_called_ND": share(int((compliant.designated == "ND").sum()), len(compliant)),
        "f_by_scene": {v: share(int((g.designated == "ND").sum()), len(g))
                       for v, g in compliant.groupby("in_view")},
        "jaywalking_precision_ND": share(int((jay.designated == "ND").sum()), len(jay)),
        "jaywalking_by_scene": {v: share(int((g.designated == "ND").sum()), len(g))
                                for v, g in jay.groupby("in_view")},
        "signalized_x_label": pd.crosstab(joined.label, joined.jaad_signalized).to_dict("index"),
        "uncertain": t[t.label == "UNCERTAIN"][COLUMNS].to_dict("records"),
        "compliant_called_ND": compliant[compliant.designated == "ND"][COLUMNS].to_dict("records"),
        "jaywalking_called_D": jay[jay.designated == "D"][COLUMNS].to_dict("records"),
    }
    text = json.dumps(report, indent=1) + "\n"
    (arguments.output_dir / "N_jaad_label_errors.json").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
