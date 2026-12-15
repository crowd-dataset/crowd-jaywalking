"""Where a person crossed: the request for one crossing (its context frames, the person in a red box).

Two parts in one JSON answer:
- road: items of the street audit for the road the car drives along, imported from vlm-street-audit
  (vlm_street_audit.vlm: the text of road_type, zebra_crossing_visible and traffic_signal_visible from its scene
  list, number_of_lanes, median and pedestrian_fencing from ROAD_ITEMS, and their schema from AUDIT_SCHEMA), so
  they are coded as in the audit;
- person: what the person in the box crossed (crossed), whether that is at a junction (junction), how many
  motor-traffic lanes the road they cross has (lanes_crossed), and one sentence of evidence.

Three wordings of the same items and categories, written before any answer was seen: "plain" (road first, then
the person), "person_first" (the person first, in other words) and "evidence_first" (the evidence sentence is
asked for, and generated, before the person's codes). They differ only in phrasing and order; the schema's
property order follows the wording, because the model writes the fields in that order.
"""

from __future__ import annotations

import hashlib
import json

from vlm_street_audit.vlm import _SCENE, AUDIT_SCHEMA, ROAD_ITEMS, _item_lines

SCENE_ITEMS = ("road_type", "zebra_crossing_visible", "traffic_signal_visible")
ROAD_KEYS = ("number_of_lanes", "median", "pedestrian_fencing")

CROSSED = ["car_road", "side_road", "not_a_road", "cannot_tell"]
JUNCTION = ["at_junction", "between_junctions", "cannot_tell", "not_applicable"]
LANES_CROSSED = ["1", "2", "3", "4_or_more", "cannot_tell", "not_applicable"]
PERSON_ITEMS = ("crossed", "junction", "lanes_crossed")
WORDINGS = ("plain", "person_first", "evidence_first")


def scene_lines() -> str:
    """The audit's own lines for road_type, zebra_crossing_visible and traffic_signal_visible."""
    lines = [line for line in _SCENE.replace("\\\n", "").split("\n")
             if line.strip().startswith(tuple(f"- {k}:" for k in SCENE_ITEMS))]
    if len(lines) != len(SCENE_ITEMS):
        raise ValueError("the audit's scene list changed")
    return "\n".join(lines)


def road_lines() -> str:
    return _item_lines({k: ROAD_ITEMS[k] for k in ROAD_KEYS})


def road_schema() -> dict:
    scene = AUDIT_SCHEMA["properties"]["scene"]["properties"]
    road = AUDIT_SCHEMA["properties"]["road"]["properties"]
    properties = {**{k: scene[k] for k in SCENE_ITEMS}, **{k: road[k] for k in ROAD_KEYS}}
    return {"type": "object", "additionalProperties": False, "required": list(properties), "properties": properties}


def person_schema(evidence_first: bool = False) -> dict:
    codes = {"crossed": {"enum": CROSSED}, "junction": {"enum": JUNCTION}, "lanes_crossed": {"enum": LANES_CROSSED}}
    evidence = {"evidence": {"type": "string", "maxLength": 240}}
    properties = {**evidence, **codes} if evidence_first else {**codes, **evidence}
    return {"type": "object", "additionalProperties": False, "required": list(properties), "properties": properties}


def schema(wording: str) -> dict:
    blocks = {"road": road_schema(), "person": person_schema(wording == "evidence_first")}
    order = ["person", "road"] if wording == "person_first" else ["road", "person"]
    return {"type": "object", "additionalProperties": False, "required": order,
            "properties": {k: blocks[k] for k in order}}


def intro(n: int) -> str:
    return (f"these {n} images, frames from a dashcam video in time order (frame 1 is the first). The same person "
            f"on foot is enclosed in every frame by a red box labelled TARGET; during these frames that person "
            f"walks across a road or another area where vehicles drive")


_COMMON = ("Code only what you can see. Ignore the car's own bonnet or dashboard, reflections on the windscreen, "
           "and any date, time, speed, map or logo overlaid on the picture.")

_PERSON_PLAIN = """   - crossed: what the person in the red box walks across. \
car_road: the road the car drives along. side_road: \
another road, for example one that joins it. not_a_road: not a road for motor traffic (a car park, yard, square, \
forecourt or open ground). cannot_tell: the pictures do not show it. ({crossed})
   - junction: at_junction if the person crosses inside a junction or roundabout, or within about 10 m (two car \
lengths) of the place where another road or street that vehicles use meets the road they cross (a driveway, or \
the entrance of a car park or building, is not another road); between_junctions if no other road meets it \
that close; cannot_tell if the pictures do not show it; not_applicable if crossed is not_a_road. ({junction})
   - lanes_crossed: lanes for motor traffic across the whole road the person crosses, both directions; \
not_applicable if crossed is not_a_road; cannot_tell if the pictures do not show it. ({lanes})
   - evidence: one sentence on what in the pictures shows these answers.""".format(
    crossed=" / ".join(CROSSED), junction=" / ".join(JUNCTION), lanes=" / ".join(LANES_CROSSED))

PLAIN = f"""You are a trained road-safety auditor. You are shown {{intro}}.

{_COMMON}

1. road, for the stretch of road the car drives along:
{{scene_lines}}
{{road_lines}}

2. person, for where the person in the red box crosses:
{_PERSON_PLAIN}

Answer with JSON only, in British English."""

_PERSON_REWORDED = """   - crossed: the surface the boxed person walks over. \
car_road means the road the camera car is travelling on; \
side_road means a different road, such as one joining it; not_a_road means somewhere not meant for motor traffic \
(car park, yard, square, forecourt, open ground); cannot_tell means the frames do not show it. ({crossed})
   - junction: choose at_junction when the crossing is inside a junction or roundabout, or no more than about 10 m \
(two car lengths) from where another road or street used by vehicles joins the road being crossed (driveways and \
the entrances of car parks or buildings do not count as roads); between_junctions when no road joins that \
close; cannot_tell when the frames do not show it; not_applicable when crossed is not_a_road. ({junction})
   - lanes_crossed: the number of motor-traffic lanes over the full width of the road being crossed, counting both \
directions; not_applicable when crossed is not_a_road; cannot_tell when the frames do not show it. ({lanes})
   - evidence: a single sentence saying what in the frames supports these answers.""".format(
    crossed=" / ".join(CROSSED), junction=" / ".join(JUNCTION), lanes=" / ".join(LANES_CROSSED))

PERSON_FIRST = f"""Below you will find {{intro}}. Please describe, as a trained road-safety auditor would, where \
this person crosses and the road the vehicle is on.

Every answer must rest on what the pictures show. The vehicle's own bonnet or dashboard, windscreen reflections and \
on-screen overlays (date, time, speed, maps, logos) are not part of the street.

Part A, person, about the place where the boxed person crosses:
{_PERSON_REWORDED}

Part B, road, describing the road the vehicle is on:
{{scene_lines}}
{{road_lines}}

Reply in British English, with JSON only."""

_EVIDENCE_LEAD = """   - evidence: first, one sentence describing what the frames show about where the \
person in the red box \
crosses: the surface, any road joining near the crossing point, and the lanes they cross.
   Then, based on that sentence:"""

EVIDENCE_FIRST = f"""You are a trained road-safety auditor. You are shown {{intro}}.

{_COMMON}

1. road, for the stretch of road the car drives along:
{{scene_lines}}
{{road_lines}}

2. person, for where the person in the red box crosses:
{_EVIDENCE_LEAD}
{_PERSON_PLAIN.rsplit(chr(10), 1)[0]}

Answer with JSON only, in British English."""

PROMPTS = {"plain": PLAIN, "person_first": PERSON_FIRST, "evidence_first": EVIDENCE_FIRST}


def prompt_text(wording: str, n_frames: int) -> str:
    return PROMPTS[wording].format(intro=intro(n_frames), scene_lines=scene_lines(), road_lines=road_lines())


def prompt_version(wording: str) -> str:
    """Hash of the wording's text (with a placeholder frame count) and schema, as vlm-street-audit's prompt_version."""
    text = PROMPTS[wording] + json.dumps(schema(wording), sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def build_messages(frames, wording: str, max_side: int = 1280) -> list[dict]:
    """All frames in time order, then the text; images encoded as in the audit (longest side at most max_side)."""
    from vlm_street_audit.vlm import encode_image

    content = [{"type": "image_url", "image_url": {"url": encode_image(f, max_side)}} for f in frames]
    content.append({"type": "text", "text": prompt_text(wording, len(frames))})
    return [{"role": "user", "content": content}]
