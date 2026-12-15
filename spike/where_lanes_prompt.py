"""How many lanes the road has that a person walks across: a request on its own (lanes only).

The request of spike/where_prompt.py gave "2" for almost every road, so the number of lanes is asked here alone,
with a definition of a lane, in three wordings written before any answer was seen. The introduction (the frames
and the red box) and the general instruction are those of spike/where_prompt.py, imported, not copied.
- per_direction: one-way or not, the lanes in each direction, then the total;
- wide_or_not: two yes/no questions, three or more lanes in total and four or more;
- markings_first: one sentence on the markings and the vehicles side by side, then the total.

Every wording maps to one class for the comparison with JAAD's num_lanes (lanes_class): 2_or_fewer, 3, 4_or_more,
or non_answer (cannot_tell, not_applicable, an inconsistent pair or no answer).
"""

from __future__ import annotations

import hashlib
import json

from where_prompt import _COMMON, intro

WORDINGS = ("per_direction", "wide_or_not", "markings_first")
CLASSES = ("2_or_fewer", "3", "4_or_more")
NON_ANSWER = "non_answer"

DEFINITION = ("A lane is the width that one line of moving cars uses. Count marked lanes; where no lanes are "
              "marked, count how many lines of cars can drive side by side. Do not count parking lanes, bus bays, "
              "cycle lanes or the hard shoulder.")

YES_NO = ["yes", "no", "cannot_tell"]
DIRECTION = ["0", "1", "2", "3", "4_or_more", "cannot_tell"]
TOTAL = ["1", "2", "3", "4_or_more", "cannot_tell", "not_applicable"]
WIDE = ["yes", "no", "cannot_tell", "not_applicable"]

_NOT_A_ROAD = "not_applicable if the person does not walk across a road (a car park, yard, square or open ground)"

_TOTAL_LINE = f"   - lanes_total: lanes in total, both directions together; {_NOT_A_ROAD}. ({' / '.join(TOTAL)})"

ITEMS = {
    "per_direction": "\n".join([
        f"   - one_way: the road is one-way for motor traffic. ({' / '.join(YES_NO)})",
        "   - lanes_direction_a: lanes in the direction of the camera car or, if the car is not on this road, of "
        f"the nearer side. ({' / '.join(DIRECTION)})",
        f"   - lanes_direction_b: lanes in the opposite direction, 0 for a one-way road. ({' / '.join(DIRECTION)})",
        _TOTAL_LINE]),
    "wide_or_not": "\n".join([
        "   - more_than_two_lanes: three or more lanes in total, both directions together; "
        f"{_NOT_A_ROAD}. ({' / '.join(WIDE)})",
        "   - four_or_more_lanes: four or more lanes in total, for example two in each direction; "
        f"{_NOT_A_ROAD}. ({' / '.join(WIDE)})"]),
    "markings_first": "\n".join([
        "   - markings: first, one sentence on the road markings and the traffic: the centre line or median, the "
        "lane lines, and how many vehicles drive or stand side by side in each direction.",
        "   Then, based on that sentence:",
        _TOTAL_LINE]),
}

TEMPLATE = """You are a trained road-safety auditor. You are shown {intro}.

{common}

The questions are about the road that the person in the red box walks across. {definition}

lanes:
{items}

Answer with JSON only, in British English."""


def schema(wording: str) -> dict:
    enum = {"per_direction": {"one_way": YES_NO, "lanes_direction_a": DIRECTION, "lanes_direction_b": DIRECTION,
                              "lanes_total": TOTAL},
            "wide_or_not": {"more_than_two_lanes": WIDE, "four_or_more_lanes": WIDE},
            "markings_first": {"markings": None, "lanes_total": TOTAL}}[wording]
    properties = {k: ({"type": "string", "maxLength": 240} if v is None else {"enum": v}) for k, v in enum.items()}
    lanes = {"type": "object", "additionalProperties": False, "required": list(properties), "properties": properties}
    return {"type": "object", "additionalProperties": False, "required": ["lanes"], "properties": {"lanes": lanes}}


def prompt_text(wording: str, n_frames: int) -> str:
    return TEMPLATE.format(intro=intro(n_frames), common=_COMMON, definition=DEFINITION, items=ITEMS[wording])


def prompt_version(wording: str) -> str:
    """Hash of the wording's text (with a placeholder frame count) and schema, as in spike/where_prompt.py."""
    text = TEMPLATE.format(intro="{intro}", common=_COMMON, definition=DEFINITION, items=ITEMS[wording])
    return hashlib.sha256((text + json.dumps(schema(wording), sort_keys=True)).encode()).hexdigest()[:12]


def build_messages(frames, wording: str, max_side: int = 1280) -> list[dict]:
    """All frames in time order, then the text; images encoded as in the audit."""
    from vlm_street_audit.vlm import encode_image

    content = [{"type": "image_url", "image_url": {"url": encode_image(f, max_side)}} for f in frames]
    content.append({"type": "text", "text": prompt_text(wording, len(frames))})
    return [{"role": "user", "content": content}]


def total_class(value: str) -> str:
    return {"1": "2_or_fewer", "2": "2_or_fewer", "3": "3", "4_or_more": "4_or_more"}.get(value, NON_ANSWER)


def lanes_class(wording: str, answer: dict | None) -> str:
    """The class of an answer (the 'lanes' object). wide_or_not: no -> 2_or_fewer; yes and no -> 3; yes and yes ->
    4_or_more; anything else (cannot_tell, not_applicable, yes and cannot_tell) is a non-answer."""
    if not answer:
        return NON_ANSWER
    if wording == "wide_or_not":
        three, four = answer.get("more_than_two_lanes"), answer.get("four_or_more_lanes")
        if three == "no":
            return "2_or_fewer"
        if three == "yes":
            return {"no": "3", "yes": "4_or_more"}.get(four, NON_ANSWER)
        return NON_ANSWER
    return total_class(answer.get("lanes_total", ""))


def direction_sum_class(answer: dict | None) -> str:
    """per_direction only, a diagnostic: the class of lanes_direction_a + lanes_direction_b (4_or_more counts 4)."""
    if not answer:
        return NON_ANSWER
    values = [answer.get("lanes_direction_a"), answer.get("lanes_direction_b")]
    if any(v not in DIRECTION[:5] for v in values):
        return NON_ANSWER
    total = sum(4 if v == "4_or_more" else int(v) for v in values)
    return NON_ANSWER if total == 0 else ("2_or_fewer" if total <= 2 else "3" if total == 3 else "4_or_more")


def jaad_class(num_lanes: str) -> str:
    """JAAD's num_lanes (1 to 6) as a class."""
    n = int(num_lanes)
    return "2_or_fewer" if n <= 2 else "3" if n == 3 else "4_or_more"
