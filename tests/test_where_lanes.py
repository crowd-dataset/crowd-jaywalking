"""Tests for the lanes-only request (spike/where_lanes_prompt.py, where_lanes_client.py) and its tables against
JAAD (scripts/crowd/where_lanes_tables.py), on made-up answers. Need vlm-street-audit on the path
(PYTHONPATH=<vlm-street-audit>/src); skipped without it.
"""

import csv
import json
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "spike"))
sys.path.insert(0, str(ROOT / "scripts" / "crowd"))

pytest.importorskip("vlm_street_audit.vlm")
import where_lanes_prompt as lp  # noqa: E402
import where_lanes_tables as lt  # noqa: E402
import where_prompt as wp  # noqa: E402


def test_text_definition_and_intro():
    for wording in lp.WORDINGS:
        text = lp.prompt_text(wording, 6)
        assert lp.DEFINITION in text and wp.intro(6) in text and wp._COMMON in text
        assert "the road that the person in the red box walks across" in text
        for key in lp.schema(wording)["properties"]["lanes"]["properties"]:
            assert f"- {key}:" in text
    assert len({lp.prompt_version(w) for w in lp.WORDINGS}) == 3
    order = list(lp.schema("markings_first")["properties"]["lanes"]["properties"])
    assert order == ["markings", "lanes_total"]


def test_classes():
    assert [lp.jaad_class(v) for v in "123456"] == ["2_or_fewer"] * 2 + ["3"] + ["4_or_more"] * 3
    cls = lp.lanes_class
    assert cls("wide_or_not", {"more_than_two_lanes": "no", "four_or_more_lanes": "yes"}) == "2_or_fewer"
    assert cls("wide_or_not", {"more_than_two_lanes": "yes", "four_or_more_lanes": "no"}) == "3"
    assert cls("wide_or_not", {"more_than_two_lanes": "yes", "four_or_more_lanes": "yes"}) == "4_or_more"
    assert cls("wide_or_not", {"more_than_two_lanes": "yes", "four_or_more_lanes": "cannot_tell"}) == "non_answer"
    assert cls("wide_or_not", {"more_than_two_lanes": "not_applicable", "four_or_more_lanes": "no"}) == "non_answer"
    assert cls("per_direction", {"lanes_total": "1"}) == "2_or_fewer"
    assert cls("markings_first", {"lanes_total": "not_applicable"}) == "non_answer"
    assert cls("per_direction", None) == "non_answer"
    assert lp.direction_sum_class({"lanes_direction_a": "2", "lanes_direction_b": "1"}) == "3"
    assert lp.direction_sum_class({"lanes_direction_a": "4_or_more", "lanes_direction_b": "0"}) == "4_or_more"
    assert lp.direction_sum_class({"lanes_direction_a": "cannot_tell", "lanes_direction_b": "0"}) == "non_answer"


def _people(n=60):
    lanes = ["1", "2", "3", "4", "6"]
    return [{"item_id": f"j{i:03d}", "num_lanes": lanes[i % 5], "half": "development", "road_type": "street"}
            for i in range(n)]


def test_tables_perfect_and_constant():
    people = _people()
    draws = np.random.Generator(np.random.PCG64(1)).integers(0, len(people), (200, len(people)))
    total = {"2_or_fewer": "2", "3": "3", "4_or_more": "4_or_more"}
    answers = {}
    for p in people:
        answers[(p["item_id"], lt.PRIMARY, "per_direction")] = {"lanes": {"lanes_total": total[lp.jaad_class(
            p["num_lanes"])], "lanes_direction_a": "1", "lanes_direction_b": "1"}}
        answers[(p["item_id"], lt.PRIMARY, "markings_first")] = {"lanes": {"lanes_total": "2"}}
    specs = [(lt.PRIMARY, "per_direction", "lanes"), (lt.PRIMARY, "markings_first", "lanes"),
             (lt.PRIMARY, "wide_or_not", "lanes"), (lt.PRIMARY, "per_direction", "sum")]
    rows, tables = lt.evaluate(answers, people, specs, draws)
    by = {(r["wording"]): r for r in rows}
    assert by["per_direction"]["kappa"] == 1 and by["per_direction"]["low"] == 1
    assert by["markings_first"]["kappa"] == 0                    # one answer for everyone
    assert by["wide_or_not"]["missing"] == 60 and by["wide_or_not"]["non_answer"] == 60
    assert by["per_direction (sum of directions)"]["kappa"] == 0
    assert tables[(lt.PRIMARY, "per_direction")] == [[24, 0, 0, 0], [0, 12, 0, 0], [0, 0, 24, 0]]
    decision = lt.rule(rows)
    assert decision["winner"] == "per_direction" and decision["adopted"]


def test_rule_threshold():
    rows = [{"model": lt.PRIMARY, "kind": "lanes", "wording": "a", "kappa": 0.39},
            {"model": lt.PRIMARY, "kind": "lanes", "wording": "b", "kappa": 0.2},
            {"model": lt.SECOND, "kind": "lanes", "wording": "c", "kappa": 0.9}]
    assert lt.rule(rows) == {"winner": "a", "kappa": 0.39, "adopted": False, "tied": []}


def test_tables_command(tmp_path):
    people = _people(30)
    with (tmp_path / "jaad.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(people[0]))
        writer.writeheader()
        writer.writerows(people + [{"item_id": "t1", "num_lanes": "2", "half": "test", "road_type": "street"}])
    lines = []
    for p in people:
        for model in (lt.PRIMARY, lt.SECOND):
            lines.append({"item_id": p["item_id"], "model": model, "wording": "wide_or_not",
                          "answer": {"lanes": {"more_than_two_lanes": "yes", "four_or_more_lanes": "no"}}})
        lines.append({"item_id": p["item_id"], "model": lt.PRIMARY, "wording": "audit",
                      "answer": {"road": {"number_of_lanes": "2"}}})
    (tmp_path / "a.jsonl").write_text("\n".join(json.dumps(x) for x in lines))
    run = subprocess.run([sys.executable, str(ROOT / "scripts/crowd/where_lanes_tables.py"), str(tmp_path / "a.jsonl"),
                          str(tmp_path / "jaad.csv"), str(tmp_path / "out"), "--audit"],
                         capture_output=True, text=True, check=True)
    assert "n = 30 people" in run.stdout and "NOT ADOPTED" in run.stdout
    kappas = list(csv.DictReader((tmp_path / "out/lanes_kappa.csv").open()))
    assert len(kappas) == 3 * 2 + 2 + 1   # 3 wordings x 2 models, the sum diagnostic x 2, the audit prompt
    assert {r["wording"] for r in kappas if r["missing"] == "30"} >= {"per_direction", "markings_first"}


class _Handler(BaseHTTPRequestHandler):
    seen: list = []

    def do_POST(self):  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _Handler.seen.append(body)
        props = body["response_format"]["json_schema"]["schema"]["properties"]["lanes"]["properties"]
        answer = {"lanes": {k: (v["enum"][0] if "enum" in v else "a sentence") for k, v in props.items()}}
        data = json.dumps({"choices": [{"message": {"content": json.dumps(answer)}, "finish_reason": "stop"}]})
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(data.encode())

    def log_message(self, *args):
        pass


def test_client_against_local_server(tmp_path):
    from PIL import Image

    (tmp_path / "f").mkdir()
    for i in range(2):
        Image.new("RGB", (64, 36)).save(tmp_path / "f" / f"frame_{i}.jpg")
    with (tmp_path / "items.csv").open("w") as handle:
        handle.write("item_id,frames\nx1,f/frame_0.jpg;f/frame_1.jpg\n")
    server = HTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        subprocess.run([sys.executable, str(ROOT / "spike/where_lanes_client.py"), str(tmp_path / "items.csv"),
                        str(tmp_path), str(tmp_path / "answers"), "--base-url",
                        f"http://127.0.0.1:{server.server_address[1]}", "--parallel", "2"], check=True,
                       capture_output=True, text=True)
    finally:
        server.shutdown()
    assert len(_Handler.seen) == 3
    for body in _Handler.seen:
        assert body["temperature"] == 0 and body["seed"] == 0
        assert body["chat_template_kwargs"] == {"enable_thinking": False}
        assert body["response_format"]["json_schema"]["strict"] is True
        assert len([c for c in body["messages"][0]["content"] if c["type"] == "image_url"]) == 2
    for wording in lp.WORDINGS:
        record = json.loads((tmp_path / "answers" / wording / "x1.json").read_text())
        assert record["prompt_version"] == lp.prompt_version(wording) and record["answer"]["lanes"]
