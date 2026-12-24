"""Task F of the review form (adjudication) on made-up data and made-up keys: only reviewer 5 and the test key see it
and reviewer 5 sees only it; each item carries its own task's questions and media and asks only its disputed
questions; answers are checked against them, save and reload; the other reviewers' form is unchanged."""

import importlib.util
import json
import os
import sys
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

SERVER = Path(__file__).resolve().parents[1] / "scripts" / "review" / "review_server.py"
ONE, FIVE = "made-up-key-reviewer-1", "made-up-key-reviewer-5"


def write(path: Path, data: bytes = b"\xff\xd8 made-up jpeg") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


@pytest.fixture(scope="module")
def form(tmp_path_factory):
    data = tmp_path_factory.mktemp("form_f")
    (data / "claims").mkdir()
    (data / "claims" / "sample.csv").write_text("claim_id,country,locality\nc001,A,a\n")
    for k in range(8):
        write(data / "claims" / "img" / f"c001_{k}.jpg")
    write(data / "claims" / "clips" / "c001.mp4", bytes(range(256)) * 8)
    (data / "audit").mkdir()
    (data / "audit" / "sample.csv").write_text("window_id,clip_id,country,locality\nw001,clipw,B,b\n")
    write(data / "audit" / "frames" / "clipw" / "f0.jpg")
    (data / "law").mkdir()
    (data / "law" / "sample.csv").write_text(
        'claim_id,country,locality,conditions\nc001,A,a,"[[""X1"", ""first""], [""X2"", ""second""]]"\n')
    (data / "marking").mkdir()
    (data / "marking" / "sample.csv").write_text("claim_id,country,locality\nd001,C,c\n")
    write(data / "marking" / "img" / "d001_0.jpg")
    write(data / "marking" / "clips" / "d001.mp4", b"x" * 500)
    (data / "adjudication").mkdir()
    (data / "adjudication" / "sample.csv").write_text(
        "item_id,kind,source,clip_id,country,locality,asked\n"
        'f001,claims,c001,,A,a,"[""q1"", ""q2""]"\n'
        'f002,audit,w001,clipw,B,b,"[""q2""]"\n'
        'f003,law,c001,,A,a,"[""X2""]"\n'
        'f004,marking,d001,,C,c,"[""q1"", ""q2""]"\n')
    (data / "reviewers.json").write_text(json.dumps({ONE: "1", FIVE: "5"}))
    os.environ["REVIEW_DATA"] = str(data)
    spec = importlib.util.spec_from_file_location("review_server_task_f", SERVER)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    server = ThreadingHTTPServer(("127.0.0.1", 0), module.Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield module, data, f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()


def call(url, body=None, headers=None):
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(url, data=data, headers=headers or {})
    try:
        with urllib.request.urlopen(request) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as error:
        return error.code, error.read()


def items(base, key):
    return json.loads(call(f"{base}/api/items?k={key}")[1])


def test_reviewer_5_sees_only_task_f_with_each_items_own_task(form):
    _, _, base = form
    one, five = items(base, ONE), items(base, FIVE)
    assert "adjudication" not in one["checks"] and set(one["checks"]) == {"claims", "audit", "law", "marking"}
    assert list(five["checks"]) == ["adjudication"]
    spec = five["checks"]["adjudication"]
    assert spec["kinds"]["claims"]["questions"] == one["checks"]["claims"]["questions"]
    assert spec["kinds"]["law"]["answers"] == one["checks"]["law"]["answers"]
    f = {i["id"]: i for i in five["items"]["adjudication"]}
    assert [f[i]["kind"] for i in sorted(f)] == ["claims", "audit", "law", "marking"]
    assert f["f001"]["video"] == "claims/clips/c001.mp4" and len(f["f001"]["images"]) == 8
    assert f["f002"]["asked"] == ["q2"] and f["f002"]["images"] == ["audit/frames/clipw/f0.jpg"]
    assert f["f003"]["conditions"] == [["X2", "second"]]  # only the disputed condition
    assert "vlm" not in json.dumps(five).lower() and "reviewer_1" not in json.dumps(five)
    rel = f["f004"]["video"]
    assert call(f"{base}/video/{rel}?k={FIVE}", headers={"Range": "bytes=0-9"})[0] == 206
    assert call(f"{base}/img/audit/frames/clipw/f0.jpg?k={FIVE}")[0] == 200


def test_answers_follow_the_items_questions_and_reload(form):
    module, data, base = form
    ok = call(f"{base}/api/answer?k={FIVE}", {"check": "adjudication", "item": "f003", "X2": "yes"})
    assert ok[0] == 200 and json.loads(ok[1])["saved"]["X2"] == "yes"
    assert call(f"{base}/api/answer?k={FIVE}", {"check": "adjudication", "item": "f003", "X2": "maybe"})[0] == 400
    code, body = call(f"{base}/api/answer?k={FIVE}", {"check": "adjudication", "item": "f002", "q1": "none",
                                                      "q2": "no"})
    saved = json.loads(body)["saved"]
    assert code == 200 and saved["q2"] == "no" and "q1" not in saved  # q1 was not disputed: not asked, not kept
    assert call(f"{base}/api/answer?k={FIVE}", {"check": "adjudication", "item": "f001", "q1": "no"})[0] == 200
    back = json.loads(call(f"{base}/api/answers?k={FIVE}")[1])["adjudication"]
    assert back["f003"]["X2"] == "yes" and back["f001"]["q1"] == "no"
    assert module.complete("adjudication", back["f001"], "f001") and module.complete("adjudication", back["f002"],
                                                                                     "f002")
    assert call(f"{base}/api/answer?k={ONE}", {"check": "adjudication", "item": "f001", "q1": "no"})[0] == 400
    rows = call(f"{base}/export/adjudication.csv")[1].decode("utf-8-sig").splitlines()
    assert rows[0] == "item_id,rater,kind,source,question,answer,comment"
    assert "f003,reviewer_5,law,c001,X2,yes," in rows
    assert not (data / "answers_claims_reviewer_5.json").exists()
