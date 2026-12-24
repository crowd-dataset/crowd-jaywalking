"""Task E of the review form (candidates stage 2 did not count) on made-up data and made-up keys: only reviewer 4 and
the throwaway test key see it and see only it, the other reviewers' form is unchanged, answers save and reload, the
test key's answers stay apart and leave no trace in the exports, and a token taken out stops working at once."""

import importlib.util
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

SERVER = Path(__file__).resolve().parents[1] / "scripts" / "review" / "review_server.py"
ONE, FOUR, TEST = "made-up-key-reviewer-1", "made-up-key-reviewer-4", "made-up-key-test"


def write(path: Path, data: bytes = b"\xff\xd8 made-up jpeg") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


@pytest.fixture(scope="module")
def form(tmp_path_factory):
    data = tmp_path_factory.mktemp("form_e")
    (data / "claims").mkdir()
    (data / "claims" / "sample.csv").write_text("claim_id,country,locality\nc001,A,a\n")
    for k in range(8):
        write(data / "claims" / "img" / f"c001_{k}.jpg")
    (data / "audit").mkdir()
    (data / "audit" / "sample.csv").write_text("window_id,clip_id,country,locality\nb001,w1,A,a\n")
    write(data / "audit" / "frames" / "w1" / "f0.jpg")
    (data / "rejected").mkdir()
    (data / "rejected" / "sample.csv").write_text("claim_id,country,locality\ne001,A,a\ne002,B,b\n")
    for item in ("e001", "e002"):
        for k in range(6):
            write(data / "rejected" / "img" / f"{item}_{k}.jpg")
        write(data / "rejected" / "clips" / f"{item}.mp4", bytes(range(256)) * 8)
    (data / "reviewers.json").write_text(json.dumps({ONE: "1", FOUR: "4", TEST: "test"}))
    os.environ["REVIEW_DATA"] = str(data)
    spec = importlib.util.spec_from_file_location("review_server_task_e", SERVER)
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
            return response.status, dict(response.headers), response.read()
    except urllib.error.HTTPError as error:
        return error.code, dict(error.headers), error.read()


def items(base, key):
    return json.loads(call(f"{base}/api/items?k={key}")[2])


def test_reviewer_4_sees_only_task_e_and_the_others_do_not_see_it(form):
    _, _, base = form
    one, four, test = items(base, ONE), items(base, FOUR), items(base, TEST)
    assert "rejected" not in one["checks"] and "rejected" not in one["items"]
    assert set(one["checks"]) >= {"claims", "audit"}
    assert list(four["checks"]) == ["rejected"] and list(test["checks"]) == ["rejected"]
    assert four["checks"]["rejected"]["questions"] == one["checks"]["claims"]["questions"]  # same as task A
    assert four["checks"]["rejected"]["title"].startswith("Task E")
    assert [i["id"] for i in four["items"]["rejected"]] == ["e001", "e002"]
    assert set(json.loads(call(f"{base}/api/answers?k={FOUR}")[2])) == {"rejected"}


def test_media_only_for_the_reviewers_of_the_task(form):
    _, _, base = form
    d = items(base, FOUR)
    rel = d["items"]["rejected"][0]["video"]
    code, headers, body = call(f"{base}/video/{rel}?v={d['versions'][rel]}&k={FOUR}", headers={"Range": "bytes=0-99"})
    assert code == 206 and len(body) == 100
    assert call(f"{base}/video/{rel}?k={ONE}")[0] == 404
    assert call(f"{base}/img/claims/img/c001_0.jpg?k={FOUR}")[0] == 404
    assert call(f"{base}/img/{d['items']['rejected'][0]['images'][0]}?k={TEST}")[0] == 200


def test_answers_save_reload_and_stay_with_their_reviewer(form):
    module, data, base = form
    assert call(f"{base}/api/answer?k={ONE}", {"check": "rejected", "item": "e001", "q1": "yes"})[0] == 400
    code, _, body = call(f"{base}/api/answer?k={FOUR}", {"check": "rejected", "item": "e001", "q1": "yes", "q2": "no"})
    assert code == 200 and json.loads(body)["saved"]["q2"] == "no"
    assert json.loads(call(f"{base}/api/answers?k={FOUR}")[2])["rejected"]["e001"]["q1"] == "yes"
    assert call(f"{base}/api/answer?k={FOUR}", {"check": "claims", "item": "c001", "q1": "yes"})[0] == 400
    code, _, _ = call(f"{base}/api/answer?k={TEST}", {"check": "rejected", "item": "e002", "q1": "no"})
    assert code == 200
    assert json.loads(call(f"{base}/api/answers?k={TEST}")[2])["rejected"]["e002"]["q1"] == "no"
    assert (data / "answers_rejected_reviewer_test.json").is_file()
    assert (data / "answers_log_test.jsonl").is_file()
    log = (data / "answers_log.jsonl").read_text()
    assert '"reviewer": "4"' in log and '"reviewer": "test"' not in log
    export = call(f"{base}/export/rejected.csv")[2].decode("utf-8-sig").splitlines()
    assert export[0].startswith("claim_id,rater") and {line.split(",")[1] for line in export[1:]} == {"reviewer_4"}
    claims = call(f"{base}/export/claims.csv")[2].decode("utf-8-sig")
    assert "reviewer_4" not in claims and "reviewer_test" not in claims
    assert module.complete("rejected", {"q1": "no"})


def test_a_token_taken_out_stops_at_once(form):
    _, data, base = form
    assert call(f"{base}/api/items?k={TEST}")[0] == 200
    time.sleep(0.01)
    tokens = json.loads((data / "reviewers.json").read_text())
    del tokens[TEST]
    (data / "reviewers.json").write_text(json.dumps(tokens))
    assert call(f"{base}/api/items?k={TEST}")[0] == 403
    assert call(f"{base}/api/items?k={FOUR}")[0] == 200


def test_the_page_script_parses():
    """A syntax error in the page stops every task from loading (2026-12-23); checked with node when it is there."""
    import re
    import shutil
    import subprocess
    import tempfile

    node = shutil.which("node")
    if not node:
        pytest.skip("node is not installed")
    page = (SERVER.parent / "review_page.html").read_text(encoding="utf-8")
    with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False) as handle:
        handle.write("\n".join(re.findall(r"<script>(.*?)</script>", page, re.S)))
    assert subprocess.run([node, "--check", handle.name], capture_output=True).returncode == 0
    Path(handle.name).unlink()
