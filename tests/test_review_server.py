"""The review form's server on made-up data and a made-up key: pictures that exist only, captions, media addresses
that change with the file, video ranges (no reviewer answer is involved)."""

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
KEY = "made-up-key-for-tests"


def write(path: Path, data: bytes = b"\xff\xd8 made-up jpeg") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


@pytest.fixture(scope="module")
def form(tmp_path_factory):
    data = tmp_path_factory.mktemp("form")
    (data / "claims").mkdir()
    (data / "claims" / "sample.csv").write_text("claim_id,country,locality\nc001,A,a\nc002,B,b\nc003,C,c\n")
    for k in range(8):
        write(data / "claims" / "img" / f"c001_{k}.jpg")
    for k in range(6):  # a short track: four moments, the close-up and the path
        write(data / "claims" / "img" / f"c002_{k}.jpg")
    write(data / "claims" / "clips" / "c001.mp4", bytes(range(256)) * 40)
    (data / "audit").mkdir()
    (data / "audit" / "sample.csv").write_text("window_id,clip_id,country,locality\nb001,w1,A,a\n")
    for k in range(5):
        write(data / "audit" / "frames" / "w1" / f"f{k}.jpg")
    (data / "marking").mkdir()
    (data / "marking" / "sample.csv").write_text("claim_id,country,locality\nd001,A,a\nd002,B,b\n")
    for k in range(7):
        write(data / "marking" / "img" / f"d001_{k}.jpg")
    write(data / "marking" / "clips" / "d001.mp4", b"x" * 1000)
    (data / "reviewers.json").write_text(json.dumps({KEY: "1"}))
    os.environ["REVIEW_DATA"] = str(data)
    spec = importlib.util.spec_from_file_location("review_server_under_test", SERVER)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    server = ThreadingHTTPServer(("127.0.0.1", 0), module.Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield module, data, f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()


def get(url, headers=None):
    request = urllib.request.Request(url, headers=headers or {})
    try:
        with urllib.request.urlopen(request) as response:
            return response.status, dict(response.headers), response.read()
    except urllib.error.HTTPError as error:
        return error.code, dict(error.headers), error.read()


def items(base):
    return json.loads(get(f"{base}/api/items?k={KEY}")[2])


def test_only_existing_pictures_are_listed_with_their_captions(form):
    _, _, base = form
    d = items(base)
    claims = {i["id"]: i for i in d["items"]["claims"]}
    assert set(claims) == {"c001", "c002"}  # c003 has no picture
    assert len(claims["c002"]["images"]) == 6
    assert claims["c002"]["labels"][3:] == ["Moment 4", "Close-up of the person", "Path of the feet (yellow)"]
    assert claims["c001"]["labels"][-2] == "Close-up of the person"
    marking = {i["id"]: i for i in d["items"]["marking"]}
    assert set(marking) == {"d001"} and len(marking["d001"]["images"]) == 7
    assert len(d["items"]["audit"][0]["images"]) == 5


def test_media_answer_under_the_versioned_address(form):
    _, _, base = form
    d = items(base)
    for rel in d["items"]["claims"][1]["images"] + [d["items"]["marking"][0]["images"][0]]:
        code, headers, _ = get(f"{base}/img/{rel}?v={d['versions'][rel]}&k={KEY}")
        assert code == 200 and d["versions"][rel] in headers["ETag"]
    code, _, _ = get(f"{base}/img/claims/img/c002_7.jpg?v=1&k={KEY}")
    assert code == 404  # a missing picture is not served
    rel = "claims/clips/c001.mp4"
    code, headers, body = get(f"{base}/video/{rel}?v={d['versions'][rel]}&k={KEY}", {"Range": "bytes=100-199"})
    assert code == 206 and len(body) == 100 and headers["Content-Range"] == "bytes 100-199/10240"


def test_a_replaced_file_gets_a_new_address_without_a_restart(form):
    _, data, base = form
    rel = "claims/clips/c001.mp4"
    before = items(base)["versions"][rel]
    code, headers, _ = get(f"{base}/video/{rel}?k={KEY}", {"Range": "bytes=0-9"})
    old_tag = headers["ETag"]
    time.sleep(0.01)
    write(data / rel, b"y" * 5000)  # replaced while the form runs
    after = items(base)["versions"][rel]
    assert after != before
    # the browser holds part of the old file: If-Range does not match, so the whole new file comes
    code, headers, body = get(f"{base}/video/{rel}?k={KEY}", {"Range": "bytes=10-19", "If-Range": old_tag})
    assert code == 200 and len(body) == 5000
    code, headers, body = get(f"{base}/video/{rel}?k={KEY}", {"Range": "bytes=10-19", "If-Range": headers["ETag"]})
    assert code == 206 and len(body) == 10


def test_a_wrong_key_gets_nothing(form):
    _, _, base = form
    assert get(f"{base}/img/claims/img/c001_0.jpg?k=wrong")[0] == 403
