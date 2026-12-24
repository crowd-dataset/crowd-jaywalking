"""Web form for the hand checks of the jaywalking analysis, like the crowd-cycling review form (2026-12-04).

Two reviewers each answer, item by item, the checks that until now were offline pages with answers kept in the
browser:

  claims  284 unmarked-crossing claims of stage 2 (scripts/crowd/make_validation_sample.py, 50 per continent): six
          evidence frames with the person boxed, a zoom of the middle frame and the path of the feet.
            q1  Does the person in the red box cross the carriageway?               yes / no / can't tell
            q2  Where they cross, is there a zebra crossing, a pedestrian signal
                or a crossing sign?                                                 yes / no / can't tell
          A claim is correct when q1 is yes and q2 is no.
  audit   335 street-audit windows (scripts/crowd/make_audit_check.py, five per country): five frames, 2 s apart.
            q1  Is a purpose-built pedestrian crossing in view in any frame?   none / marked / signalised / other /
                                                                              can't tell
            q2  Would people walking here need to cross this road?            yes / no / can't tell
  law     the claims of task A that stage 3 judged with conditions the model answered (make_law_check.py): the
          same clip and pictures, and each of those conditions of the country's rule set as a statement to answer
          yes / no / can't tell. The model's answers stay off the server (law_model.csv next to the scoring).
  marking further crossings (make_marking_check.py, added 2026-12-07): people stage 2 labelled as crossing at a
          zebra, signal or sign, 60 in each third of the countries ordered by the audited share of street windows
          without a facility. Same material, questions and instructions as the claims; neither the label nor the
          stratum is on the server.
  rejected task E (make_rejected_check.py, added 2026-12-23): candidates that stage 2 did not count as unmarked
          crossings (crossing check no, at a marking, undecided), a stratified sample, to measure what the model
          misses. Same material, questions and instructions as the claims; neither the label nor the stratum is on
          the server. Only reviewer 4 sees it, and reviewer 4 sees only it (ONLY, RESTRICTED).
  adjudication  task F (make_adjudication_check.py, added 2026-12-24): the items of tasks A to D on which two
          reviewers gave different decided answers, each asked again with its own task's media, questions and
          instructions (only the disputed questions of a window or a law claim), blind to every earlier answer.
          Only reviewer 5 sees it, and reviewer 5 sees only it. Answers are keyed by the task F item id.

Reviewers never see the model's answer. Each reviewer has one private link, /?k=TOKEN, for all checks; the tokens
are in DATA/reviewers.json (made on first start, mode 600, never in git or notes). A third reviewer was added on
2026-12-07: a missing reviewer's token is added at start and the existing ones are kept as they are. Reviewer 3
appears in the exports and the admin statistics only once they have saved an answer, so with two reviewers
everything is as before. Task D (marking) is served only when DATA/marking/sample.csv has items, task E (rejected)
only when DATA/rejected/sample.csv has items, task F (adjudication) only when DATA/adjudication/sample.csv has
items. Reviewer 4 (added 2026-12-23) answers task E only, reviewer 5 (added 2026-12-24) task F only.
The tokens file is read again when it changes, so a token added or taken out works without a restart. A token whose
reviewer is "test" is a throwaway key for testing the form: it sees what reviewer 4 sees, its answers go to
answers_<check>_reviewer_test.json and answers_log_test.jsonl, and it is never in the exports or the admin page.
Every page, image and answer request needs a valid token, and a token only gets its own reviewer's answers. Each
answer is saved here at once (answers_<check>_reviewer_<n>.json, and every save in answers_log.jsonl), so a
reviewer can stop and come back.

Data folder (REVIEW_DATA, default ~/crowd-jaywalking-review; not in git):
  claims/sample.csv (claim_id, continent, country, locality, ...) and claims/img/<claim_id>_<0-7>.jpg
  audit/sample.csv (window_id, clip_id, country, locality, ...)  and audit/frames/<clip_id>/frame_<s>.jpg
  law/sample.csv (claim_id, country, locality, conditions as a JSON list of [id, text]); media from claims/
  marking/sample.csv (claim_id, country, locality), marking/img/<claim_id>_<0-7>.jpg, marking/clips/<claim_id>.mp4
  rejected/sample.csv, rejected/img/ and rejected/clips/ in the same way
  adjudication/sample.csv (item_id, kind, source, clip_id, country, locality, asked as JSON); media of the source
  claims/clips/<claim_id>.mp4 and audit/clips/<window_id>.mp4 (spike/review_clips.py), shown above the pictures when
  there; the items are read at start, so restart the server after adding clips.

    python3 scripts/review/review_server.py            # http://127.0.0.1:8775 (REVIEW_PORT, REVIEW_HOST)

Pages: /?k=TOKEN the form; /admin progress and agreement of both reviewers; /export/claims.csv,
/export/audit.csv, /export/law.csv, /export/marking.csv, /export/rejected.csv and
/export/adjudication.csv the answers in the columns the
scoring scripts read (make_audit_check.py score, score_review.py). The admin page and the exports answer only
requests that did not come through the Cloudflare tunnel (on the TU/e network: http://<host>:8775/admin).
"""

import csv
import io
import json
import os
import re
import secrets
import threading
import time
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.expanduser(os.environ.get("REVIEW_DATA", "~/crowd-jaywalking-review"))
HOST = os.environ.get("REVIEW_HOST", "127.0.0.1")
PORT = int(os.environ.get("REVIEW_PORT", "8775"))
LOG = os.path.join(DATA, "answers_log.jsonl")
TOKENS_FILE = os.path.join(DATA, "reviewers.json")
REVIEWERS = ("1", "2", "3", "4", "5")
ALWAYS = ("1", "2")  # listed in the exports and on the admin page even before their first answer, as before
TEST = "test"  # a throwaway reviewer for testing the form (never in exports or admin)
ONLY = {"4": ("rejected",), "5": ("adjudication",), TEST: ("rejected", "adjudication")}  # who see only these tasks
RESTRICTED = ("rejected", "adjudication")  # tasks that only the reviewers of ONLY see
MAX_COMMENT = 2000

CHECKS = {
    "claims": {
        "title": "Task A: Pedestrian crossings",
        "intro": "Each item is one person, marked with a red box, in a short dashcam video and eight still pictures. "
                 "You say whether that person crosses the road, and whether there is a pedestrian crossing where "
                 "they do. About 30 seconds per item.",
        "guide": [
            "Watch the video first. It repeats; use Half speed if it is fast. The still pictures below show the "
            "same scene: six moments, a close-up of the middle one, and the path of the person's feet in yellow.",
            "Judge only the person in the red box. In some videos the box is missing for part of the time; the "
            "still pictures always show it. If the box is on the wrong person or on no person, choose "
            "Can't tell and say so in the comment.",
            "The carriageway is the part of the road for vehicles, including bus lanes, bike lanes and parking "
            "lanes. Footways, kerbs, car parks, squares, driveways, petrol stations and pedestrian streets are not.",
            "Question 1, Yes: the person walks onto the carriageway and across it, all the way or part of the way "
            "(for example to a traffic island). No: they stay on the footway or kerb, walk along the edge of the "
            "road, or only step out to a parked car or into a vehicle.",
            "Question 2 is about the spot where they cross, or within about 10 m of it (two car lengths). Yes: "
            "zebra stripes or painted crossing lines, a pedestrian signal or traffic lights for that crossing, or a "
            "pedestrian-crossing sign. No: none of these within 10 m, even if there is one further away.",
            "Answer what you see, not whether it is legal or safe. Choose Can't tell only when the video and "
            "pictures really do not show it (too dark, blurred, out of view).",
        ],
        "questions": {
            "q1": {"text": "Does the person in the red box cross the carriageway (all or part of the way)?",
                   "answers": [["yes", "Yes"], ["no", "No"], ["unclear", "Can't tell"]]},
            "q2": {"text": "Is there a zebra or painted crossing, a pedestrian or traffic signal, or a pedestrian "
                           "crossing sign where they cross (within about 10 m)?",
                   "answers": [["yes", "Yes"], ["no", "No"], ["unclear", "Can't tell"]]},
        },
        "labels": ["Moment 1", "Moment 2", "Moment 3", "Moment 4", "Moment 5", "Moment 6",
                   "Close-up of the person", "Path of the feet (yellow)"],
        "export": ["claim_id", "rater", "crosses_carriageway", "crossing_facility_at_crossing", "comment"],
    },
    "audit": {
        "title": "Task B: Street scenes",
        "intro": "Each item is 10 seconds of dashcam video and five still pictures from it, two seconds apart. You "
                 "say whether a pedestrian crossing is in view and whether people on foot would need to cross the "
                 "road there. About 30 seconds per item.",
        "guide": [
            "Watch the video first; the five pictures are moments from it (0, 2, 4, 6 and 8 s).",
            "Judge only the road the camera car drives on. A crossing over a side street does not count; a "
            "crossing over the car's own road at a junction does.",
            "Question 1 counts a crossing seen at any moment, near or far, as long as you can recognise it. "
            "Marked: zebra stripes or painted crossing lines, with no signal. Signalised: a crossing with a "
            "pedestrian signal or traffic lights that stop cars for it. Other: footbridge, underpass, or raised "
            "crossing without paint. None: nothing like this in view.",
            "If you see more than one kind, choose the first that applies in this order: Signalised, Marked, Other.",
            "Question 2, Yes: there is something to walk to on both sides of the road (homes, shops, offices, "
            "bus or tram stops, paths, parked cars), so people would want to cross here. No: for example a "
            "motorway, open country, or a wall, fence or water on one side.",
            "Choose Can't tell only when the video and pictures really do not show it (too dark, rain on the "
            "lens, blurred).",
        ],
        "questions": {
            "q1": {"text": "Is a pedestrian crossing of this road in view at any moment?",
                   "answers": [["none", "None"], ["marked", "Marked, no signal"], ["signalised", "Signalised"],
                               ["other", "Other (bridge, underpass, raised)"], ["unclear", "Can't tell"]]},
            "q2": {"text": "Would people on foot need to cross this road here (things to walk to on both sides)?",
                   "answers": [["yes", "Yes"], ["no", "No"], ["unclear", "Can't tell"]]},
        },
        "labels": ["0 s", "2 s", "4 s", "6 s", "8 s"],
        "export": ["window_id", "rater", "crossing_facility", "crossing_demand", "comment"],
    },
    "law": {
        "title": "Task C: The law at the crossing",
        "intro": "The same people as in task A, for the countries where the law has conditions that can be seen. For "
                 "each item you get two to six statements about the scene; say whether each is true. About 30 "
                 "seconds per item.",
        "guide": [
            "Watch the video and look at the pictures as in task A; judge the person in the red box.",
            "Answer each statement from what the video and pictures show: Yes if it is true, No if it is not, "
            "Can't tell if they do not show it (for example a distance you cannot judge, or a road not in view).",
            "Some statements repeat a legal phrase; read them literally. Where a statement gives a distance, use "
            "car lengths as a guide (one car length is about 5 m).",
            "If the person does not cross the road at all, answer Can't tell for statements about the crossing "
            "and say so in the comment.",
        ],
        "questions": {},  # per item: its conditions
        "answers": [["yes", "Yes"], ["no", "No"], ["unclear", "Can't tell"]],
        "labels": ["Moment 1", "Moment 2", "Moment 3", "Moment 4", "Moment 5", "Moment 6",
                   "Close-up of the person", "Path of the feet (yellow)"],
        "export": ["claim_id", "rater", "condition", "answer", "comment"],
    },
}
# Task D: the same instrument as task A on further people; nothing says what the model answered for them.
CHECKS["marking"] = {
    **CHECKS["claims"],
    "title": "Task D: More pedestrian crossings",
    "intro": "More people to check in the same way as task A: one person, marked with a red box, in a short "
             "dashcam video and eight still pictures. You say whether that person crosses the road, and whether "
             "there is a pedestrian crossing where they do. About 30 seconds per item.",
}
# Task E: the same instrument as task A on candidates stage 2 did not count; nothing says what the model answered.
CHECKS["rejected"] = {
    **CHECKS["claims"],
    "title": "Task E: People near the road",
    "intro": "Each item is one person, marked with a red box, in a short dashcam video and up to eight still "
             "pictures. Some of them cross the road and some do not. You say whether that person crosses the road, "
             "and whether there is a pedestrian crossing where they do. About 30 seconds per item.",
}
# Task F: items of tasks A to D asked again, each with its own task's instructions and questions ("kinds").
CHECKS["adjudication"] = {
    "title": "Task F: A second look",
    "intro": "Items from tasks A to D on which a second opinion is needed. Each item is asked exactly as in its own "
             "task, with that task's instructions (open How to answer on each item: they change with the task). "
             "About 30 seconds per item.",
    "guide": ["Each item says which task it comes from; answer it as that task asks."],
    "questions": {},
    "kinds": {k: {f: CHECKS[k][f] for f in ("title", "intro", "guide", "questions", "labels", "answers")
                  if f in CHECKS[k]} for k in ("claims", "audit", "law", "marking")},
    "export": ["item_id", "rater", "kind", "source", "question", "answer", "comment"],
}
LIKE_CLAIMS = ("claims", "marking", "rejected")
FIELDS = ("q1", "q2", "comment")

lock = threading.Lock()


def read_csv(path):
    with open(path, encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def clip(check, item):
    """The item's video (path relative to DATA), or "" when it has none."""
    path = f"{check}/clips/{item}.mp4"
    return path if os.path.isfile(os.path.join(DATA, path)) else ""


def pictures(folder, item):
    """The item's still pictures that exist (folder/<item>_<k>.jpg, k = 0..7), in their order."""
    paths = [f"{folder}/{item}_{k}.jpg" for k in range(8)]
    return [p for p in paths if os.path.isfile(os.path.join(DATA, p))]


def person_labels(count):
    """Captions of a person's pictures: the moments, then the close-up and the path of the feet (the evidence
    builder makes up to six moments; with a short track it makes fewer, and the last two stay the close-up and
    the path)."""
    if count < 3:
        return [f"Moment {k + 1}" for k in range(count)]
    return [f"Moment {k + 1}" for k in range(count - 2)] + ["Close-up of the person", "Path of the feet (yellow)"]


def version(rel):
    """The file's modification time: part of the media address, so a replaced file gets a new address."""
    try:
        return str(os.stat(os.path.join(DATA, rel)).st_mtime_ns)
    except OSError:
        return ""


def load_items():
    """{check: [item]}, each item {id, country, city, images: [file path relative to DATA], labels}; only files that
    exist are listed; no model answers."""
    items = {"claims": [], "audit": [], "law": [], "marking": [], "rejected": []}
    for r in read_csv(os.path.join(DATA, "claims", "sample.csv")):
        images = pictures("claims/img", r["claim_id"])
        if images:
            items["claims"].append({"id": r["claim_id"], "country": r["country"], "city": r["locality"],
                                    "images": images, "labels": person_labels(len(images)),
                                    "video": clip("claims", r["claim_id"])})
    for r in read_csv(os.path.join(DATA, "audit", "sample.csv")):
        folder = os.path.join(DATA, "audit", "frames", r["clip_id"])
        frames = sorted(f for f in os.listdir(folder) if os.path.isfile(os.path.join(folder, f))) \
            if os.path.isdir(folder) else []
        if frames:
            items["audit"].append({"id": r["window_id"], "country": r["country"], "city": r["locality"],
                                   "images": [f"audit/frames/{r['clip_id']}/{f}" for f in frames],
                                   "video": clip("audit", r["window_id"])})
    media = {i["id"]: i for i in items["claims"]}
    path = os.path.join(DATA, "law", "sample.csv")
    if os.path.isfile(path):
        for r in read_csv(path):
            if r["claim_id"] in media:
                items["law"].append({**media[r["claim_id"]], "conditions": json.loads(r["conditions"])})
    for check in ("marking", "rejected"):
        path = os.path.join(DATA, check, "sample.csv")
        if os.path.isfile(path):
            for r in read_csv(path):
                images = pictures(f"{check}/img", r["claim_id"])
                video = clip(check, r["claim_id"])
                if images or video:
                    items[check].append({"id": r["claim_id"], "country": r["country"], "city": r["locality"],
                                         "images": images, "labels": person_labels(len(images)), "video": video})
        if not items[check]:  # tasks D and E are dormant without items: not on the page, the admin page or exports
            del items[check]
            CHECKS.pop(check, None)
    items["adjudication"] = []
    path = os.path.join(DATA, "adjudication", "sample.csv")
    if os.path.isfile(path):
        for r in read_csv(path):
            kind, asked = r["kind"], json.loads(r["asked"])
            source = next((i for i in items.get(kind, []) if i["id"] == r["source"]), None)
            if source is None:
                continue  # its media are not on the form
            item = {**source, "id": r["item_id"], "kind": kind, "source": r["source"], "asked": asked}
            if kind == "law":
                item["conditions"] = [c for c in source["conditions"] if c[0] in asked]
            items["adjudication"].append(item)
    if not items["adjudication"]:
        del items["adjudication"]
        CHECKS.pop("adjudication", None)
    return items


def load_tokens():
    """{token: reviewer}; made once, mode 600; a reviewer without a token gets one, the others are kept."""
    if not os.path.exists(TOKENS_FILE):
        tokens = {secrets.token_urlsafe(16): r for r in REVIEWERS}
        fd = os.open(TOKENS_FILE, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w") as f:
            json.dump(tokens, f, indent=1)
    with open(TOKENS_FILE) as f:
        tokens = json.load(f)
    missing = [r for r in REVIEWERS if r not in {str(v) for v in tokens.values()}]
    if missing:
        tokens.update({secrets.token_urlsafe(16): r for r in missing})
        tmp = TOKENS_FILE + ".tmp"
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f:
            json.dump(tokens, f, indent=1)
        os.chmod(tmp, 0o600)
        os.replace(tmp, TOKENS_FILE)
    return read_tokens()


def read_tokens():
    with open(TOKENS_FILE) as f:
        return {str(k): str(v) for k, v in json.load(f).items() if str(v) in REVIEWERS + (TEST,)}


ITEMS = load_items()
IDS = {check: {i["id"] for i in items} for check, items in ITEMS.items()}
IMAGES = {check: {path for i in items for path in i["images"]} for check, items in ITEMS.items()}
VIDEOS = {check: {i["video"] for i in items if i["video"]} for check, items in ITEMS.items()}
CONDITIONS = {i["id"]: i["conditions"] for i in ITEMS["law"]}
ADJUDICATION = {i["id"]: i for i in ITEMS.get("adjudication", [])}
TOKENS = load_tokens()
TOKENS_SEEN = [os.stat(TOKENS_FILE).st_mtime_ns]


def tokens():
    """The tokens, read again when the file changed (a token added or taken out works without a restart)."""
    global TOKENS
    try:
        seen = os.stat(TOKENS_FILE).st_mtime_ns
        if seen != TOKENS_SEEN[0]:
            TOKENS, TOKENS_SEEN[0] = read_tokens(), seen
    except (OSError, ValueError):
        pass  # keep the tokens read last (the file is being replaced)
    return TOKENS


def checks_of(rev):
    """The tasks a reviewer sees, in the form's order."""
    if rev in ONLY:
        return [c for c in CHECKS if c in ONLY[rev]]
    return [c for c in CHECKS if c not in RESTRICTED]


def answers_path(check, rev):
    return os.path.join(DATA, f"answers_{check}_reviewer_{rev}.json")


def log_path(rev):
    return os.path.join(DATA, "answers_log_test.jsonl") if rev == TEST else LOG


def load_answers(check, rev):
    try:
        with open(answers_path(check, rev)) as f:
            return json.load(f)
    except FileNotFoundError:
        return {}


def active(check):
    """Reviewers 1 and 2, and any other reviewer who has saved an answer in this check; only reviewers who see it."""
    return [r for r in REVIEWERS if check in checks_of(r) and (r in ALWAYS or load_answers(check, r))]


def fields_of(check, item):
    """The answer fields of one item: its conditions for the law check, else q1, q2 and the comment."""
    if check == "law":
        return tuple(c for c, _ in CONDITIONS[item]) + ("comment",)
    if check == "adjudication":
        return tuple(ADJUDICATION[item]["asked"]) + ("comment",)
    return FIELDS


def complete(check, entry, item=None):
    """Both questions answered; for a claim whose person does not cross, q2 is not asked."""
    if check == "law":
        return all(entry.get(c) for c, _ in CONDITIONS.get(item, []))
    if check == "adjudication":
        it = ADJUDICATION.get(item, {})
        if it.get("kind") in LIKE_CLAIMS and entry.get("q1") in ("no", "unclear"):
            return True
        return all(entry.get(q) for q in it.get("asked", []))
    if check in LIKE_CLAIMS and entry.get("q1") in ("no", "unclear"):
        return True
    return bool(entry.get("q1")) and bool(entry.get("q2"))


def save_answer(check, rev, item, fields):
    with lock:
        ans = load_answers(check, rev)
        old = ans.get(item, {})
        entry = {k: fields[k] if fields.get(k) is not None else old.get(k, "") for k in fields_of(check, item)}
        entry["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
        ans[item] = entry
        tmp = answers_path(check, rev) + ".tmp"
        with open(tmp, "w") as f:
            json.dump(ans, f, indent=1, ensure_ascii=False)
        os.replace(tmp, answers_path(check, rev))
        with open(log_path(rev), "a") as f:
            f.write(json.dumps({"check": check, "reviewer": rev, "item": item, **entry}, ensure_ascii=False) + "\n")
        return entry


def kappa(pairs):
    """Cohen's kappa and raw agreement of label pairs."""
    n = len(pairs)
    if not n:
        return float("nan"), float("nan")
    observed = sum(x == y for x, y in pairs) / n
    left, right = Counter(x for x, _ in pairs), Counter(y for _, y in pairs)
    expected = sum(left[c] * right[c] for c in left) / n / n
    return ((observed - expected) / (1 - expected) if expected < 1 else 1.0), observed


def export_csv(check):
    out = io.StringIO()
    w = csv.writer(out)
    w.writerow(CHECKS[check]["export"])
    for rev in active(check):
        a = load_answers(check, rev)
        for item in ITEMS[check]:
            e = a.get(item["id"], {})
            if check == "law":
                for c, _ in item["conditions"]:
                    w.writerow([item["id"], f"reviewer_{rev}", c, e.get(c, ""), e.get("comment", "")])
            elif check == "adjudication":
                for q in item["asked"]:
                    w.writerow([item["id"], f"reviewer_{rev}", item["kind"], item["source"], q, e.get(q, ""),
                                e.get("comment", "")])
            else:
                w.writerow([item["id"], f"reviewer_{rev}", e.get("q1", ""), e.get("q2", ""), e.get("comment", "")])
    return out.getvalue().encode("utf-8-sig")


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        if "/img/" not in self.path and "/video/" not in self.path:
            # never log the token
            print(time.strftime("%F %T"), self.headers.get("Cf-Connecting-Ip") or self.client_address[0],
                  re.sub(r"k=[^& ]+", "k=***", fmt % args), flush=True)

    def direct(self):
        """True on the machine itself or the TU/e network; False for requests through the Cloudflare tunnel."""
        return not any(h in self.headers for h in ("Cf-Connecting-Ip", "Cf-Ray", "X-Forwarded-For"))

    def reviewer(self, query):
        return tokens().get((query.get("k") or [""])[0])

    def send(self, code, body, ctype="text/plain; charset=utf-8", extra=None):
        if isinstance(body, str):
            body = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "no-referrer")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def send_json(self, obj, code=200):
        self.send(code, json.dumps(obj, ensure_ascii=False), "application/json; charset=utf-8")

    def send_image(self, rel, rev):
        if not any(rel in IMAGES[c] for c in checks_of(rev)):
            return self.send(404, "no such image")
        with open(os.path.join(DATA, rel), "rb") as f:
            body = f.read()
        self.send_response(200)
        self.send_header("ETag", f'"{version(rel)}-{len(body)}"')
        self.send_header("Content-Type", "image/jpeg")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "private, max-age=86400")
        self.end_headers()
        if self.command != "HEAD":
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

    def send_video(self, rel, rev):
        if not any(rel in VIDEOS[c] for c in checks_of(rev)):
            return self.send(404, "no such video")
        path = os.path.join(DATA, rel)
        size = os.path.getsize(path)
        tag = f'"{version(rel)}-{size}"'
        start, end = 0, size - 1
        m = re.match(r"bytes=(\d*)-(\d*)$", self.headers.get("Range") or "")
        stale = self.headers.get("If-Range") not in (None, tag)  # the browser's part is of another file: send it all
        if m and (m.group(1) or m.group(2)) and not stale:
            if m.group(1):
                start = int(m.group(1))
                end = min(int(m.group(2)), size - 1) if m.group(2) else size - 1
            else:  # the last N bytes
                start = max(0, size - int(m.group(2)))
            if start > end or start >= size:
                return self.send(416, "", extra={"Content-Range": f"bytes */{size}"})
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        else:
            self.send_response(200)
        self.send_header("Content-Type", "video/mp4")
        self.send_header("ETag", tag)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        self.send_header("Cache-Control", "private, max-age=86400")
        self.end_headers()
        if self.command == "HEAD":
            return
        try:
            with open(path, "rb") as f:
                f.seek(start)
                left = end - start + 1
                while left > 0:
                    chunk = f.read(min(256 * 1024, left))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    left -= len(chunk)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_GET(self):
        url = urlsplit(self.path)
        path, query = url.path, parse_qs(url.query)
        if path in ("/", "/index.html"):
            with open(os.path.join(HERE, "review_page.html"), "rb") as f:  # re-read: edits show on reload
                return self.send(200, f.read(), "text/html; charset=utf-8")
        if path == "/favicon.ico":
            return self.send(204, b"")
        if path == "/admin" or path.startswith("/export/"):
            if not self.direct():
                return self.send(403, "Not available here.")
            if path == "/admin":
                return self.send(200, self.admin_page(), "text/html; charset=utf-8")
            check = path[len("/export/"):].removesuffix(".csv")
            if check not in CHECKS:
                return self.send(404, "not found")
            stamp = time.strftime("%Y-%m-%d_%H%M")
            return self.send(200, export_csv(check), "text/csv; charset=utf-8",
                             {"Content-Disposition": f'attachment; filename="{check}_review_{stamp}.csv"'})
        rev = self.reviewer(query)
        if not rev:
            return self.send(403, "This link is not valid. Please use the link you were sent.")
        if path.startswith("/img/"):
            return self.send_image(path[len("/img/"):], rev)
        if path.startswith("/video/"):
            return self.send_video(path[len("/video/"):], rev)
        if path == "/api/items":
            mine = checks_of(rev)
            checks = {c: {k: v for k, v in CHECKS[c].items() if k != "export"} for c in mine}
            # read now, not at the start: a file replaced while the form runs gets a new address on the next load
            versions = {rel: version(rel) for c in mine for rel in IMAGES[c] | VIDEOS[c]}
            return self.send_json({"checks": checks, "items": {c: ITEMS[c] for c in mine}, "reviewer": rev,
                                   "versions": versions})
        if path == "/api/answers":
            with lock:
                return self.send_json({c: load_answers(c, rev) for c in checks_of(rev)})
        self.send(404, "not found")

    do_HEAD = do_GET

    def do_POST(self):
        url = urlsplit(self.path)
        if url.path != "/api/answer":
            return self.send(404, "not found")
        rev = self.reviewer(parse_qs(url.query))
        if not rev:
            return self.send_json({"error": "link not valid"}, 403)
        try:
            n = int(self.headers.get("Content-Length") or 0)
            if n > 20000:
                return self.send_json({"error": "too long"}, 413)
            d = json.loads(self.rfile.read(n))
            check, item = str(d.get("check")), str(d.get("item"))
            if check not in checks_of(rev) or item not in IDS[check]:
                raise ValueError("item")
            fields = {}
            if check == "law":
                allowed = [a for a, _ in CHECKS["law"]["answers"]] + [""]
                questions = {c: allowed for c, _ in CONDITIONS[item]}
            elif check == "adjudication":
                it = ADJUDICATION[item]
                kind = CHECKS["adjudication"]["kinds"][it["kind"]]
                if it["kind"] == "law":
                    allowed = [a for a, _ in kind["answers"]] + [""]
                    questions = {c: allowed for c in it["asked"]}
                else:
                    questions = {q: [a for a, _ in kind["questions"][q]["answers"]] + [""] for q in it["asked"]}
            else:
                questions = {q: [a for a, _ in spec["answers"]] + [""]
                             for q, spec in CHECKS[check]["questions"].items()}
            for q, allowed in questions.items():
                if d.get(q) is not None:
                    if d[q] not in allowed:
                        raise ValueError(q)
                    fields[q] = d[q]
            if d.get("comment") is not None:
                fields["comment"] = str(d["comment"])[:MAX_COMMENT]
        except (ValueError, json.JSONDecodeError, AttributeError) as e:
            return self.send_json({"error": f"bad request: {e}"}, 400)
        self.send_json({"ok": True, "saved": save_answer(check, rev, item, fields)})

    def admin_page(self):
        parts = []
        for check, spec in CHECKS.items():
            revs = active(check)
            a = {r: load_answers(check, r) for r in revs}
            n = len(ITEMS[check])
            rows = ""
            for r in revs:
                done = sum(1 for i in ITEMS[check] if complete(check, a[r].get(i["id"], {}), i["id"]))
                last = max((v.get("time", "") for v in a[r].values()), default="-")
                rows += f"<tr><td>Reviewer {r}</td><td>{done} of {n}</td><td>{last}</td></tr>"
            pairs_text = []
            for x, left in enumerate(revs):
                for right in revs[x + 1:]:
                    if left not in ALWAYS or right not in ALWAYS:
                        if not (a[left] and a[right]):
                            continue
                    both = [i["id"] for i in ITEMS[check]
                            if all(complete(check, a[r].get(i["id"], {}), i["id"]) for r in (left, right))]
                    stats = []
                    if check == "law":
                        pairs = [(a[left][i][c], a[right][i][c]) for i in both for c, _ in CONDITIONS[i]
                                 if "unclear" not in (a[left][i][c], a[right][i][c])]
                        k, p = kappa(pairs)
                        stats.append(f"conditions: kappa {k:.2f}, agreement {p:.0%} (n {len(pairs)})"
                                     if pairs else "-")
                    for q in spec["questions"]:
                        given = ("", "unclear", None)
                        pairs = [(a[left][i][q], a[right][i][q]) for i in both
                                 if a[left][i].get(q) not in given and a[right][i].get(q) not in given]
                        k, p = kappa(pairs)
                        stats.append(f"{q}: kappa {k:.2f}, agreement {p:.0%} (n {len(pairs)})" if pairs else f"{q}: -")
                    pairs_text.append(f"<p>Reviewers {left} and {right}: both answered {len(both)} of {n}. "
                                      f"Without can't-tell answers: {'; '.join(stats)}.</p>")
            parts.append(f"<h2>{spec['title']} ({check})</h2><table><tr><th></th><th>answered</th>"
                         f"<th>last answer</th></tr>{rows}</table>{''.join(pairs_text)}"
                         f'<p><a href="/export/{check}.csv">Download the reviewers\' answers (CSV)</a></p>')
        return f"""<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Jaywalking review admin</title>
<style>body{{font:15px system-ui,sans-serif;max-width:720px;margin:24px auto;padding:0 16px}}
td,th{{padding:4px 12px 4px 0;text-align:left}}a{{color:#1d4ed8}}</style>
<h1>Jaywalking review: progress</h1>{''.join(parts)}
<p style="color:#666">Only on the direct address (TU/e network), not through the tunnel.
Do not show this page to a reviewer before both are done.</p>"""


if __name__ == "__main__":
    ThreadingHTTPServer.daemon_threads = True
    print(time.strftime("%F %T"), f"jaywalking review on {HOST}:{PORT}, {len(ITEMS['claims'])} claims, "
          f"{len(ITEMS['audit'])} audit windows, {len(ITEMS['law'])} law items, "
          f"{len(ITEMS.get('marking', []))} marking items, {len(ITEMS.get('rejected', []))} rejected items, "
          f"{len(ITEMS.get('adjudication', []))} adjudication items, "
          f"{len(set(TOKENS.values()) - {TEST})} reviewers, data {DATA}",
          flush=True)
    ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()
