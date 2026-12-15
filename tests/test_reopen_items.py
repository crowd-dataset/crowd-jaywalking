"""Tests for taking a reviewer's saved answers out of the review form (made-up answers only)."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from scripts.review import reopen_items
from scripts.review.reopen_items import reopen

SCRIPT = Path(reopen_items.__file__)


def make_form(root: Path) -> dict:
    """A form's data folder with five made-up answers of reviewer 1; x2 and x4 have a video."""
    answers = {f"x{k}": {"q1": "yes", "q2": "no", "comment": f"note {k}", "time": "2026-01-01 10:00:00"}
               for k in range(1, 6)}
    path = root / "answers_claims_reviewer_1.json"
    path.write_text(json.dumps(answers, indent=1), encoding="utf-8")
    os.chmod(path, 0o664)
    (root / "answers_log.jsonl").write_text('{"check": "claims", "reviewer": "1", "item": "x1"}\n', encoding="utf-8")
    (root / "claims" / "clips").mkdir(parents=True)
    for item in ("x2", "x4"):
        (root / "claims" / "clips" / f"{item}.mp4").write_bytes(b"video")
    return answers


class ReopenItems(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.root = Path(self.folder.name) / "data"
        self.root.mkdir()
        self.backup = Path(self.folder.name) / "backup"
        self.answers = make_form(self.root)
        self.path = self.root / "answers_claims_reviewer_1.json"

    def tearDown(self):
        self.folder.cleanup()

    def saved(self):
        return json.loads(self.path.read_text(encoding="utf-8"))

    def test_entries_are_taken_out_and_kept_in_the_backup(self):
        result = reopen(str(self.root), "claims", "1", ["x2", "x4", "x9", "x2"], str(self.backup))
        self.assertEqual(result["reopened"], ["x2", "x4"])
        self.assertEqual(result["not_saved"], ["x9"])
        self.assertEqual((result["before"], result["after"]), (5, 3))
        self.assertEqual(self.saved(), {k: v for k, v in self.answers.items() if k not in ("x2", "x4")})
        self.assertEqual(oct(self.path.stat().st_mode & 0o777), oct(0o664))
        copies = sorted(self.backup.glob("answers_claims_reviewer_1.json.before_reopen_*"))
        taken = sorted(self.backup.glob("reopened_claims_reviewer_1_*.json"))
        self.assertEqual((len(copies), len(taken)), (1, 1))
        self.assertEqual(json.loads(copies[0].read_text(encoding="utf-8")), self.answers)
        self.assertEqual(json.loads(taken[0].read_text(encoding="utf-8")),
                         {"x2": self.answers["x2"], "x4": self.answers["x4"]})
        self.assertEqual(oct(taken[0].stat().st_mode & 0o777), oct(0o600))
        log = [json.loads(line) for line in (self.root / "answers_log.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(log), 3)
        self.assertEqual([(e["item"], e["removed"], e["reviewer"], e["check"]) for e in log[1:]],
                         [("x2", True, "1", "claims"), ("x4", True, "1", "claims")])
        self.assertNotIn("q1", log[1])

    def test_only_with_video_leaves_items_without_video(self):
        result = reopen(str(self.root), "claims", "1", ["x1", "x2", "x3", "x4"], str(self.backup),
                        only_with_video=True)
        self.assertEqual(result["reopened"], ["x2", "x4"])
        self.assertEqual(result["no_video"], ["x1", "x3"])
        self.assertEqual(sorted(self.saved()), ["x1", "x3", "x5"])

    def test_dry_run_and_nothing_to_do_write_nothing(self):
        before = self.path.read_bytes()
        log = (self.root / "answers_log.jsonl").read_bytes()
        result = reopen(str(self.root), "claims", "1", ["x2"], str(self.backup), dry_run=True)
        self.assertEqual((result["reopened"], result["after"]), (["x2"], 4))
        result = reopen(str(self.root), "claims", "1", ["x9"], str(self.backup))
        self.assertEqual((result["reopened"], result["after"]), ([], 5))
        self.assertEqual(self.path.read_bytes(), before)
        self.assertEqual((self.root / "answers_log.jsonl").read_bytes(), log)
        self.assertFalse(self.backup.exists())

    def test_a_save_in_between_stops_the_removal(self):
        real = os.chmod

        def save_in_between(target, mode, **options):  # an answer is saved after the file was read
            real(target, mode, **options)
            if str(target).endswith(".reopen.tmp"):
                changed = dict(self.answers, x6={"q1": "no", "q2": "", "comment": "", "time": "2026-01-01 10:05:00"})
                self.path.write_text(json.dumps(changed, indent=1), encoding="utf-8")

        reopen_items.os.chmod = save_in_between
        try:
            with self.assertRaises(RuntimeError):
                reopen(str(self.root), "claims", "1", ["x2"], str(self.backup))
        finally:
            reopen_items.os.chmod = real
        self.assertEqual(sorted(self.saved()), ["x1", "x2", "x3", "x4", "x5", "x6"])
        self.assertFalse((self.root / "answers_claims_reviewer_1.json.reopen.tmp").exists())
        self.assertEqual(len((self.root / "answers_log.jsonl").read_text(encoding="utf-8").splitlines()), 1)

    def test_command_line_prints_no_answer(self):
        ids = Path(self.folder.name) / "ids.txt"
        ids.write_text("x1\nx2\n\nx4\n", encoding="utf-8")
        run = subprocess.run([sys.executable, str(SCRIPT), str(self.root), "claims", "1", "--items-file", str(ids),
                              "--only-with-video", "--backup", str(self.backup)],
                             capture_output=True, text=True, check=True)
        self.assertIn("reopened 2 of 3 items for reviewer 1 in claims: x2 x4", run.stdout)
        self.assertIn("left as they are: 1 x1", run.stdout)
        self.assertIn("saved answers before 5, after 3", run.stdout)
        self.assertNotIn("note", run.stdout)
        self.assertEqual(sorted(self.saved()), ["x1", "x3", "x5"])


if __name__ == "__main__":
    unittest.main()
