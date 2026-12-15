"""Reopen items of the review form for one reviewer.

The reviewer's saved answers to the given items are taken out of the answers file, so that the form shows those
items as unanswered again: meant for an item that was answered from the still pictures and has since got its video.
Nothing is lost: the whole answers file is copied to the backup folder first, the entries taken out are written
next to that copy, and the form's log gets one line per item. No answer is printed, only item ids and counts.

Run it on the form's host while the form is stopped: the form rewrites the whole answers file at every save, so a
save at the same moment could undo the removal or be lost. The script refuses to write if the answers file changed
while it worked.

    python3 reopen_items.py DATA claims 1 --items c010 c011 --backup FOLDER
    python3 reopen_items.py DATA claims 1 --items-file ids.txt --only-with-video --backup FOLDER --dry-run

DATA is the form's data folder (answers_<check>_reviewer_<n>.json, answers_log.jsonl, <check>/clips/). With
--only-with-video an item is reopened only if its video is there now (DATA/<check>/clips/<item>.mp4); the others
keep their answers. Standard library only.
"""

import argparse
import json
import os
import shutil
import stat
import sys
import time


def reopen(data, check, reviewer, items, backup, only_with_video=False, dry_run=False, reason="video added"):
    """Take the entries of `items` out of the reviewer's answers file. Returns the lists of item ids
    {"reopened", "not_saved", "no_video"} and the counts {"before", "after"}; with dry_run nothing is written."""
    path = os.path.join(data, f"answers_{check}_reviewer_{reviewer}.json")
    before = os.stat(path)
    with open(path, encoding="utf-8") as handle:
        answers = json.load(handle)
    wanted = list(dict.fromkeys(items))
    not_saved = [i for i in wanted if i not in answers]
    no_video = [i for i in wanted if i in answers and only_with_video
                and not os.path.isfile(os.path.join(data, check, "clips", f"{i}.mp4"))]
    reopened = [i for i in wanted if i in answers and i not in no_video]
    result = {"reopened": reopened, "not_saved": not_saved, "no_video": no_video,
              "before": len(answers), "after": len(answers) - len(reopened)}
    if dry_run or not reopened:
        return result

    stamp = time.strftime("%Y-%m-%d_%H%M%S")
    os.makedirs(backup, exist_ok=True)
    name = os.path.basename(path)
    shutil.copy2(path, os.path.join(backup, f"{name}.before_reopen_{stamp}"))
    taken = os.path.join(backup, f"reopened_{check}_reviewer_{reviewer}_{stamp}.json")
    with open(os.open(taken, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="utf-8") as handle:
        json.dump({i: answers[i] for i in reopened}, handle, indent=1, ensure_ascii=False)

    kept = {i: entry for i, entry in answers.items() if i not in set(reopened)}
    tmp = path + ".reopen.tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(kept, handle, indent=1, ensure_ascii=False)
    os.chmod(tmp, stat.S_IMODE(before.st_mode))
    now = os.stat(path)
    if (now.st_mtime_ns, now.st_size) != (before.st_mtime_ns, before.st_size):
        os.remove(tmp)
        raise RuntimeError(f"{name} changed while this ran (an answer was saved): nothing was taken out")
    os.replace(tmp, path)

    with open(os.path.join(data, "answers_log.jsonl"), "a", encoding="utf-8") as handle:
        for i in reopened:
            handle.write(json.dumps({"check": check, "reviewer": reviewer, "item": i, "removed": True,
                                     "reason": reason, "time": time.strftime("%Y-%m-%d %H:%M:%S")},
                                    ensure_ascii=False) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data", help="the form's data folder")
    parser.add_argument("check", help="claims, audit, law or marking")
    parser.add_argument("reviewer", help="1, 2 or 3")
    parser.add_argument("--items", nargs="*", default=[], help="item ids")
    parser.add_argument("--items-file", help="a file with one item id per line")
    parser.add_argument("--only-with-video", action="store_true", help="reopen an item only if its video is there")
    parser.add_argument("--backup", required=True, help="folder for the copy of the answers file and the entries")
    parser.add_argument("--reason", default="video added", help="written into the form's log")
    parser.add_argument("--dry-run", action="store_true", help="say what would be reopened, write nothing")
    args = parser.parse_args()
    items = list(args.items)
    if args.items_file:
        with open(args.items_file, encoding="utf-8") as handle:
            items += [line.strip() for line in handle if line.strip()]
    if not items:
        sys.exit("no item given")
    result = reopen(os.path.expanduser(args.data), args.check, args.reviewer, items, os.path.expanduser(args.backup),
                    only_with_video=args.only_with_video, dry_run=args.dry_run, reason=args.reason)
    print(f"{'would reopen' if args.dry_run else 'reopened'} {len(result['reopened'])} of {len(set(items))} items "
          f"for reviewer {args.reviewer} in {args.check}: {' '.join(result['reopened'])}")
    print(f"no saved answer: {len(result['not_saved'])}; saved but still without video, left as they are: "
          f"{len(result['no_video'])} {' '.join(result['no_video'])}")
    print(f"saved answers before {result['before']}, after {result['after']}")


if __name__ == "__main__":
    main()
