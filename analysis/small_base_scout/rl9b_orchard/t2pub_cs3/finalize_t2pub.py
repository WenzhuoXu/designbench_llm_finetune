"""Makes each finished episode's checkpoint its final log. The client writes the checkpoint after every decision with
the same writer as the final log (Episode.write, score None); its save failed only at scoring (no better witness).
Check before the rename: the episode is finished (calls_used = B or stopped), and a rebuild through the client's resume
path (Episode.from_log(resolve=False) + cli._save, which in this copy stores score None) differs from the checkpoint
only in timing fields (header created, decision wall_s, outcome solve_wall_s, footer wall_s), which a rebuild resets.
The checkpoint's bytes are kept (original timings); no solver call, no model call.
  python finalize_t2pub.py EPISODE_DIR"""
import glob
import json
import os
import re
import sys

from dopt.cli import _save
from dopt.episode import Episode
from dopt.families import make_env
from dopt.replay import read_log

TIMING = {"created", "wall_s", "solve_wall_s"}


def strip(o):
    if isinstance(o, dict):
        return {k: strip(v) for k, v in o.items() if k not in TIMING}
    if isinstance(o, list):
        return [strip(v) for v in o]
    return o


ep_dir = sys.argv[1]
done = bad = 0
for part in sorted(glob.glob(os.path.join(ep_dir, "*.jsonl.partial"))):
    path = part[: -len(".partial")]
    raw = [json.loads(l) for l in open(part)]
    foot = raw[-1] if raw[-1].get("type") == "footer" else None
    if not foot or not (foot.get("stopped") or foot["ledger"]["calls_used"] >= foot["ledger"]["budget_B"]):
        print("SKIP (not finished)", os.path.basename(part)); bad += 1; continue
    ep, mism = Episode.from_log(read_log(part)[0], make_env(raw[0]["family"]), resolve=False)
    if mism:
        print("SKIP (mismatch on reload)", os.path.basename(part), mism[:2]); bad += 1; continue
    _save(ep, path + ".rebuilt")
    new = [json.loads(l) for l in open(path + ".rebuilt")]
    os.remove(path + ".rebuilt")
    if strip(raw) != strip(new):
        print("DIFF beyond timing", os.path.basename(path)); bad += 1; continue
    os.replace(part, path); done += 1
print(f"final logs {done}, not finalized {bad}")
sys.exit(1 if bad else 0)
