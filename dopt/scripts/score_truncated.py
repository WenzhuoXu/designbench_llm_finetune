"""Write episode_score into the footer of each truncated episode (12-04 Flash 9B set: the .partial logs the
OpenRouter credit cut mid-run carry footer score null, which replay verification reports as an episode-level
mismatch and the rows builder would skip).

  python dopt/scripts/score_truncated.py DIR      (DIR holds <episode>.jsonl files)
"""
import glob, json, os, sys
sys.path.insert(0, "/trace/home/wxu2/dopt/repo/harness")
from dopt.replay import read_log
from dopt.score import episode_score
n = 0
for path in sorted(glob.glob(sys.argv[1] + "/*.jsonl")):
    recs = read_log(path)[0]
    assert recs[-1]["type"] == "footer" and not recs[-1].get("failed"), path
    recs[-1]["score"] = episode_score(recs)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, path)
    n += 1
print(json.dumps({"scored": n}))
