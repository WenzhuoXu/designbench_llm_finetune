"""Episodes the run's spend cap or key stop ended mid-way (footer failed 'cost cap ...' / 'key usage ...', a .partial
beside it) become truncated episodes: the .partial log (complete up to its last decision) replaces the failed file,
with episode_score in its footer, so the rows builder keeps their decisions. Other failures are left alone.

  python dopt/scripts/cap_truncate.py DIR LIST_OUT     (DIR holds <episode>.jsonl and .jsonl.partial files)
"""
import glob, json, os, sys
sys.path.insert(0, "/trace/home/wxu2/dopt/repo/harness")
from dopt.replay import read_log
from dopt.score import episode_score

done, left = [], []
for path in sorted(glob.glob(sys.argv[1] + "/*.jsonl")):
    with open(path, "rb") as f:
        f.seek(max(0, os.path.getsize(path) - 65536))
        foot = json.loads(f.read().decode(errors="replace").strip().splitlines()[-1])
    why = foot.get("failed") or ""
    if not why:
        continue
    part = path + ".partial"
    if not (why.startswith("cost cap") or why.startswith("key usage")) or not os.path.exists(part):
        left.append((os.path.basename(path), why[:120]))
        continue
    recs = read_log(part)[0]
    if not any(r["type"] == "decision" for r in recs):
        left.append((os.path.basename(path), "no decision before the cap"))
        continue
    assert recs[-1]["type"] == "footer" and not recs[-1].get("failed"), part
    recs[-1]["score"] = episode_score(recs)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, path)
    os.remove(part)
    done.append((os.path.basename(path), sum(r["type"] == "decision" for r in recs), why[:80]))
with open(sys.argv[2], "w") as f:
    for d in done:
        f.write("\t".join(map(str, d)) + "\n")
print(json.dumps({"truncated_at_cap": len(done), "failed_left": left[:20], "n_failed_left": len(left)}))
