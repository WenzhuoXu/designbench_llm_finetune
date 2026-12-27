"""c1.py: corpus shares; T1-type rows by corpus, source, phase; repeats; presentation."""
import collections, glob, json, statistics as S
X = "/project/community/wxu2/dopt_b1_9b/cs4_cause/x"
def rd(n):
    for p in sorted(glob.glob(f"{X}/{n}.*")):
        for l in open(p): yield json.loads(l)
med = lambda v: S.median(v) if v else None
for n in ("cs3", "s8", "cs4"):
    A = collections.defaultdict(list)
    ex = None
    for r in rd(n):
        t = str(r.get("teacher_model"))
        w = r.get("writer") or ("flash" if "lash" in t else "27b" if "27" in t else t)
        src = (r.get("source_file") or r.get("source") or "")
        A[(r["fam"], w, str(src)[:22], str(r.get("phase")))].append((r["h"], r["nc"], r["sup"], r["np"], r.get("think_tokens"), r["nmsg"], r["problem_id"], r.get("j"), r.get("call")))
        if ex is None and r["fam"] in ("T1pub",):
            ex = {k: (v if not isinstance(v, (list, dict)) else "..") for k, v in r.items()}
    tot = sum(len(v) for v in A.values()); ts = sum(x[2] or 0 for v in A.values() for x in v)
    print("=====", n, tot, "rows; supervised tokens", ts); print("example keys", json.dumps(ex)[:900])
    for k, v in sorted(A.items()):
        u = len({x[0] for x in v})
        print(k, "rows", len(v), "unique", u, "| row share %.3f tok share %.3f" % (len(v) / tot, sum(x[2] or 0 for x in v) / max(ts, 1)), "| problems", len({x[6] for x in v}), "| med compl", med([x[1] for x in v if x[1]]), "think", med([x[4] for x in v if x[4]]), "prompt", med([x[3] for x in v if x[3]]), "nmsg", med([x[5] for x in v]), "call", med([x[8] for x in v if x[8] is not None]))
