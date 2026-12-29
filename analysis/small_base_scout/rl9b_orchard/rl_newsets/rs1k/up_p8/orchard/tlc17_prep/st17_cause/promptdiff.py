"""Item 6: stored request against the prompt rebuilt from the state, with the loop of dopt/replay.py verify().
A: every decision, readings taken from the log (resolve=False), all episodes of the three lines.
B: solves run live (resolve=True), one episode per circuit and line, up to the first differing decision: the differing lines."""
import collections, difflib, glob, json, os, sys
from concurrent.futures import ProcessPoolExecutor
from dopt.replay import read_log
from dopt.context import build_messages, context_record
from dopt.episode import Episode
from dopt.families import make_env
R9 = "/project/community/wxu2/dopt_b1_9b/"
DIRS = {"tlc17b": R9 + "tlc17b_eval/meas/runs/sft/episodes_T1pub/tlc17b_qwen35_9b_g112", "fcr1g17": R9 + "tlc17b_refs/T1pub/fcr1g17", "cs3": R9 + "tlc17b_refs/T1pub/cs3"}
def walk(path, resolve, stop):
    recs = read_log(path)[0]; h = recs[0]; env = make_env(h["family"])
    ep, mism = Episode.from_log(recs, env, upto=0, resolve=resolve, archive=None)
    bad, out, n = [], None, 0
    for r in (x for x in recs if x["type"] == "decision"):
        o = r["outcome"]
        if r.get("reply") is not None and (r.get("context") or {}).get("hash"):
            n += 1
            reb = build_messages(ep, r["context"].get("k_used"))
            if context_record(reb)["hash"] != r["context"]["hash"]:
                bad.append(r["t"])
                if out is None:
                    st = r["context"]["messages"]; out = {"t": r["t"], "n_msgs": [len(st), len(reb)], "blocks": []}
                    for i, (a, b) in enumerate(zip(st, reb)):
                        if a != b:
                            A, B = a["content"].split("\n"), b["content"].split("\n")
                            d = [x for x in difflib.unified_diff(A, B, "stored", "rebuilt", lineterm="", n=0)]
                            heads = [x for x in A if x[:5] in ("CALL ", "CURRE", "INCUM", "NO CA", "SUPPL", "BUDGE")]
                            out["blocks"].append({"msg": i, "role": a["role"], "stored_lines": len(A), "diff": d, "heads": [x[:120] for x in heads]})
                if stop: break
        ep.step_reply(r["reply"], context=r.get("context"), actor=r.get("actor"), _oracle=None if resolve else {"kind": o["kind"], "node": r["node"]})
    return {"path": path, "n": n, "bad": bad, "first": out, "mism": len(mism)}
def job(a):
    try: return walk(*a)
    except Exception as e: return {"path": a[0], "error": repr(e)[:300]}
if __name__ == "__main__":
    nw = int(sys.argv[1]); res = {"A": {}, "B": {}}
    with ProcessPoolExecutor(nw) as ex:
        for line, d in DIRS.items():
            fs = sorted(glob.glob(d + "/*.jsonl")); rs = list(ex.map(job, [(f, False, False) for f in fs]))
            er = [r for r in rs if "error" in r]; ok = [r for r in rs if "error" not in r]
            print("A", line, "episodes", len(fs), "errors", len(er), er[:1], "decisions", sum(r["n"] for r in ok), "episodes without difference", sum(not r["bad"] for r in ok), "differing decisions", sum(len(r["bad"]) for r in ok), flush=True)
            res["A"][line] = [{k: r.get(k) for k in ("path", "n", "bad", "error")} for r in rs]
            for r in [r for r in ok if r["bad"]][:2]: print("   ", os.path.basename(r["path"]), r["bad"][:8], json.dumps(r["first"])[:1500])
        js = [(d + "/T1pub_%s__s1.jsonl" % c, True, True) for d in DIRS.values() for c in ("Fan_SMC", "Peng_ACBC", "Peng_IAC", "Sau_CFCC")]
        for r in ex.map(job, js):
            print("B", r["path"].split("/")[-2], os.path.basename(r["path"]), json.dumps({k: r.get(k) for k in ("n", "bad", "error", "mism")}))
            f = r.get("first")
            if f:
                print("   t", f["t"], "messages", f["n_msgs"], "differing messages", [(b["msg"], b["role"]) for b in f["blocks"]])
                for b in f["blocks"]:
                    print("   msg", b["msg"], "heads", b["heads"]); print("\n".join("      " + x[:260] for x in b["diff"][:14]), "\n      (%d diff lines)" % len(b["diff"]), flush=True)
            res["B"][r["path"]] = r
    json.dump(res, open(R9 + "st17_cause/promptdiff.json", "w"))
