"""CPU rehearsal of chain_env.py's operations with the 27B's own replies as candidates (stored data only; no output kept)."""
import json, os, subprocess, sys, time
R9 = "/project/community/wxu2/dopt_b1_9b"
C = f"{R9}/gpk1_bcode5"
O = sys.argv[1]
ch = [json.loads(l) for l in open(f"{R9}/gpk1_build/chain1/x/chains.jsonl")]
sel = [next(c for c in ch if c["L"] == L) for L in (1, 2, 3, 4)] + ch[40:300:26]
P0 = {}
for l in open(f"{R9}/gpk1_build/bridge4/render.jsonl"):
    r = json.loads(l)
    P0[r["prefix_id"]] = r.get("P")
p = subprocess.Popen(["bash", f"{C}/chain_helper.sh"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1,
                     env=dict(os.environ, CHAIN_WORKERS="6"))
def call(op, jobs):
    t = time.time()
    p.stdin.write(json.dumps({"op": op, "jobs": jobs}) + "\n"); p.stdin.flush()
    r = json.loads(p.stdout.readline())
    print(op, len(jobs), f"{time.time() - t:.1f} s", [x["error"][-300:] for x in r if isinstance(x, dict) and "error" in x][:2], flush=True)
    return r
tg = call("target", [{"log": c["log"], "upto": c["upto"], "steps": c["steps"]} for c in sel])
st = call("start", [{"log": c["log"], "upto": c["upto"]} for c in sel])
S = []
for c, s in zip(sel, st):
    print(c["prefix_id"], "L", c["L"], {k: s[k] for k in ("n0", "inc0", "calls", "remaining")}, "sv", s["sv"], c["sv"], "remaining", c["remaining"])
    S.append({"log": c["log"], "upto": c["upto"], "j": 0, "id_map": {}, "n0": s["n0"], "inc0": s["inc0"], "sv": c["sv"], "last": None})
os.makedirs(O, exist_ok=True)
for rnd in range(4):
    idx = [i for i, x in enumerate(S) if x and x["j"] < sel[i]["L"]]
    if not idx:
        break
    pr = call("prompt", [{"chain": {k: sel[i][k] for k in ("L", "steps")}, "st": S[i]} for i in idx])
    jobs = []
    for i, q in zip(idx, pr):
        c, s = sel[i], sel[i]["steps"][q["j"]]
        if rnd == 0:
            print(c["prefix_id"], "P equals the stored bridge prompt:", q["P"] == P0[c["prefix_id"]])
        if rnd: print(c["prefix_id"], "j", q["j"], "parent", s["parent"], "|", s["action_text"][:120], "| hint:", q["hint"].strip()[:200], flush=True)
        d = [json.loads(l) for l in open(c["branch_log"])]
        ans = next(r["reply"]["answer"] for r in d if r.get("type") == "decision" and (r.get("node") or {}).get("id") == s["id"])
        par = S[i]["id_map"].get(str(s["parent"]), s["parent"])
        ans = ans.rsplit("PARENT:", 1)[0] + f"PARENT: #{par}"
        jobs.append({"st": S[i], "st_dir": O, "cands": [{"tid": f"r{i}.{rnd}", "z": "x", "answer": ans, "action": s["action_text"], "parent": par, "z_len": 1, "y_len": 9}]})
    for i, e in zip(idx, call("step", jobs)):
        v = e[f"r{i}.{rnd}"] if "error" not in e else {"refusal": e["error"][-300:]}
        c = sel[i]
        if v["refusal"]:
            print("  ", c["prefix_id"], "refusal", v["refusal"]); S[i] = None; continue
        q = pr[idx.index(i)]
        t = tg[i][q["j"]]
        print("  ", c["prefix_id"], "class equal", v["class"] == t["class"], "sig", v["sig"] == t["sig"], "places", v["places"] == t["places"], "C0", v["in_C0"],
              "feasible", v["feasible"], "own", v["own_value"], "R", v["R"], "R_T", c["R_T"], "G", v["G"], "D", v["D"], v["werr"], "upto", v["upto"], "rem", v["remaining"])
        b = S[i]
        S[i] = {**b, "log": v["log"], "upto": v["upto"], "j": q["j"] + 1, "id_map": {**q["id_map"], str(c["steps"][q["j"]]["id"]): v["node"]}, "prev": (b["log"], b["upto"])}
su = [i for i, x in enumerate(S) if x and sel[i]["L"] > 1]
for i, r in zip(su, call("suffix", [{"log_start": S[i]["prev"][0], "upto_start": S[i]["prev"][1], "log_end": S[i]["log"], "upto_end": S[i]["upto"]} for i in su])):
    print("suffix", sel[i]["prefix_id"], r)
