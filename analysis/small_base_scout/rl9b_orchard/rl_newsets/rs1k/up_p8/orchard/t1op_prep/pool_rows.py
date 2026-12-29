#!/usr/bin/env python3
"""Read-only: the T1pub rows of pool_pkb1 whose prompts would have to be rebuilt for the t1op interface: entries, logs,
and the distinct evaluated designs the prompts print in full (each needs one solve; design 0 is already done)."""
import collections, json, os, sys
sys.dont_write_bytecode = True
R9 = "/project/community/wxu2/dopt_b1_9b"
sys.path.insert(0, R9 + "/harness_rs1")
os.environ["DOPT_AGFEAS"] = R9 + "/lab27/t1c/stack/agfeas"
from dopt.context import cfg_of
from dopt.episode import Episode
from dopt.families import make_env
E = [json.loads(l) for l in open(R9 + "/pool_pkb1/pool.jsonl") if '"T1pub"' in l]
by = collections.defaultdict(list)
for e in E:
    by[e["log"]].append(e)
cnt, full, evald, oldname = collections.Counter(), collections.defaultdict(set), collections.defaultdict(set), collections.Counter()
rowsize = 0
for log, es in by.items():
    L = [json.loads(l) for l in open(R9 + "/pool_pkb1/" + log)]
    H = L[0]
    rd = [r for r in L if r.get("type") not in ("header", "footer", "supplied")]
    dec = [r for r in rd if "outcome" in r]
    for e in es:
        ph = "initial" if e["source"] == "initial" else e["phase"]
        c = e["problem_id"][6:]
        cnt[(ph, "entries")] += 1
        cnt[(ph, "log", log)] = 1
        dd = dec[:int(e["upto"])]
        if len(dd) != int(e["upto"]):
            cnt["short"] += 1
        turns = [r for r in dd if r.get("reply") is not None and r["outcome"]["kind"] != "stop"]
        show = [r for r in turns[-3:]]
        nodes = {}
        for r in dd:
            o = r["outcome"]
            if o["kind"] in ("solve", "divergence", "archive"):
                nodes[o["node"]] = r
                evald[ph].add((log, o["node"]))
        for r in show:
            o = r["outcome"]
            if o["kind"] in ("solve", "divergence", "archive"):
                full[ph].add((log, o["node"]))
        best = None
        for n, r in nodes.items():
            res = r["outcome"].get("result") or (r.get("node") or {}).get("result") or {}
            if res.get("feasible") and res.get("objective") is not None and (best is None or res["objective"] > best[0]):
                best = (res["objective"], n)
        if best:
            full[ph].add((log, best[1]))
        if c in ("HoiLee_AFFC", "Leung_DFCFC1") and any("BIASCM_NMOS" in str(r["outcome"].get("action_text")) for r in dd):
            oldname[(ph, c)] += 1
        if c in ("HoiLee_AFFC", "Leung_DFCFC1"):
            cnt[(ph, "entries of the 2 renamed circuits")] += 1
print("record keys", sorted(dec[0].keys()) if dec else None, "| outcome keys", sorted(dec[0]["outcome"].keys()) if dec else None)
for ph in ("initial", "repair", "improve"):
    print(ph, "entries", cnt[(ph, "entries")], "logs", sum(1 for k in cnt if isinstance(k, tuple) and len(k) == 3 and k[0] == ph),
          "designs printed in full", len(full[ph]), "designs evaluated in the prefixes", len(evald[ph]),
          "entries of HoiLee_AFFC / Leung_DFCFC1", cnt[(ph, "entries of the 2 renamed circuits")],
          "with an action on BIASCM_NMOS", {k[1]: v for k, v in oldname.items() if k[0] == ph})
print("prefixes shorter than upto:", cnt["short"], "| all distinct designs printed in full", len(set().union(*full.values())))
