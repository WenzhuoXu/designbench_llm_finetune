"""s15_inv_teacher.py PROBLEMS.json OUT.json NAME=GLOB ... : stage 15 inventory item 4, stored Flash-teacher episodes (stdlib).
Assistant turns = the episode's own decisions with a reply (after branch.at_decision for a continuation).
Chain turns = own decisions whose design is an ancestor (PARENT pointers, the design itself included) of the first raw-feasible
design (when no supplied / prefix design is feasible) or of a design that raised the raw incumbent.
PROBLEMS.json = problem ids per family of the current training pools (pool_pkb1, pool_exr1)."""
import collections
import glob
import json
import sys

P = json.load(open(sys.argv[1]))
CUR = collections.defaultdict(set)
for k, v in P.items():
    CUR[k.split("|")[1]] |= set(v)
T = collections.defaultdict(collections.Counter)
PR = collections.defaultdict(set)
for spec in sys.argv[3:]:
    name, g = spec.split("=", 1)
    for f in sorted(glob.glob(g)):
        nodes, own, ff, better, inc, sp, at, pid, model = {}, {}, None, [], None, None, 0, None, None
        turns = closed = rep = 0
        mx = False
        for l in open(f, encoding="utf-8"):
            if not l.strip():
                continue
            r = json.loads(l)
            if r["type"] == "header":
                pid, sp, at = r["problem_id"], r.get("split"), int((r.get("branch") or {}).get("at_decision") or 0)
                model = str((r.get("actor") or {}).get("actor_id"))
                mx = "maxim" in json.dumps(r["problem"].get("objective") or "").lower() or pid.startswith(("T1", "T2"))
                d = r["problem"].get("direction") or (r["problem"].get("objective") or {}).get("sense") if isinstance(
                    r["problem"].get("objective"), dict) else r["problem"].get("direction")
                if d:
                    mx = str(d).lower().startswith("max")
            n = r.get("node") if r["type"] in ("supplied", "decision") else None
            mine = r["type"] == "decision" and r["t"] >= at
            if mine and r.get("reply"):
                turns += 1
                rep += ff is None and inc is None
                closed += r["reply"].get("think_end") == "closed"
            if not n or n["id"] in nodes:
                continue
            nodes[n["id"]] = n.get("parent")
            if mine:
                own[n["id"]] = inc is None                  # repair-phase turn
            o = n["result"].get("objective")
            if n["result"].get("feasible") and o is not None:
                if inc is None or (o > inc if mx else o < inc):
                    if mine:
                        better.append(n["id"])
                    inc = o
        fam = pid.split("_")[0]
        cur = pid in CUR.get(fam, ())
        k = (name, fam, "current" if cur else "not in the current pools", sp)
        c = T[k]
        PR[k].add(pid)
        ch = set()
        for d in better:
            while d is not None and d in own:
                ch.add(d)
                d = nodes[d]
        c["episodes"] += 1
        c["turns"] += turns
        c["turns_repair"] += rep
        c["closed"] += closed
        c["chain"] += len(ch)
        c["chain_repair"] += sum(own[i] for i in ch)
        c["raise"] += len(better)
        c["episodes_with_chain"] += bool(ch)
        c["model:" + model[:60]] += 1
        c["dir:" + ("max" if mx else "min")] += 1
out = [dict(set=k[0], family=k[1], pool=k[2], split=k[3], problems=len(PR[k]), **v) for k, v in sorted(T.items(), key=str)]
json.dump(out, open(sys.argv[2], "w"), indent=1)
for o in out:
    print(json.dumps(o))
