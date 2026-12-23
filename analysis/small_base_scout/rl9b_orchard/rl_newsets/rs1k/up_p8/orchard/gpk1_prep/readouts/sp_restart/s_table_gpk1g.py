"""s_table_gpk1g.py OUT.json: the frozen T1pub scale s of gpk1g (coordinator 12-23, item 2).
s = s_table_imp1.json's value for the circuits it carries; for the circuits it leaves out, the table's own rule (imp1_prep/up2/
s_table_imp1.py: median positive first-feasible objective over the circuit's stored complete training episodes; first feasible
= first design in tree order whose stored result is feasible with an objective; header method pool_initial skipped; split
train only) over every stored complete training episode of the circuit. Flash continuations (imp1_prep/pool_flash and its
copy pool_trial: branches whose prefix is another episode's) are not episodes, as in the table's rule. A circuit with no
stored feasible episode is listed under fallback_d0: its s is FOM(d_0) of the window's own tree (pkval._T1's fallback)."""
import glob, json, os, statistics, sys
R9 = "/project/community/wxu2/dopt_b1_9b"
OUT = sys.argv[1]
base = json.load(open(f"{R9}/impl_gpk1f/configs/s_table_imp1.json"))
train = {json.loads(l)["problem_id"] for l in open(f"{R9}/lab27/t1c/data/train.jsonl") if l.strip()}
need = sorted(p for p in base["circuits_without"] if p in train)
dirs = [f"{R9}/lab27/t1c/pool2/episodes", *sorted(glob.glob(f"{R9}/imp1_prep/drc_src/*")), f"{R9}/imp1_prep/pool_rec/episodes",
        f"{R9}/imp1_prep/pool_drc_inc/episodes", f"{R9}/pkb1_work/pool_asm/episodes", f"{R9}/pkb1_work/pool_new/episodes",
        f"{R9}/cbd1_s1/starts/episodes"]
files = sorted({f for d in dirs for f in glob.glob(os.path.join(d, "*.jsonl")) + glob.glob(os.path.join(d, "*", "*.jsonl"))
                if os.path.basename(f).startswith(tuple(need))})
by, eps, seen = {p: [] for p in need}, [], set()
for f in files:
    with open(f, encoding="utf-8") as fh:
        h = json.loads(fh.readline())
        if h.get("type") != "header" or h.get("method") in ("pool_initial", "lab27_g27"):   # lab27_g27: flash continuations
            continue
        pid = h["problem"]["problem_id"]
        if pid not in by or h["problem"].get("split") != "train" or h.get("episode_id") in seen:
            continue
        seen.add(h.get("episode_id"))
        first = None
        for l in fh:
            r = json.loads(l)
            n = r.get("node") if r.get("type") in ("supplied", "decision") else None
            res = (n or {}).get("result") or {}
            if res.get("feasible") and res.get("objective") is not None:
                first = float(res["objective"]); break
    eps.append({"file": f, "problem_id": pid, "episode_id": h.get("episode_id"), "method": h.get("method"),
                "first_feasible_obj": first})
    if first is not None and first > 0.0:
        by[pid].append(first)
s = {str(k): float(v) for k, v in base["s"].items()}
added = {p: float(statistics.median(v)) for p, v in by.items() if v}
s.update(added)
rep = {"s": s, "added": added, "fallback_d0": sorted(p for p in need if not by[p]),
       "n_positive_first_feasible": {p: len(v) for p, v in by.items()}, "values": by,
       "rule": "s_table_imp1.json; circuits it leaves out: the same rule over every stored complete training episode "
               "(coordinator 12-23 item 2); fallback_d0: pkval FOM(d_0) of the window's own tree",
       "base": f"{R9}/impl_gpk1f/configs/s_table_imp1.json", "sources": dirs, "episodes": eps}
with open(OUT + ".tmp", "w", encoding="utf-8", newline="\n") as fo:
    json.dump(rep, fo, indent=1)
os.replace(OUT + ".tmp", OUT)
for p in need:
    print(p, "episodes", sum(1 for e in eps if e["problem_id"] == p), "feasible", by[p], "s", added.get(p, "fallback FOM(d0)"))
print("s", s)
