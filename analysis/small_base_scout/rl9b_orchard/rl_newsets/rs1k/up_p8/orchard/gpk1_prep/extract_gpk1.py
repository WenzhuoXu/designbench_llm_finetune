"""gpk1 extraction (STAGE14_GEMINI.md 3.2 A with the coordinator gate, amendment 5): the admitted 27B turns of every stored
27B tree (cbd1 Stream 1, Stream 2, the sgo1 collection s13; Orchard and drc copies), T4 and T1pub, train split.

Admission is sgo1's rule unchanged (sgo1_prep/build_sgo_pools.py, imported: R_T > 0 and D_T = 0 on the cell window H_f of
the best clean branch). Added here, per admitted state:
  a_star   the 27B's first decision on the winning branch in the harness_rs1 answer form, its action and parent only:
           "ACTION: {action_text}\nPARENT: #{parent}" (the 27B's rationale and think text are not kept)
  verb     the primary verb (first verb of the action; BUNDLE kept as BUNDLE, its first element's verb in verb_first)
  n_params the number of distinct (verb, target) pairs the action sets
  t1_gate  T1pub|improve only (3.2 A item 1): the action changes an integer multiplier (SET_M) or >= 2 distinct parameters
Entries keep every field of the sgo1 pool entry. Output: OUT/turns.jsonl, OUT/turns_report.json (counts per cell and
problem, per source, the T1pub|improve gate), beside build_sgo_pools' own OUT/pool.jsonl and pool_report.json.
usage (as run_pools.sh): python extract_gpk1.py --roots DIR [DIR ...] --out DIR [--workers N] [--path-map OLD=NEW ...]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_sgo_pools as BSP                                   # noqa: E402  sgo1's admission rule, unchanged

CALL = re.compile(r"\b([A-Z][A-Z0-9_]{2,})\(([^()]*)\)")


def _remap(s, pm):
    for a, b in pm:
        if isinstance(s, str) and s.startswith(a):
            return b + s[len(a):]
    return s


def _action_info(action_text: str):
    t = (action_text or "").strip()
    calls = CALL.findall(t)
    pairs = {(v, (a.split(",")[0].strip() if a else "")) for v, a in calls}
    verb = "BUNDLE" if t.startswith("BUNDLE") else (calls[0][0] if calls else None)
    first = calls[0][0] if calls else None
    return verb, first, len(pairs), any(v == "SET_M" for v, _ in calls)


def enrich(entries, roots, pm):
    src_dir = {"/".join(os.path.abspath(rd).rstrip("/").split("/")[-3:-1]): rd for rd in roots}
    out, miss = [], Counter()
    for e in entries:
        rd = src_dir.get(e["tree_src"])
        st = None
        for sj in glob.glob(os.path.join(rd or "", e["root_id"], "stage_*.json")):
            try:
                s = json.load(open(sj))
            except Exception:                                   # noqa: BLE001
                continue
            if s.get("stage") == e["tree_stage"]:
                st = s
                break
        if st is None:
            miss["stage file"] += 1
            continue
        b = next((x for x in st.get("branches") or [] if x.get("branch") == e["t_branch"]), None)
        if b is None:
            miss["branch"] += 1
            continue
        c0 = int(e["calls"])
        rec = None
        for line in open(_remap(b["log"], pm), encoding="utf-8"):
            r = json.loads(line)
            o = r.get("outcome") or {}
            if "outcome" in r and o.get("call") is not None and int(o["call"]) == c0 + 1:
                rec = r
                break
        if rec is None or not (rec.get("parsed") or {}).get("action_text"):
            miss["first decision"] += 1
            continue
        p = rec["parsed"]
        par = p.get("parent")
        verb, first, n_par, has_m = _action_info(p["action_text"])
        e = dict(e)
        e.update({"a_star": f"ACTION: {p['action_text'].strip()}\nPARENT: #{par}", "a_parent": par,
                  "a_action": p["action_text"].strip(), "verb": verb, "verb_first": first, "n_params": n_par,
                  "t_think_tokens": (rec.get("reply") or {}).get("think_tokens"),
                  "t1_gate": (has_m or n_par >= 2) if e["cell"] == "T1pub|improve" else None})
        out.append(e)
    return out, miss


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--roots", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--path-map", nargs="*", default=[])
    a = ap.parse_args(argv)
    BSP.main(["--roots", *a.roots, "--out", a.out, "--workers", str(a.workers), "--path-map", *a.path_map])
    pm = [tuple(x.split("=", 1)) for x in a.path_map]
    ents = [json.loads(l) for l in open(os.path.join(a.out, "pool.jsonl"), encoding="utf-8")]
    turns, miss = enrich(ents, a.roots, pm)
    with open(os.path.join(a.out, "turns.jsonl.tmp"), "w", encoding="utf-8") as f:
        for e in turns:
            f.write(json.dumps(e) + "\n")
    os.replace(os.path.join(a.out, "turns.jsonl.tmp"), os.path.join(a.out, "turns.jsonl"))
    cells = Counter(e["cell"] for e in turns)
    probs = {c: Counter(e["problem_id"] for e in turns if e["cell"] == c) for c in cells}
    rep = {"admitted_states": len(ents), "turns": len(turns), "enrich_missing": dict(miss), "cells": dict(cells),
           "problems_per_cell": {c: len(v) for c, v in probs.items()},
           "turns_per_problem": {c: dict(sorted(v.items())) for c, v in probs.items()},
           "sources": dict(Counter(f"{e['cell']}|{e['tree_src']}" for e in turns)),
           "verbs": {c: dict(Counter(e["verb"] for e in turns if e["cell"] == c)) for c in cells},
           "t1_improve_gate": dict(Counter(str(e["t1_gate"]) for e in turns if e["cell"] == "T1pub|improve")),
           "t1_improve_gate_problems": len({e["problem_id"] for e in turns
                                            if e["cell"] == "T1pub|improve" and e["t1_gate"]})}
    with open(os.path.join(a.out, "turns_report.json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=1)
    print(json.dumps({k: rep[k] for k in ("admitted_states", "turns", "enrich_missing", "cells", "problems_per_cell",
                                          "t1_improve_gate", "t1_improve_gate_problems")}), flush=True)


if __name__ == "__main__":
    main()
