"""gpk1 bridge build, phase C, second form (12-23: the leak rule of phase B missed 9 of 32 admitted texts, which named a
given action as "the suggested action", "the proposed action", "the planned call", "the given next call" or called it
"pre-decided"; LEAK2 below is applied here to every candidate that passed phase B, on its thinking and on its greedy
rationale, and is reported as the filter "leak2"). Phase (bundle python, CPU): the remaining filters of STAGE14_GEMINI.md 3.2 B (gate amendment 4)
and the pools.
Per candidate z_g that passed phase B's text rules (closed, length q25..median, repeats / bullets / forecast share <= q75,
moves >= q25, no leakage):
  native   mean log-prob of z under merged_fcr1g17 on the unmodified prompt >= q25 of the same family's unguided replies
           z_u scored the same way (phase B)
  lift     act(z) - act(z_u) > 0 (a_star lines after the greedy rationale; phase B)
  greedy   the greedy answer after z parses (dopt.parse.parse_answer, the harness's exact parse) to a_star's PARENT and to
           its primary verb (BUNDLE counts as one verb)
Kept: the top n_off <= 2 passing candidates by J = native / 2 + act / 2. The guided reply y_g is
  z + CLOSE + canonical_answer(greedy rationale, a_star action, a_star parent) + <|im_end|> after P, which ends in
  "<think>\\n" (dopt.parse.canonical_answer; agent_loop._guided builds the ids):
the 27B's rationale and thinking are never used, the action and parent are the 27B's verified move.
Outputs (OUT/): bridges.jsonl (pool entry + a_star + up to 2 guided texts), fixed_27b.jsonl (the held-aside 20 %),
bridge_report.json (counts per cell and problem, pass rate per filter, the native q25 per family).
usage: python bridge_select.py TURNS_JSONL RENDER_JSONL GEN_DIR OUT_DIR
"""
from __future__ import annotations

import glob
import json
import os
import re
import sys
from collections import Counter, defaultdict

import numpy as np
from dopt.parse import canonical_answer, parse_answer

CALL = re.compile(r"\b([A-Z][A-Z0-9_]{2,})\(")
POST = ("native", "lift", "greedy", "rationale", "leak2")
LEAK2 = re.compile(
    r"\b(suggest|propos|plann|given|decid|pre-?decid|provid|prescrib|recommend|intend|target)\w*\s+(next\s+)?"
    r"(action|call|move|step|bundle)\b"
    r"|\b(action|call|move)\s+(is|was)?\s*(already\s+)?(suggested|proposed|given|decided|provided|planned)\b"
    r"|\b(call|action|move)\s+suggested\b|pre-?decided|already provided|predetermined"
    r"|go with (the|this) (suggested|proposed|given|planned|decided)", re.I)


def verb(action_text: str):
    t = (action_text or "").strip()
    if t.startswith("BUNDLE"):
        return "BUNDLE"
    m = CALL.search(t)
    return m.group(1) if m else None


def main():
    turns_f, render_f, gen_dir, out = sys.argv[1:5]
    os.makedirs(out, exist_ok=True)
    turns = {e["prefix_id"]: e for e in (json.loads(l) for l in open(turns_f, encoding="utf-8"))}
    render = [json.loads(l) for l in open(render_f, encoding="utf-8")]
    gen_all = [json.loads(l) for f in sorted(glob.glob(os.path.join(gen_dir, "gen_*.jsonl"))) for l in open(f, encoding="utf-8")]
    skipped = Counter((g["cell"], g["skip"]) for g in gen_all if g.get("skip"))
    gen = [g for g in gen_all if not g.get("skip")]
    nat_ref = defaultdict(list)
    for g in gen:
        if g.get("native") is not None:
            nat_ref[g["fam"]].append(g["native"])
    q25 = {f: float(np.quantile(v, .25)) for f, v in nat_ref.items()}
    stat = defaultdict(Counter)
    bridges = []
    for g in gen:
        cell = g["cell"]
        S = stat[cell]
        S["states"] += 1
        S["z_u_closed"] += bool(g.get("zu_closed"))
        keep = []
        for c in g["cands"]:
            S["candidates"] += 1
            for w in c["fail"]:
                S["fail_" + w] += 1
            if c["fail"]:
                continue
            S["pass_text"] += 1
            ok_nat = c.get("native") is not None and c["native"] >= q25[g["fam"]]
            lift = (c.get("act") - g["act"]) if c.get("act") is not None and g.get("act") is not None else None
            ok_lift = lift is not None and lift > 0
            pa = parse_answer(c.get("greedy_answer", ""))
            ok_gr = (pa.get("error") is None and pa.get("parent") is not None and int(pa["parent"]) == int(g["a_parent"])
                     and verb(pa.get("action_text")) == verb(g["a_action"]))
            ok_rat = bool((c.get("rationale") or "").strip())
            ok_lk2 = not (LEAK2.search(c["z"]) or LEAK2.search(c.get("rationale") or ""))
            S["fail_native"] += not ok_nat
            S["fail_lift"] += not ok_lift
            S["fail_greedy"] += not ok_gr
            S["fail_rationale"] += not ok_rat
            S["fail_leak2"] += not ok_lk2
            if ok_nat and ok_lift and ok_gr and ok_rat and ok_lk2:
                S["pass_all"] += 1
                J = c["native"] / 2 + c["act"] / 2
                ans = canonical_answer(c["rationale"].strip(), g["a_action"], int(g["a_parent"]))
                keep.append({"z": c["z"], "answer": ans, "native": c["native"], "act": c["act"], "lift": lift, "J": J,
                             "measures": c["m"]})
        keep.sort(key=lambda b: -b["J"])
        keep = keep[:2]
        if keep:
            S["states_with_bridge"] += 1
            S["bridges"] += len(keep)
            e = dict(turns[g["prefix_id"]])
            e["guided"] = keep
            e["z_u_native"], e["z_u_act"] = g.get("native"), g.get("act")
            bridges.append(e)
    rendered = {r["prefix_id"]: r for r in render if "error" not in r}
    fixed = [dict(turns[p], held_aside=True) for p, r in rendered.items() if r.get("held_aside")]
    for name, rows in (("bridges.jsonl", bridges), ("fixed_27b.jsonl", fixed)):
        with open(os.path.join(out, name + ".tmp"), "w", encoding="utf-8") as f:
            for e in rows:
                f.write(json.dumps(e) + "\n")
        os.replace(os.path.join(out, name + ".tmp"), os.path.join(out, name))
    cells = sorted({e["cell"] for e in turns.values()})
    rep = {"native_q25": q25, "native_ref_n": {f: len(v) for f, v in nat_ref.items()},
           "turns": dict(Counter(e["cell"] for e in turns.values())),
           "render_errors": dict(Counter(r["error"][:40] for r in render if "error" in r)),
           "held_aside": dict(Counter(e["cell"] for e in fixed)),
           "filters": {c: dict(stat[c]) for c in cells},
           "skipped": {f"{c}|{w}": n for (c, w), n in skipped.items()},
           # pass rate per filter: the text rules over every candidate, native / lift / greedy / rationale over the
           # candidates that passed the text rules
           "pass_rate": {c: {k[5:]: round(1.0 - v / max(stat[c]["pass_text" if k[5:] in POST else "candidates"], 1), 4)
                             for k, v in stat[c].items()
                             if k.startswith("fail_")} for c in cells},
           "bridge_states": dict(Counter(e["cell"] for e in bridges)),
           "bridge_problems": {c: len({e["problem_id"] for e in bridges if e["cell"] == c}) for c in cells},
           "bridges_per_problem": {c: dict(sorted(Counter(e["problem_id"] for e in bridges if e["cell"] == c).items()))
                                   for c in cells}}
    json.dump(rep, open(os.path.join(out, "bridge_report.json"), "w"), indent=1)
    print(json.dumps({k: rep[k] for k in ("native_q25", "turns", "held_aside", "bridge_states", "bridge_problems")}), flush=True)


if __name__ == "__main__":
    main()
