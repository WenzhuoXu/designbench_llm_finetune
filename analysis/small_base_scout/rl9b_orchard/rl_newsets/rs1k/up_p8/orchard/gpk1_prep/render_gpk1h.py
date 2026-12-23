"""gpk1 bridge build v3 (STAGE14 "Coordinator's change to the guided replies", 12-23 08:10), phase A (bundle python, CPU): the harness_rs1 prompt of every admitted 27B turn, as the RL rollout
renders it (dopt_rl.harness_worker._fit of impl_sgo1b: Episode.from_log(resolve=False, branch=True), fit_messages against
think budget + answer cap + close ids, render_ids), and the guided prompt: the same messages with the hint
appended to the last user message ("From design #p it is worth looking at: VERB on T1, T2; ...", values removed). The hint is never in a training prompt: the RL
prompt of a bridge row is P (the unmodified render); P_g is used only to generate the guided replies.
Split (3.2 C): 20 % of each cell's admitted states (md5 of prefix_id, residue 0 of 5) are held aside for the fixed pool and
get no bridge.
usage: python render_gpk1h.py TOKENIZER TURNS_JSONL OUT_JSONL [WORKERS]
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import sys
from multiprocessing import Pool

from dopt.context import CLOSE_TEXT, MAX_MODEL_LEN, render_ids
from dopt.episode import Episode
from dopt.families import make_env
from dopt.fmt import require_format_v2
from dopt.llm import load_tokenizer
import dopt_rl.harness_worker as HW

ANSWER_CAP = 1024
META = {"kind": "llm", "actor_id": "b1_learner", "model": "b1_learner", "checkpoint": "gpk1_bridge", "answer_cap": ANSWER_CAP,
        "render": "apply_chat_template"}
CALL = re.compile(r"\b([A-Z][A-Z0-9_]{2,})\(([^()]*)\)")


def hint_of(a_action: str, a_parent) -> str:
    """STAGE14 'Coordinator's change to the guided replies' item 1: the parent design and what the 27B's move touches, verbs and
    their targets (the first argument of every verb: region, component, device, sink), every value and material removed."""
    by = {}
    for m in CALL.finditer(a_action or ""):
        v = m.group(1)
        if v == "BUNDLE":
            continue
        t = m.group(2).split(",")[0].strip()
        lst = by.setdefault(v, [])
        if t and t not in lst:
            lst.append(t)
    parts = [f"{v} on {', '.join(ts)}" if ts else v for v, ts in by.items()]
    return f"\n\nFrom design #{int(a_parent)} it is worth looking at: {'; '.join(parts)}."


def held_aside(prefix_id: str) -> bool:
    return int(hashlib.md5(prefix_id.encode()).hexdigest(), 16) % 5 == 0


def _init(tok_path):
    require_format_v2()
    HW.TOK = load_tokenizer(tok_path)
    HW.CLOSE_IDS = [int(x) for x in HW.TOK.encode(CLOSE_TEXT, add_special_tokens=False)]
    HW.N_CLOSE = len(HW.CLOSE_IDS)


def one(e: dict):
    try:
        recs = [dict(r) for r in HW._prefix_records(e["log"])]
        fam = e["cell"].split("|")[0]
        ep, mism = Episode.from_log(recs, make_env(fam), upto=int(e["upto"]), resolve=False, branch=True,
                                    actor=META, method="b1")
        if mism:
            return {"prefix_id": e["prefix_id"], "error": f"mismatch {mism[:1]}"}
        msgs, k_used, P = HW._fit(ep, ANSWER_CAP)
        if not HW._fits(ep, P, ANSWER_CAP):
            return {"prefix_id": e["prefix_id"], "error": "overflow"}
        mg = copy.deepcopy(msgs)
        last = max(i for i, m in enumerate(mg) if m["role"] == "user")
        hint = hint_of(e["a_action"], e["a_parent"])
        mg[last]["content"] = mg[last]["content"] + hint
        Pg = render_ids(HW.TOK, mg)
        return {"prefix_id": e["prefix_id"], "cell": e["cell"], "problem_id": e["problem_id"], "P": [int(x) for x in P],
                "P_g": [int(x) for x in Pg], "k_used": k_used, "think_budget": int(ep.think_budget),
                "a_star": e["a_star"], "a_parent": e["a_parent"], "a_action": e["a_action"], "verb": e["verb"],
                "R_T": e["R_T"], "held_aside": held_aside(e["prefix_id"]), "hint": hint}
    except Exception as x:                                      # noqa: BLE001
        return {"prefix_id": e.get("prefix_id"), "error": repr(x)[:300]}


def main():
    tok_path, turns, out = sys.argv[1], sys.argv[2], sys.argv[3]
    nw = int(sys.argv[4]) if len(sys.argv) > 4 else 16
    ents = [json.loads(l) for l in open(turns, encoding="utf-8")]
    with Pool(nw, initializer=_init, initargs=(tok_path,)) as pool, open(out + ".tmp", "w", encoding="utf-8") as f:
        n_ok = n_err = 0
        for r in pool.imap(one, ents, chunksize=4):
            f.write(json.dumps(r) + "\n")
            if "error" in r:
                n_err += 1
            else:
                n_ok += 1
    os.replace(out + ".tmp", out)
    print(json.dumps({"turns": len(ents), "rendered": n_ok, "errors": n_err, "max_model_len": MAX_MODEL_LEN}), flush=True)


if __name__ == "__main__":
    main()
