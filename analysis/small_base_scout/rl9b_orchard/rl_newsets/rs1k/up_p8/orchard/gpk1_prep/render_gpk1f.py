"""gpk1 bridge build, final form (STAGE14_GEMINI.md "Final form of the guided replies", 12-23), phase A (bundle python, CPU).
Per admitted 27B turn: the harness_rs1 prompt P as the RL rollout renders it (dopt_rl.harness_worker._fit of impl_sgo1b), and the
guided prompt P_g: the same messages with the hint appended to the last user message. The hint is never in a training prompt.

Hint (item 1), computed from the stored 27B move against its parent design (the edits applied in order to a copy of the parent):
  parent, verbs and targets, and per edit what makes it the move it is, with no exact value or coordinate:
    numeric edit (SET_W / SET_L / SET_M / SET_BIAS / SET_CC / SET_RZ, SET_REGION_K, the thickness of ADD_SPREADER over a sheet
      already there): "increase" or "decrease" and the range of the factor new / old (fold = max(r, 1 / r)), the ranges being
      the tertiles of the folds of every numeric edit of all admitted 27B moves of the family: "increase by a factor of 1.4 to 2.6"
    ADD_SPREADER: the material verbatim ("Al sheet"); REMOVE_SPREADER: the region; MATCH: both devices
    ROTATE: the rotation angle verbatim (the verb turns the footprint by 90 deg)
    PLACE / MOVE_SINK: the board cell the part or pad goes to ("to cell C3"); when it stays in its cell, the direction of the
      shift ("within C3, toward larger x and smaller y")
  Edits with the same verb and the same description are listed together. Example:
    "From design #16 it is worth looking at: REMOVE_SPREADER on D3; SET_REGION_K on D3 (increase by a factor of 2.1 to 9.4)."
Split (3.2 C): 20 % of each cell's admitted states (md5 of prefix_id, residue 0 of 5) are held aside and get no bridge.
Outputs: OUT_JSONL (one row per turn: P, P_g, hint, facts) and OUT_JSONL.report.json (fold tertiles per family, counts).
usage: python render_gpk1f.py TOKENIZER TURNS_JSONL OUT_JSONL [WORKERS]
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import sys
from collections import Counter
from multiprocessing import Pool

import numpy as np

from dopt.context import CLOSE_TEXT, MAX_MODEL_LEN, render_ids
from dopt.env import Bundle
from dopt.episode import Episode
from dopt.families import make_env
from dopt.fmt import require_format_v2
from dopt.llm import load_tokenizer
from dopt.parse import parse_action
import dopt_rl.harness_worker as HW

ANSWER_CAP = 1024
META = {"kind": "llm", "actor_id": "b1_learner", "model": "b1_learner", "checkpoint": "gpk1_bridge", "answer_cap": ANSWER_CAP,
        "render": "apply_chat_template"}
T1_NUM = ("SET_W", "SET_L", "SET_M")
T1_PAR = ("SET_BIAS", "SET_CC", "SET_RZ")


def held_aside(prefix_id: str) -> bool:
    return int(hashlib.md5(prefix_id.encode()).hexdigest(), 16) % 5 == 0


def _cell_of(env, x: float, y: float) -> str:
    c = min(max(int(float(x) / env.Lx * env.nc), 0), env.nc - 1)
    r = min(max(int(float(y) / env.Ly * env.nr), 0), env.nr - 1)
    return env.regions[r * env.nc + c]


def _shift(dx: float, dy: float) -> str:
    w = []
    if abs(dx) > 1e-9:
        w.append("larger x" if dx > 0 else "smaller x")
    if abs(dy) > 1e-9:
        w.append("larger y" if dy > 0 else "smaller y")
    return (", toward " + " and ".join(w)) if w else ""


def facts_of(env, design, act) -> list:
    """One fact per edit, from the edits applied in order to a copy of the parent design."""
    d = copy.deepcopy(design)
    edits = list(act.edits) if isinstance(act, Bundle) else [act]
    out = []
    for e in edits:
        v, a = e.verb, e.args
        f = {"verb": v, "target": str(a[0]) if a else ""}
        if v in T1_NUM:
            p = env.dev[a[0]].get(v[-1])
            if p is not None:
                f["old"], f["new"] = float(d["params"][p]), float(a[1])
        elif v in T1_PAR:
            f["old"], f["new"] = float(d["params"][a[0]]), float(a[1])
        elif v == "MATCH":
            f["target"] = f"{a[0]}, {a[1]}"
        elif v == "SET_REGION_K":
            f["old"], f["new"] = float(d["k"][a[0]]), float(a[1])
        elif v == "ADD_SPREADER":
            f["material"] = str(a[1])
            prev = d["spreader"][a[0]]
            if prev is not None:
                f["old"], f["new"], f["prev_material"] = float(prev[1]), float(a[2]), str(prev[0])
        elif v == "ROTATE":
            f["angle"] = "90 deg"
        elif v in ("PLACE", "MOVE_SINK"):
            old = d["components"][a[0]][:2] if v == "PLACE" else d["sinks"][a[0]]
            c0, c1 = _cell_of(env, old[0], old[1]), _cell_of(env, a[1], a[2])
            f["cell_old"], f["cell_new"] = c0, c1
            f["dx"], f["dy"] = float(a[1]) - float(old[0]), float(a[2]) - float(old[1])
        if "old" in f and f["old"] > 0 and f["new"] > 0 and abs(f["new"] - f["old"]) > 1e-12:
            r = f["new"] / f["old"]
            f["dir"] = "increase" if r > 1 else "decrease"
            f["fold"] = max(r, 1.0 / r)
        nd, why = env.apply_edit(d, e)
        if nd is None:
            raise ValueError(f"27B edit {e.text()} refused on its parent: {why}")
        d = nd
        out.append(f)
    return out


def _fmt(x: float) -> str:
    return f"{x:.1f}" if x < 10 else f"{round(x):d}"


def _range(fold: float, edges: list) -> str:
    """edges = [min, t1, t2, max] of the family's folds; the tertile range that holds fold."""
    k = 0 if fold <= edges[1] else (1 if fold <= edges[2] else 2)
    return f"by a factor of {_fmt(edges[k])} to {_fmt(edges[k + 1])}"


def describe(f: dict, edges: list) -> str:
    v = f["verb"]
    if v in ("PLACE", "MOVE_SINK"):
        if f["cell_new"] != f["cell_old"]:
            return f"to cell {f['cell_new']}"
        return f"within {f['cell_new']}" + _shift(f["dx"], f["dy"])
    parts = []
    if v == "ADD_SPREADER":
        parts.append(f"{f['material']} sheet")
        if f.get("prev_material") and f["prev_material"] != f["material"]:
            parts.append(f"replacing the {f['prev_material']} sheet")
    if v == "ROTATE":
        parts.append(f"by {f['angle']}")
    if f.get("fold") is not None:
        what = "thickness " if v == "ADD_SPREADER" else ""
        parts.append(f"{what}{f['dir']} {_range(f['fold'], edges)}")
    return ", ".join(parts)


def hint_of(facts: list, a_parent, edges: list) -> str:
    groups, order = {}, []
    for f in facts:
        key = (f["verb"], describe(f, edges))
        if key not in groups:
            groups[key] = []
            order.append(key)
        if f["target"] not in groups[key]:
            groups[key].append(f["target"])
    parts = []
    for (v, desc) in order:
        s = f"{v} on {', '.join(groups[(v, desc)])}"
        parts.append(s + (f" ({desc})" if desc else ""))
    return f"\n\nFrom design #{int(a_parent)} it is worth looking at: {'; '.join(parts)}."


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
        act, err = parse_action(e["a_action"], ep.grammar)
        if err:
            return {"prefix_id": e["prefix_id"], "error": f"27B action does not parse: {err}"}
        facts = facts_of(ep.env, ep.nodes[int(e["a_parent"])].design, act)
        return {"prefix_id": e["prefix_id"], "cell": e["cell"], "fam": fam, "problem_id": e["problem_id"],
                "P": [int(x) for x in P], "msgs": msgs, "k_used": k_used, "think_budget": int(ep.think_budget),
                "a_star": e["a_star"], "a_parent": e["a_parent"], "a_action": e["a_action"], "verb": e["verb"],
                "R_T": e["R_T"], "held_aside": held_aside(e["prefix_id"]), "facts": facts}
    except Exception as x:                                      # noqa: BLE001
        return {"prefix_id": e.get("prefix_id"), "error": repr(x)[:300]}


def main():
    tok_path, turns, out = sys.argv[1], sys.argv[2], sys.argv[3]
    nw = int(sys.argv[4]) if len(sys.argv) > 4 else 16
    ents = [json.loads(l) for l in open(turns, encoding="utf-8")]
    with Pool(nw, initializer=_init, initargs=(tok_path,)) as pool:
        rows = list(pool.imap(one, ents, chunksize=4))
    _init(tok_path)
    folds = {}
    for r in rows:
        if "error" not in r:
            folds.setdefault(r["fam"], []).extend(f["fold"] for f in r["facts"] if f.get("fold") is not None)
    edges = {fam: [float(np.min(v)), float(np.quantile(v, 1 / 3)), float(np.quantile(v, 2 / 3)), float(np.max(v))]
             for fam, v in folds.items()}
    n_ok = n_err = 0
    with open(out + ".tmp", "w", encoding="utf-8") as f:
        for r in rows:
            if "error" in r:
                n_err += 1
                f.write(json.dumps(r) + "\n")
                continue
            n_ok += 1
            hint = hint_of(r["facts"], r["a_parent"], edges.get(r["fam"], [1.0, 1.0, 1.0, 1.0]))
            mg = copy.deepcopy(r.pop("msgs"))
            last = max(i for i, m in enumerate(mg) if m["role"] == "user")
            mg[last]["content"] = mg[last]["content"] + hint
            r["P_g"] = [int(x) for x in render_ids(HW.TOK, mg)]
            r["hint"] = hint
            f.write(json.dumps(r) + "\n")
    os.replace(out + ".tmp", out)
    rep = {"turns": len(ents), "rendered": n_ok, "errors": n_err, "max_model_len": MAX_MODEL_LEN,
           "fold_tertile_edges": edges, "numeric_edits": {k: len(v) for k, v in folds.items()},
           "error_kinds": dict(Counter(r["error"][:60] for r in rows if "error" in r))}
    json.dump(rep, open(out + ".report.json", "w"), indent=1)
    print(json.dumps(rep), flush=True)


if __name__ == "__main__":
    main()
