"""gpk1 bridge build, final form (STAGE14_GEMINI.md "Final form of the guided replies", 12-23), phase C (bundle python, CPU).
Filters on the candidates of bridge_gen4.py g, in this order (each pass rate is over the candidates that passed the one before):
  closed   the thinking ended with '</think>' within the cell's median unguided think length (item 7)
  parse    the answer ended and parses as a valid answer (dopt.parse.parse_answer: rationale, ACTION, PARENT)
  leak     leakrx (LEAK to LEAK5) on the thinking and on the rationale
  moves    distinct moves written in the thinking (textmet's CALL detector) >= q25 of the cell's unguided replies (item 5)
  native   mean log-prob of the thinking on the plain prompt >= q25 of the cell's unguided replies (item 5)
  greedy   the greedy answer after this thinking on the plain prompt names the reply's own PARENT and verb set (item 5)
  env      the reply's first decision is accepted by the environment on its state: the parent exists, the action parses
           against the grammar, the edit applies, and the design is not one already in the tree (item 6)
  gate     T1pub|improve only: the action sets SET_M or >= 2 distinct (verb, target) pairs (item 6; 3.3 rule)
Every reply that passes is stored whole with an id gid = "<prefix_id>:<candidate>"; its per-token log pi_ref(y | hinted prompt)
goes to ref_lp.npy (float32, concatenated) with ref_lp_index.json {gid: [offset, length]}.
Release rule (coordinator 12-23): every cell has guided replies on at least half of its non-held states.
Outputs (OUT/): bridges.jsonl, fixed_27b.jsonl, ref_lp.npy, ref_lp_index.json, bridge_report.json.
usage: python bridge_select4.py TURNS_JSONL RENDER_JSONL U_DIR GEN_DIR OUT_DIR [WORKERS]
"""
from __future__ import annotations

import glob
import json
import os
import re
import sys
from collections import Counter, defaultdict
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from dopt.episode import Episode                                 # noqa: E402
from dopt.families import make_env                               # noqa: E402
from dopt.fmt import require_format_v2                           # noqa: E402
from dopt.parse import parse_action, parse_answer                # noqa: E402
import dopt_rl.harness_worker as HW                              # noqa: E402

from leakrx import leak                                          # noqa: E402

VERB = re.compile(r"\b([A-Z][A-Z0-9_]{2,})\(")
MOVE = re.compile(r"\b([A-Z][A-Z0-9_]{2,})\(([^()\n]{0,160})\)")   # textmet.CALL (cause_text.py), unchanged
PAIR = re.compile(r"\b([A-Z][A-Z0-9_]{2,})\(([^()]*)\)")
META = {"kind": "llm", "actor_id": "b1_learner", "model": "b1_learner", "checkpoint": "gpk1_bridge", "answer_cap": 1024,
        "render": "apply_chat_template"}
FILTERS = ("closed", "parse", "leak", "moves", "native", "greedy", "env", "gate")


def verbs(action_text: str) -> frozenset:
    return frozenset(v for v in VERB.findall(action_text or "") if v != "BUNDLE")


def moves(text: str) -> int:
    return len({re.sub(r"\s+", "", v + "(" + a + ")") for v, a in MOVE.findall(text or "")})


def t1_gate(action: str) -> bool:
    calls = PAIR.findall(action or "")
    pairs = {(v, (a.split(",")[0].strip() if a else "")) for v, a in calls}
    return any(v == "SET_M" for v, _ in calls) or len(pairs) >= 2


def _init():
    require_format_v2()


def env_check(job):
    """job = (turn entry, [(ci, parent, action_text)]) -> {ci: None (accepted) or the refusal}"""
    e, items = job
    try:
        recs = [dict(r) for r in HW._prefix_records(e["log"])]
        ep, mism = Episode.from_log(recs, make_env(e["cell"].split("|")[0]), upto=int(e["upto"]), resolve=False,
                                    branch=True, actor=META, method="b1")
        if mism:
            return {ci: f"episode mismatch {mism[:1]}" for ci, _p, _a in items}
    except Exception as x:                                      # noqa: BLE001
        return {ci: f"episode: {repr(x)[:120]}" for ci, _p, _a in items}
    out = {}
    for ci, par, act_text in items:
        try:
            if not (0 <= int(par) < len(ep.nodes)):
                out[ci] = "refused: parent does not exist"
                continue
            act, err = parse_action(act_text, ep.grammar)
            if err:
                out[ci] = f"refused: {err}"[:160]
                continue
            d, why = ep.env.apply(ep.nodes[int(par)].design, act)
            if d is None:
                out[ci] = f"refused: {why}"[:160]
                continue
            out[ci] = "revisit" if ep.env.key(d) in ep.by_key else None
        except Exception as x:                                  # noqa: BLE001
            out[ci] = f"error: {repr(x)[:120]}"
    return out


def main():
    turns_f, render_f, u_dir, gen_dir, out = sys.argv[1:6]
    nw = int(sys.argv[6]) if len(sys.argv) > 6 else 16
    os.makedirs(out, exist_ok=True)
    turns = {e["prefix_id"]: e for e in (json.loads(l) for l in open(turns_f, encoding="utf-8"))}
    render = [json.loads(l) for l in open(render_f, encoding="utf-8")]
    U = [json.loads(l) for f in sorted(glob.glob(os.path.join(u_dir, "u_*.jsonl"))) for l in open(f, encoding="utf-8")]
    U = [u for u in U if not u.get("skip")]
    gen_all = [json.loads(l) for f in sorted(glob.glob(os.path.join(gen_dir, "gen_*.jsonl"))) for l in open(f, encoding="utf-8")]
    skipped = Counter((g["cell"], g["skip"]) for g in gen_all if g.get("skip"))
    gen = [g for g in gen_all if not g.get("skip")]
    cells = sorted({e["cell"] for e in turns.values()})
    ref = {}
    for c in cells:
        uc = [u for u in U if u["cell"] == c]
        nat = [u["native"] for u in uc if u.get("native") is not None]
        ref[c] = {"n": len(uc), "think_median": float(np.median([u["think_tokens"] for u in uc])) if uc else None,
                  "moves_q25": float(np.quantile([moves(u["z"]) for u in uc], .25)) if uc else None,
                  "native_q25": float(np.quantile(nat, .25)) if nat else None}
    stat = defaultdict(Counter)
    refusals = defaultdict(Counter)
    surv = {}                                                   # (prefix_id, ci) -> candidate record after the greedy rule
    for g in gen:
        S = stat[g["cell"]]
        S["states"] += 1
        q = ref[g["cell"]]
        for ci, c in enumerate(g["cands"]):
            S["candidates"] += 1
            if not c.get("closed"):
                continue
            S["closed"] += 1
            ans = c.get("answer") or ""
            pa = parse_answer(ans)
            if (not c.get("answer_ended") or pa.get("error") is not None or pa.get("parent") is None
                    or not (pa.get("action_text") or "").strip()):
                continue
            S["parse"] += 1
            if leak(c["z"]) or leak(pa.get("rationale") or ""):
                continue
            S["leak"] += 1
            if q["moves_q25"] is None or moves(c["z"]) < q["moves_q25"]:
                continue
            S["moves"] += 1
            if q["native_q25"] is None or c.get("native") is None or c["native"] < q["native_q25"]:
                continue
            S["native"] += 1
            gp = parse_answer(c.get("greedy_answer") or "")
            own_v = verbs(pa["action_text"])
            if (gp.get("error") is not None or gp.get("parent") is None or int(gp["parent"]) != int(pa["parent"])
                    or verbs(gp.get("action_text") or "") != own_v):
                continue
            S["greedy"] += 1
            surv[(g["prefix_id"], ci)] = {"g": g, "c": c, "pa": pa}
    jobs = defaultdict(list)
    for (pid, ci), s in surv.items():
        jobs[pid].append((ci, int(s["pa"]["parent"]), s["pa"]["action_text"].strip()))
    with Pool(nw, initializer=_init) as pool:
        res = pool.map(env_check, [(turns[pid], items) for pid, items in jobs.items()], chunksize=2)
    verdict = {}
    for pid, r in zip(jobs, res):
        for ci, v in r.items():
            verdict[(pid, ci)] = v
    keep = defaultdict(list)
    ref_lp, index, off = [], {}, 0
    for (pid, ci), s in sorted(surv.items()):
        g, c, pa = s["g"], s["c"], s["pa"]
        S = stat[g["cell"]]
        v = verdict.get((pid, ci), "not checked")
        if v is not None:
            refusals[g["cell"]][v.split(":")[0]] += 1
            continue
        S["env"] += 1
        if g["cell"] == "T1pub|improve" and not t1_gate(pa["action_text"]):
            continue
        S["gate"] += 1
        own_v = verbs(pa["action_text"])
        same_v = own_v == verbs(g["a_action"])
        same_p = int(pa["parent"]) == int(g["a_parent"])
        S["verb_set_equal"] += same_v
        S["parent_equal"] += same_p
        gid = f"{pid}:{ci}"
        lp = c["ref_lp"]
        if len(lp) != int(c["y_len"]):
            raise RuntimeError(f"{gid}: ref_lp length {len(lp)} != y_len {c['y_len']}")
        index[gid] = [off, len(lp)]
        off += len(lp)
        ref_lp.append(np.asarray(lp, dtype=np.float32))
        keep[pid].append({"gid": gid, "z": c["z"], "answer": c["answer"], "think_tokens": c["think_tokens"],
                          "answer_tokens": c.get("answer_tokens"), "y_len": int(c["y_len"]), "native": c["native"],
                          "moves": moves(c["z"]), "verbs": sorted(own_v), "parent": int(pa["parent"]),
                          "verb_set_equal": same_v, "parent_equal": same_p})
    hint_of = {g["prefix_id"]: g["hint"] for g in gen}
    bridges = []
    for pid, ks in keep.items():
        e = dict(turns[pid])
        e["guided"] = ks
        e["hint"] = hint_of[pid]
        bridges.append(e)
        stat[e["cell"]]["states_with_reply"] += 1
        stat[e["cell"]]["replies"] += len(ks)
    rendered = {r["prefix_id"]: r for r in render if "error" not in r}
    fixed = [dict(turns[p], held_aside=True) for p, r in rendered.items() if r.get("held_aside")]
    for name, rows in (("bridges.jsonl", bridges), ("fixed_27b.jsonl", fixed)):
        with open(os.path.join(out, name + ".tmp"), "w", encoding="utf-8") as f:
            for e in rows:
                f.write(json.dumps(e) + "\n")
        os.replace(os.path.join(out, name + ".tmp"), os.path.join(out, name))
    arr = np.concatenate(ref_lp) if ref_lp else np.zeros(0, dtype=np.float32)
    np.save(os.path.join(out, "ref_lp.tmp.npy"), arr)
    os.replace(os.path.join(out, "ref_lp.tmp.npy"), os.path.join(out, "ref_lp.npy"))
    json.dump(index, open(os.path.join(out, "ref_lp_index.json.tmp"), "w"))
    os.replace(os.path.join(out, "ref_lp_index.json.tmp"), os.path.join(out, "ref_lp_index.json"))
    r4 = lambda a, b: round(a / b, 4) if b else None             # noqa: E731
    nonheld = Counter(r["cell"] for r in rendered.values() if not r.get("held_aside"))
    cover = {c: r4(stat[c]["states_with_reply"], nonheld[c]) for c in cells}
    prev = {"closed": "candidates", "parse": "closed", "leak": "parse", "moves": "leak", "native": "moves",
            "greedy": "native", "env": "greedy", "gate": "env"}
    rep = {"turns": dict(Counter(e["cell"] for e in turns.values())),
           "render_errors": dict(Counter(r["error"][:40] for r in render if "error" in r)),
           "held_aside": dict(Counter(e["cell"] for e in fixed)), "non_held_states": dict(nonheld),
           "skipped": {f"{c}|{w}": n for (c, w), n in skipped.items()},
           "unguided_reference": ref, "filters": {c: dict(stat[c]) for c in cells},
           "pass_rate": {c: {**{f: r4(stat[c][f], stat[c][prev[f]]) for f in FILTERS},
                             "all": r4(stat[c]["gate"], stat[c]["candidates"])} for c in cells},
           "env_refusals": {c: dict(refusals[c]) for c in cells},
           "verb_set_equal_share": {c: r4(stat[c]["verb_set_equal"], stat[c]["gate"]) for c in cells},
           "parent_equal_share": {c: r4(stat[c]["parent_equal"], stat[c]["gate"]) for c in cells},
           "states_with_reply": {c: stat[c]["states_with_reply"] for c in cells},
           "problems_with_reply": {c: len({e["problem_id"] for e in bridges if e["cell"] == c}) for c in cells},
           "replies_per_state": {c: r4(stat[c]["replies"], stat[c]["states_with_reply"]) for c in cells},
           "coverage": cover, "release": all(cover[c] is not None and cover[c] >= 0.5 for c in cells),
           "replies": sum(len(k) for k in keep.values()), "ref_lp_tokens": int(arr.size)}
    json.dump(rep, open(os.path.join(out, "bridge_report.json"), "w"), indent=1)
    print(json.dumps({k: rep[k] for k in ("states_with_reply", "coverage", "release", "pass_rate", "verb_set_equal_share")}),
          flush=True)


if __name__ == "__main__":
    main()
