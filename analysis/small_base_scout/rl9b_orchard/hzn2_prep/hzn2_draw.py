"""hzn2 start states (coordinator 12-08 14:20): 100 decision states from the Flash teacher's own episodes on the v4 train
problems, 25 per family, 17 improve / 8 repair per family where available, distinct problems, spread over call index,
>= 10 calls of budget left.

Source: the 200 seed-0 teacher_dsv41f episodes (gdrive:dopt_backup/trace/scratch/dopt/runs/harness/v4/teacher_T*/,
one per v4 train problem; rows trained in SFT rounds 1-2, not the 649-episode round-3 set). Every teacher decision is a
candidate (kept row or not), so the teacher side is not selected on its outcome.

Candidate = (episode, decision index t): the state before decision t (Episode.from_log upto = t), with
B - calls >= 10. The teacher's first action is its stored decision t, plus decision t+1 when t was a free revisit
(at most 2 decisions for 1 counted call, the hzn1 phase-A rule); t_upto = t + n_t is the restore point of the teacher
sibling's post-call state.
Selection per family (random.Random(0)): repair first (8 problems), then improve (17 other problems); targets spread
evenly over the phase's available call range, c_j = lo + (hi - lo) (j + 0.5) / n; for each target (shuffled) the
unused problem whose candidate is nearest c_j (ties random), verified by Episode.from_log (no mismatch, not done,
remaining >= 10, phase = incumbent rule, prompt fits cs3's 131072 with think 8,000 + cap 1,024 + close ids), else the
next nearest. s = 4 j + family index, so a shard (s // 4) % N holds all four families.
s_P = the pool_r3h_9b value of the problem (its 'initial' entry; reward.objective_scale).

  PYTHONPATH=<harness> $DOPT_PY hzn2_draw.py TEACHER_DIR POOL_JSONL TOKENIZER_DIR OUT_JSONL
"""
import collections
import glob
import hashlib
import json
import os
import random
import sys

from dopt.context import CLOSE_TEXT, fit_messages, render_ids
from dopt.episode import Episode
from dopt.families import family_of, make_env
from dopt.llm import load_tokenizer

TDIR, POOLJ, TOKD, OUT = sys.argv[1:5]
FAMS = ("T1", "T2", "T3", "T4")
K_LEFT, MAX_LEN, CAP = 10, 131072, 1024
N_PHASE = {"repair": 8, "improve": 17}

tok = load_tokenizer(TOKD)
n_close = len(tok.encode(CLOSE_TEXT, add_special_tokens=False))
count = lambda m: len(render_ids(tok, m))
sP = {}
for line in open(POOLJ, encoding="utf-8"):
    e = json.loads(line)
    sP.setdefault(e["problem_id"], e["s_P"])

LOGS = {}


def records(rel):
    if rel not in LOGS:
        LOGS[rel] = [json.loads(l) for l in open(os.path.join(TDIR, rel), encoding="utf-8") if l.strip()]
    return LOGS[rel]


def feasible_node(res):
    return bool(res.get("feasible"))


cands = collections.defaultdict(list)          # (fam, phase) -> candidates
for fam in FAMS:
    for path in sorted(glob.glob(os.path.join(TDIR, fam, "*.jsonl"))):
        rel = os.path.relpath(path, TDIR)
        R = records(rel)
        h = R[0]
        B = int(h["budget_B"])
        dec = [r for r in R if r["type"] == "decision"]
        feas = any(feasible_node(r["node"]["result"]) for r in R if r["type"] == "supplied")
        calls = 0
        for j, d in enumerate(dec):
            if B - calls >= K_LEFT:
                n_t = 1 if d["outcome"]["charged"] else (2 if j + 1 < len(dec) else None)
                if n_t:
                    cands[(fam, "improve" if feas else "repair")].append(
                        {"rel": rel, "pid": h["problem_id"], "t": j, "calls": calls, "n_t": n_t})
            calls += int(d["outcome"]["charged"])
            n = d.get("node")
            if n and feasible_node(n["result"]):
                feas = True


def verify(c, phase):
    R = records(c["rel"])
    h = R[0]
    p = h["problem"]
    env = make_env(p["family"])
    ep, mism = Episode.from_log([dict(r) for r in R], env, upto=c["t"], resolve=False)
    if mism or ep.done or ep.remaining < K_LEFT:
        return None
    ph = "improve" if ep.incumbent() is not None else "repair"
    if ph != phase:
        return None
    msgs, k_used, n = fit_messages(ep, count, MAX_LEN, ep.think_budget, CAP + n_close)
    if n is None or n + ep.think_budget + n_close + CAP > MAX_LEN:
        return None
    ep2, mism2 = Episode.from_log([dict(r) for r in R], make_env(p["family"]), upto=c["t"] + c["n_t"], resolve=False)
    if mism2:
        return None
    dec = [r for r in R if r["type"] == "decision"]
    tk = [dec[c["t"] + x]["outcome"] for x in range(c["n_t"])]
    charged = [o for o in tk if o["charged"]]
    fam = family_of(p["family"])
    return {"prefix_id": hashlib.sha256(f"{h['episode_id']}|{c['t']}".encode()).hexdigest()[:16],
            "source": "teacher_v4_s0", "family": p["family"], "family_id": fam, "problem_id": p["problem_id"],
            "group_id": p.get("group_id"), "log": c["rel"], "upto": c["t"], "calls": ep.calls,
            "remaining": ep.remaining, "phase": phase, "stratum": f"{fam}|{phase}|c{min(ep.calls // 10, 3)}",
            "s_P": sP[p["problem_id"]], "k_used": k_used, "prompt_len": n,
            "t_upto": c["t"] + c["n_t"], "t_n": c["n_t"], "t_calls_after": ep2.calls,
            "t_kind": charged[0]["kind"] if charged else "none",
            "t_action": charged[0].get("action") if charged else None,
            "t_eligible": [bool(dec[c["t"] + x].get("eligible")) for x in range(c["n_t"])],
            "teacher_episode": h["episode_id"], "sft_set": "r1r2_s0"}


rng = random.Random(0)
out, report = [], {}
for fi, fam in enumerate(FAMS):
    used, picked = set(), []
    for phase in ("repair", "improve"):
        pool = cands[(fam, phase)]
        n_want = N_PHASE[phase]
        if not pool:
            report[f"{fam}|{phase}"] = "no candidates"
            continue
        lo, hi = min(c["calls"] for c in pool), max(c["calls"] for c in pool)
        targets = [lo + (hi - lo) * (j + 0.5) / n_want for j in range(n_want)]
        rng.shuffle(targets)
        got = 0
        for tg in targets:
            order = sorted((c for c in pool if c["pid"] not in used),
                           key=lambda c: (abs(c["calls"] - tg), rng.random()))
            for c in order:
                v = verify(c, phase)
                if v:
                    used.add(c["pid"])
                    picked.append(v)
                    got += 1
                    break
        report[f"{fam}|{phase}"] = {"wanted": n_want, "got": got, "candidates": len(pool),
                                    "problems": len({c["pid"] for c in pool}), "call_range": [lo, hi]}
    # fill to 25 from improve if repair fell short
    short = 25 - len(picked)
    if short > 0:
        pool = [c for c in cands[(fam, "improve")] if c["pid"] not in used]
        rng.shuffle(pool)
        for c in pool:
            if short == 0:
                break
            if c["pid"] in used:
                continue
            v = verify(c, "improve")
            if v:
                used.add(c["pid"])
                picked.append(v)
                short -= 1
        report[f"{fam}|fill_improve"] = 25 - len(picked) - short if short >= 0 else 0
    picked.sort(key=lambda e: (e["phase"], e["calls"]))
    for j, e in enumerate(picked):
        e["s"] = 4 * j + fi
        out.append(e)
out.sort(key=lambda e: e["s"])
tmp = OUT + ".tmp"
with open(tmp, "w", encoding="utf-8", newline="\n") as f:
    for e in out:
        f.write(json.dumps(e, sort_keys=True) + "\n")
os.replace(tmp, OUT)
print(json.dumps({"n": len(out), "problems": len({e["problem_id"] for e in out}), "report": report,
                  "family_phase": dict(collections.Counter(f"{e['family_id']}|{e['phase']}" for e in out)),
                  "calls": {fam: sorted(e["calls"] for e in out if e["family_id"] == fam) for fam in FAMS},
                  "t_kind": dict(collections.Counter(e["t_kind"] for e in out)),
                  "t_n2": sum(e["t_n"] == 2 for e in out),
                  "t_eligible_all": sum(all(e["t_eligible"]) for e in out)}, indent=1))
