"""CPU slurm job: states and target rows of the value model from EXISTING data (PLAN_value_model_20261209.md
decision 2). Bundle python, PYTHONPATH = harness : impl_cap4 : vm_prep.

  python -m dopt_vm.extract --out <dir> [--workers 30]  ->  <dir>/T{1..4}.npz, <dir>/extract_report.json

Sources (train split only):
  teacher   vm_data/teacher_v4/teacher_T*/*/*.jsonl (v4 Flash set, 200) + vm_data/flash9b/flash9b/teacher_dsv41f (649)
  base      vm_data/base_v4/episodes/*/*.jsonl (drc runs/v4_train_base: T2) + dopt/runs/v4_train_base/episodes_T* (T1, T3, T4)
  cs3       pool_r3h_9b/episodes/*__cs3_qwen35_9b_merged__s*.jsonl (200)
  rl        {cap1,cap2,cap3}/rollouts_gpg/step*/*.jsonl, steps <= the stage's latest checkpoint. A session log holds the
            restored prefix (decisions [0, at), header branch.at_decision) and its own decisions [at, T); prefix
            decisions are history only (deduplicated: they are never target rows).
Rows: one per pre-reply state t (stored episodes: every t; rl: t >= at) with calls left > 0. phase = repair while no
design is feasible, else improve. G = sum over t' >= t of w(c_t') r_t' up to the episode end (improve) or up to and
including the first feasible design (repair: the repair level ends there, its value after is 0).
complete = the window ended inside the log (episode terminal: budget used, decision cap, actor stop; or repair reached
feasibility); otherwise the row is an n-step TD row that bootstraps from the log's last state T with the same head.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import sys
import time
from collections import Counter, defaultdict
from multiprocessing import Pool

import numpy as np

from dopt.families import make_env
from dopt_rl.reward import objective_scale
from dopt_vm.state import CON_F, GLOBALS, SOURCES, VAR_F, Tracker, w_call

R9 = "/project/community/wxu2/dopt_b1_9b"
VM = R9 + "/vm_data"
FAMS = ("T1", "T2", "T3", "T4")

FU = None
PIDX = None
ENVS = {}


def _init(fu, pidx):
    global FU, PIDX
    FU, PIDX = fu, pidx


def _env(fam, problem):
    if fam not in ENVS:
        ENVS[fam] = make_env(fam)
    e = ENVS[fam]
    e.load(problem)
    return e


def one(args):
    src, path, stage, step = args
    try:
        recs = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
        h = recs[0]
        if h.get("type") != "header" or h.get("split") not in (None, "train"):
            return {"skip": "split"}
        p = h["problem"]
        pid = h.get("problem_id") or p.get("problem_id")
        fam = str(h["family"])[:2]
        B = int(h.get("budget_B") or p.get("budget_B") or 40)
        maxd = int(h.get("max_decisions") or 3 * B)
        sP = objective_scale(p, FU.get(fam))
        env = _env(fam, p)
        tr = Tracker(env, p, sP, f"{fam}|improve", B)
        sup = [r["node"] for r in recs if r.get("type") == "supplied" and r.get("node")]
        if not sup:
            sup = [{"design": p["design0"], "result": p["reading0"]["result"]}] + \
                  [{"design": e["design"], "result": e["reading"]["result"]} for e in (p.get("prior_evals") or [])]
        for n in sup:
            tr.supplied(n)
        tr.start_done()
        decs = [r for r in recs if r.get("type") == "decision"]
        foot = next((r for r in recs if r.get("type") == "footer"), None)
        at = int((h.get("branch") or {}).get("at_decision", 0)) if src == "rl" else 0
        T = len(decs)
        states, r, c_abs, feas_after, kinds = {}, [], [], [], []
        if at == 0:
            states[0] = tr.state()
        for t, d in enumerate(decs):
            rt, ca, _ch, k, fa = tr.decision(d)
            r.append(rt); c_abs.append(ca); feas_after.append(fa); kinds.append(k)
            if t + 1 >= at:
                states[t + 1] = tr.state()
        terminal = (tr.calls >= B or T >= maxd or (T > 0 and kinds[-1] == "stop")
                    or bool(foot and foot.get("stopped")))
        rows = []
        for t in range(at, T):
            st = states[t]
            if st["calls"] >= B:
                continue
            ph = st["phase"]
            G, complete, end = 0.0, False, T
            for t2 in range(t, T):
                G += w_call(c_abs[t2]) * r[t2]
                if ph == "repair" and feas_after[t2]:
                    complete, end = True, t2 + 1
                    break
            if not complete:
                complete = terminal
            rows.append({"t": t, "phase": ph, "G": G, "complete": complete,
                         "boot": (None if complete else T), "calls": st["calls"], "n_steps": end - t, "j": t - at})
        need = sorted({x["t"] for x in rows} | {x["boot"] for x in rows if x["boot"] is not None})
        eid = h.get("episode_id") or os.path.basename(path)
        return {"fam": fam, "src": src, "stage": stage, "step": step, "pid": pid, "pidx": PIDX[fam].get(pid, 0),
                "eid": eid, "from": (h.get("branch") or {}).get("from_episode"), "sP": sP,
                "states": {t: states[t] for t in need}, "rows": rows, "terminal": terminal,
                "vec_fail": tr.vec_fail, "n_dec": T, "at": at,
                # sibling group = the rollout file name before "__s<k>" (one GPG group: same update, same restored start);
                # fold key: RL = the restored start (from_episode, at_decision), stored = (source, problem)
                "group": (f"{stage}|{step}|{os.path.basename(path).rsplit('__s', 1)[0]}" if src == "rl" else f"{stage}|{pid}"),
                "fkey": (f"{(h.get('branch') or {}).get('from_episode')}|{(h.get('branch') or {}).get('at_decision')}"
                         if src == "rl" else f"{src}|{pid}")}
    except Exception as e:  # noqa: BLE001
        return {"err": f"{path}: {e!r}"[:400]}


def _latest(stage_dir):
    try:
        return int(open(os.path.join(stage_dir, "ckpt_gpg", "latest_checkpointed_iteration.txt")).read().strip())
    except Exception:  # noqa: BLE001
        return None


def jobs():
    out, why = [], {}
    for f in sorted(glob.glob(VM + "/teacher_v4/teacher_T*/*/*.jsonl")):
        if "_stale_" not in f:
            out.append(("teacher", f, "teacher_v4", 0))
    for f in sorted(glob.glob(VM + "/flash9b/flash9b/teacher_dsv41f/*.jsonl")):
        out.append(("teacher", f, "flash9b", 0))
    seen_base = set()
    for f in (sorted(glob.glob(VM + "/base_v4/episodes/*/*.jsonl"))
              + sorted(glob.glob("/project/community/wxu2/dopt/runs/v4_train_base/episodes_T*/*/*.jsonl"))):
        if os.path.basename(f) not in seen_base:          # drc copy (T2) + Orchard copy (T1, T3, T4)
            seen_base.add(os.path.basename(f))
            out.append(("base", f, "base_v4", 0))
    for f in sorted(glob.glob(R9 + "/pool_r3h_9b/episodes/*__cs3_qwen35_9b_merged__s*.jsonl")):
        out.append(("cs3", f, "cs3", 0))
    for stg in ("cap1", "cap2", "cap3"):
        d = os.path.join(R9, stg)
        last = _latest(d)
        why[stg] = last
        for sd in sorted(glob.glob(d + "/rollouts_gpg/step*")):
            s = int(os.path.basename(sd)[4:])
            if last is None or s > last:
                continue
            for f in sorted(glob.glob(sd + "/*.jsonl")):
                out.append(("rl", f, stg, s))
    return out, why


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=30)
    ap.add_argument("--limit", type=int, default=0, help="smoke run: every k-th log so that about this many remain")
    ap.add_argument("--rl-dir", default="", help="refresh: only the session logs of one RL update (rollouts_gpg/stepN)")
    ap.add_argument("--stage", default="rl_new", help="stage tag of --rl-dir rows")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    fu = json.load(open(R9 + "/pool_r3h_9b/family_units.json"))
    fu = {k[:2]: float(v) for k, v in fu.items()}
    pidx = {f: {} for f in FAMS}
    for f in sorted(glob.glob(VM + "/teacher_v4/teacher_T*/*/*.jsonl")):
        if "_stale_" in f:
            continue
        h = json.loads(open(f).readline())
        pidx[str(h["family"])[:2]].setdefault(h.get("problem_id") or h["problem"]["problem_id"], None)
    pidx = {fam: {pid: i + 1 for i, pid in enumerate(sorted(d))} for fam, d in pidx.items()}
    if a.rl_dir:
        s = int(os.path.basename(a.rl_dir.rstrip("/"))[4:]) if os.path.basename(a.rl_dir.rstrip("/")).startswith("step") else 0
        js, lastck = [("rl", f, a.stage, s) for f in sorted(glob.glob(os.path.join(a.rl_dir, "*.jsonl")))], {}
    else:
        js, lastck = jobs()
    if a.limit:
        js = js[::max(1, len(js) // a.limit)]
    print(f"[extract] {len(js)} logs; checkpoints {lastck}; family units {fu}; problems {[len(pidx[f]) for f in FAMS]}",
          flush=True)
    res = defaultdict(list)
    errs, skips = [], Counter()
    with Pool(a.workers, initializer=_init, initargs=(fu, pidx)) as pool:
        for i, o in enumerate(pool.imap_unordered(one, js, chunksize=8)):
            if "err" in o:
                errs.append(o["err"])
            elif "skip" in o:
                skips[o["skip"]] += 1
            else:
                res[o["fam"]].append(o)
            if (i + 1) % 2000 == 0:
                print(f"[extract] {i + 1}/{len(js)} {time.time() - t0:.0f}s errs {len(errs)}", flush=True)
    report = {"logs": len(js), "errors": len(errs), "error_examples": errs[:20], "skips": dict(skips),
              "checkpoints": lastck, "family_units": fu, "globals": GLOBALS, "sources": SOURCES, "families": {}}
    for fam in FAMS:
        logs = sorted(res[fam], key=lambda o: (o["src"], o["stage"], o["step"], o["eid"]))
        V = max([len(s["vh"]) for o in logs for s in o["states"].values()] or [1])
        C = max([len(s["ch"]) for o in logs for s in o["states"].values()] or [1])
        N = sum(len(o["states"]) for o in logs)
        vh = np.zeros((N, V), np.int32); vk = np.zeros((N, V), np.int8); vf = np.zeros((N, V, VAR_F), np.float32)
        ch = np.zeros((N, C), np.int32); cf = np.zeros((N, C, CON_F), np.float32)
        g = np.zeros((N, len(GLOBALS)), np.float32)
        s_phase = np.zeros(N, np.int8); s_pidx = np.zeros(N, np.int16); s_src = np.zeros(N, np.int8)
        rows = defaultdict(list)
        traj_ids = {}
        for o in logs:
            traj_ids.setdefault(o["eid"], len(traj_ids))
        k = 0
        cnt = Counter()
        for o in logs:
            loc = {}
            for t, s in sorted(o["states"].items()):
                nv, nc = len(s["vh"]), len(s["ch"])
                vh[k, :nv] = s["vh"]; vk[k, :nv] = s["vk"]; vf[k, :nv] = s["vf"]
                ch[k, :nc] = s["ch"]; cf[k, :nc] = s["cf"]; g[k] = s["g"]
                s_phase[k] = 1 if s["phase"] == "improve" else 0
                s_pidx[k] = o["pidx"]; s_src[k] = SOURCES.index(o["src"])
                loc[t] = k
                k += 1
            tid = traj_ids.setdefault(o["eid"], len(traj_ids))
            fkey = traj_ids.get(o["from"], -1) if o["from"] else -1
            for rw in o["rows"]:
                rows["state"].append(loc[rw["t"]]); rows["boot"].append(-1 if rw["boot"] is None else loc[rw["boot"]])
                rows["G"].append(rw["G"]); rows["complete"].append(rw["complete"])
                rows["phase"].append(1 if rw["phase"] == "improve" else 0); rows["calls"].append(rw["calls"])
                rows["src"].append(SOURCES.index(o["src"])); rows["traj"].append(tid); rows["from_traj"].append(fkey)
                rows["pidx"].append(o["pidx"]); rows["problem"].append(o["pid"]); rows["stage"].append(o["stage"])
                rows["step"].append(o["step"]); rows["n_steps"].append(rw["n_steps"])
                rows["j"].append(rw["j"]); rows["group"].append(o["group"]); rows["fkey"].append(o["fkey"])
                cnt[(o["src"], rw["phase"], "mc" if rw["complete"] else "td")] += 1
        np.savez(os.path.join(a.out, f"{fam}.npz"), vh=vh, vk=vk, vf=vf, ch=ch, cf=cf, g=g, s_phase=s_phase,
                 s_pidx=s_pidx, s_src=s_src,
                 r_state=np.asarray(rows["state"], np.int64), r_boot=np.asarray(rows["boot"], np.int64),
                 r_G=np.asarray(rows["G"], np.float64), r_complete=np.asarray(rows["complete"], bool),
                 r_phase=np.asarray(rows["phase"], np.int8), r_calls=np.asarray(rows["calls"], np.int16),
                 r_src=np.asarray(rows["src"], np.int8), r_traj=np.asarray(rows["traj"], np.int64),
                 r_from_traj=np.asarray(rows["from_traj"], np.int64), r_pidx=np.asarray(rows["pidx"], np.int16),
                 r_problem=np.asarray(rows["problem"]), r_stage=np.asarray(rows["stage"]),
                 r_step=np.asarray(rows["step"], np.int16), r_n_steps=np.asarray(rows["n_steps"], np.int16),
                 r_j=np.asarray(rows["j"], np.int16), r_group=np.asarray(rows["group"]), r_fkey=np.asarray(rows["fkey"]),
                 traj_names=np.asarray(sorted(traj_ids, key=traj_ids.get)))
        report["families"][fam] = {"logs": len(logs), "states": int(N), "V": int(V), "C": int(C),
                                   "rows": {"|".join(k_): v for k_, v in sorted(cnt.items())},
                                   "vec_fail": int(sum(o["vec_fail"] for o in logs)),
                                   "problems_known": len(pidx[fam])}
        print(f"[extract] {fam}: logs {len(logs)} states {N} V {V} C {C} rows {dict(cnt)}", flush=True)
    report["seconds"] = round(time.time() - t0, 1)
    json.dump(report, open(os.path.join(a.out, "extract_report.json"), "w"), indent=1)
    print("[extract] done", report["seconds"], "s; errors", len(errs), flush=True)


if __name__ == "__main__":
    main()
