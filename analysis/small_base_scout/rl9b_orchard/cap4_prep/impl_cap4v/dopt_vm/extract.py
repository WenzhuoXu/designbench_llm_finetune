"""CPU slurm job: states and target rows of the value model from EXISTING data (PLAN_value_model_20261209.md
decision 2; v4 = roundtable 20261209-162936-8b24 adopted P7). Bundle python, PYTHONPATH = harness : impl_cap4 : vm_prep.

  python -m dopt_vm.extract --out <dir> [--workers 30]  ->  <dir>/T{1..4}.npz, <dir>/arch_T{1..4}.pkl, extract_report.json
  refresh:  python -m dopt_vm.extract --rl-dir <run>/rollouts_gpg/stepN --archive <dir> --out <dir2>
            (that update's sessions, featurized against the archive as it stood before the update; <dir2>/arch_T*.pkl is
            the archive with the update's designs added)

Sources (train split only):
  teacher   vm_data/teacher_v4/teacher_T*/*/*.jsonl (v4 Flash set, 200) + vm_data/flash9b/flash9b/teacher_dsv41f (649)
  base      vm_data/base_v4/episodes/*/*.jsonl (drc runs/v4_train_base: T2) + dopt/runs/v4_train_base/episodes_T* (T1, T3, T4)
  cs3       pool_r3h_9b/episodes/*__cs3_qwen35_9b_merged__s*.jsonl (200)
  hzn       hzn1 / hzn2 run/B/s<sss>_i<i>_m<m>.jsonl (with run/A/s<sss>_i<i>.meta): cs3 continuations, source = cs3. A B
            log holds the restored prefix, sibling i's call-1 decision(s) [a0, at) and continuation m's decisions [at, T);
            rows start at the post-call-1 sibling state s_1 (t >= at); sibling group = hzn<k>|s<sss>.
  rl        {cap1,cap2,cap3,run2,run2k}/rollouts_gpg/step*/*.jsonl, steps <= the stage's latest checkpoint. A session log
            holds the restored prefix (decisions [0, at), header branch.at_decision) and its own decisions [at, T); prefix
            decisions are history only (never target rows). Sibling group = the file name before "__s<k>".
Rows: one per pre-reply state t (stored episodes: every t; rl / hzn: t >= at) with calls left > 0. phase = repair while
no design is feasible, else improve. G = sum over t' >= t of w(c_t') r_t' up to the episode end (improve) or up to and
including the first feasible design (repair: the repair level ends there, its value after is 0).
complete = the window ended inside the log (episode terminal: budget used, decision cap, actor stop; or repair reached
feasibility); otherwise the row is an n-step TD row that bootstraps from the log's last state T with the same head.
Per row also: c_end (calls used at the window end), r1 (the sibling's call-1 reward: rl = rewards of its decisions up to
and including its first charged one; hzn = rewards of decisions [a0, at)), kind (stored / hzn / rl), sibling id.
Archive features (dopt_vm/archive.py) complete the global token (spec.GLOBALS = GLOBALS_V3 + ARCH_GLOBALS).
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import pickle
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime
from multiprocessing import Pool

import numpy as np

from dopt.families import make_env
from dopt_rl.reward import objective_scale
from dopt_vm.archive import Cols, problem_features
from dopt_vm.spec import ARCH_GLOBALS, KIND_HZN, KIND_RL, KIND_STORED
from dopt_vm.state import CON_F, GLOBALS, GLOBALS_V3, SOURCES, VAR_F, Tracker, w_call

R9 = "/project/community/wxu2/dopt_b1_9b"
VM = R9 + "/vm_data"
FAMS = ("T1", "T2", "T3", "T4")
RL_STAGES = ("cap1", "cap2", "cap3", "run2", "run2k")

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


def _ctime(h, path):
    try:
        return datetime.fromisoformat(str(h["created"])).timestamp()
    except Exception:  # noqa: BLE001
        return os.path.getmtime(path)


def one(args):
    src, path, stage, step = args
    try:
        kind = KIND_RL if src == "rl" else (KIND_HZN if src == "hzn" else KIND_STORED)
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
        n_sup = len(tr.designs)
        tr.start_done()
        decs = [r for r in recs if r.get("type") == "decision"]
        foot = next((r for r in recs if r.get("type") == "footer"), None)
        br = h.get("branch") or {}
        at = int(br.get("at_decision", 0)) if kind != KIND_STORED else 0
        a0, hz = at, None
        if kind == KIND_HZN:
            meta = json.load(open(path[:-len(".jsonl")] + ".meta"))
            ahead = json.loads(open(meta["src"], encoding="utf-8").readline())
            ab = ahead.get("branch") or {}
            # the shared start s_0 = A meta start_decisions (hzn2 sibling i0 replays the source's own call 1, so its A
            # header at_decision is start_decisions + 1)
            a0 = int(json.load(open(meta["src"][:-len(".jsonl")] + ".meta"))["start_decisions"])
            hz = {"s": int(meta["s"]), "i": int(meta["i"]), "m": int(meta["m"]), "from": ab.get("from_episode")}
        T = len(decs)
        states, r, c_abs, c_after, feas_after, kinds, charged, dec_design = {}, [], [], [], [], [], [], []
        if at == 0:
            states[0] = tr.state()
        for t, d in enumerate(decs):
            nd = len(tr.designs)
            rt, ca, ch, k, fa = tr.decision(d)
            dec_design.append(nd if len(tr.designs) > nd else None)
            r.append(rt); c_abs.append(ca); feas_after.append(fa); kinds.append(k); charged.append(ch)
            c_after.append(tr.calls)
            if t + 1 >= at:
                states[t + 1] = tr.state()
        terminal = (tr.calls >= B or T >= maxd or (T > 0 and kinds[-1] == "stop")
                    or bool(foot and foot.get("stopped")))
        # the sibling's call-1 reward
        if kind == KIND_HZN:
            r1 = float(sum(r[a0:at]))
        elif kind == KIND_RL:
            r1 = 0.0
            for t in range(at, T):
                r1 += r[t]
                if charged[t] > 0:
                    break
        else:
            r1 = 0.0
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
                         "boot": (None if complete else T), "calls": st["calls"], "n_steps": end - t, "j": t - at,
                         "cend": c_after[end - 1] if end > t else st["calls"]})
        need = sorted({x["t"] for x in rows} | {x["boot"] for x in rows if x["boot"] is not None})
        eid = h.get("episode_id") or os.path.basename(path)
        # designs attributed to this log (archive) and the designs the states point at
        arch = []
        if kind == KIND_STORED:
            arch += [(i, f"sup|{pid}|{i}") for i in range(n_sup)]
            arch += [(i, None) for i in dec_design if i is not None]
        elif kind == KIND_HZN:
            arch += [(dec_design[t], f"hznA|{stage}|{hz['s']}|{hz['i']}|{t}") for t in range(a0, min(at, T))
                     if dec_design[t] is not None]
            arch += [(dec_design[t], None) for t in range(at, T) if dec_design[t] is not None]
        else:
            arch += [(dec_design[t], None) for t in range(at, T) if dec_design[t] is not None]
        di = {i for i, _ in arch} | {states[t][q] for t in need for q in ("ref", "cur")}
        designs = {i: tr.vrec(i) for i in di}
        arch = [(i, key, tr.design_level(i)) for i, key in arch]
        if kind == KIND_RL:
            group = f"{stage}|{step}|{os.path.basename(path).rsplit('__s', 1)[0]}"
            fkey = f"{br.get('from_episode')}|{br.get('at_decision')}"
            frm, sib, hgrp = br.get("from_episode"), eid, ""
        elif kind == KIND_HZN:
            group = f"{stage}|s{hz['s']:03d}"
            fkey = f"{hz['from']}|{a0}"
            frm, sib, hgrp = hz["from"], f"{group}|i{hz['i']}", group
        else:
            group, fkey, frm, sib, hgrp = f"{stage}|{pid}", f"{src}|{pid}", None, eid, ""
        return {"fam": fam, "src": "cs3" if kind == KIND_HZN else src, "kind": kind, "stage": stage, "step": step,
                "pid": pid, "pidx": PIDX[fam].get(pid, 0), "eid": eid, "from": frm, "sP": sP,
                "states": {t: states[t] for t in need}, "rows": rows, "terminal": terminal,
                "vec_fail": tr.vec_fail, "n_dec": T, "at": at, "r1": r1, "ctime": _ctime(h, path),
                "designs": designs, "arch": arch, "group": group, "fkey": fkey, "sib": sib, "hgrp": hgrp,
                "log": os.path.basename(path)}   # cap4v: the trainer maps rows to (log, j)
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
    for hz in ("hzn1", "hzn2"):
        for f in sorted(glob.glob(R9 + f"/{hz}/run/B/s*_i*_m*.jsonl")):
            if os.path.exists(f[:-len(".jsonl")] + ".meta"):
                out.append(("hzn", f, hz, 0))
    for stg in RL_STAGES:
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


def _load_archive(path):
    if path and os.path.exists(path):
        return pickle.load(open(path, "rb"))
    return {}


def _problem_arrays(entries, cols: Cols):
    """entries: list of dict(rec, lev, kind, traj, hgrp, time) -> encoded arrays (traj / hgrp kept as strings)."""
    D = len(cols.names)
    X = np.stack([cols.encode(e["rec"], D) for e in entries]) if entries else np.zeros((0, D), np.float32)
    return {"X": X,
            "lev": np.array([np.nan if e["lev"] is None else e["lev"] for e in entries], np.float64),
            "kind": np.array([e["kind"] for e in entries], np.int8),
            "traj": [e["traj"] for e in entries], "hgrp": [e["hgrp"] for e in entries],
            "time": np.array([e["time"] for e in entries], np.float64)}


def _pad_arch(pa, D):
    X = pa["X"]
    if X.shape[1] < D:
        X = np.concatenate([X, np.full((len(X), D - X.shape[1]), np.nan, np.float32)], 1)
    return {"X": X, "lev": pa["lev"], "kind": pa["kind"], "traj": list(pa["traj"]), "hgrp": list(pa["hgrp"]),
            "time": pa["time"]}


def _cat_arch(a1, a2, cols: Cols):
    return {"X": np.concatenate([a1["X"], a2["X"]]), "lev": np.concatenate([a1["lev"], a2["lev"]]),
            "kind": np.concatenate([a1["kind"], a2["kind"]]), "traj": a1["traj"] + a2["traj"],
            "hgrp": a1["hgrp"] + a2["hgrp"], "time": np.concatenate([a1["time"], a2["time"]]),
            "names": list(cols.names), "kinds": list(cols.kinds)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=30)
    ap.add_argument("--limit", type=int, default=0, help="smoke run: every k-th log so that about this many remain")
    ap.add_argument("--rl-dir", default="", help="refresh: only the session logs of one RL update (rollouts_gpg/stepN)")
    ap.add_argument("--stage", default="rl_new", help="stage tag of --rl-dir rows")
    ap.add_argument("--archive", default="", help="refresh: directory holding arch_T*.pkl as it stood before the update")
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
    refresh = bool(a.rl_dir)
    if refresh:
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
            if (i + 1) % 5000 == 0:
                print(f"[extract] {i + 1}/{len(js)} {time.time() - t0:.0f}s errs {len(errs)}", flush=True)
    print(f"[extract] logs read {time.time() - t0:.0f}s; errors {len(errs)}", flush=True)
    report = {"logs": len(js), "errors": len(errs), "error_examples": errs[:20], "skips": dict(skips),
              "checkpoints": lastck, "family_units": fu, "globals": GLOBALS, "sources": SOURCES, "families": {}}
    fpool = Pool(a.workers)
    for fam in FAMS:
        logs = sorted(res[fam], key=lambda o: (o["kind"], o["src"], o["stage"], o["step"], o["eid"]))
        # rl update thresholds: the first log write time of each update
        thr = {}
        for o in logs:
            if o["kind"] == KIND_RL:
                key = (o["stage"], o["step"])
                thr[key] = min(thr.get(key, np.inf), o["ctime"])
        # archive entries per problem: before (refresh: loaded) and the designs these logs add
        before = _load_archive(os.path.join(a.archive, f"arch_{fam}.pkl")) if refresh else {}
        add = defaultdict(list)
        seen = set()
        for o in logs:
            for i, key, lev in o["arch"]:
                if key is not None:
                    if (o["pid"], key) in seen:
                        continue
                    seen.add((o["pid"], key))
                rec = o["designs"].get(i)
                if rec is None:
                    continue
                add[o["pid"]].append({"rec": rec, "lev": lev, "kind": o["kind"],
                                      "traj": "" if (key or "").startswith("sup|") else o["eid"],
                                      "hgrp": o["hgrp"] if (key or "").startswith("hznA|") or o["kind"] == KIND_HZN else "",
                                      "time": o["ctime"]})
        # per problem: the archive the rows see (refresh: the archive before the update; else every attributed design)
        tasks, owners = [], []
        by_pid = defaultdict(list)
        for o in logs:
            by_pid[o["pid"]].append(o)
        new_arch = {}
        for pid, olist in sorted(by_pid.items()):
            pa = before.get(pid) if refresh else None
            cols = Cols(pa["names"], pa["kinds"]) if pa else Cols()
            for e in add[pid]:
                cols.add_rec(e["rec"])
            for o in olist:
                for t, st in o["states"].items():
                    for q in ("ref", "cur"):
                        rec = o["designs"].get(st[q])
                        if rec is not None:
                            cols.add_rec(rec)
            D = len(cols.names)
            mine = _problem_arrays(add[pid], cols)
            if refresh:
                arr = _pad_arch(pa, D) if pa else _problem_arrays([], cols)     # rows see the archive before the update
                new_arch[pid] = _cat_arch(arr, mine, cols)
            else:
                arr = mine
                new_arch[pid] = dict(arr, names=list(cols.names), kinds=list(cols.kinds))
            tcode = {s: n for n, s in enumerate(sorted(set(arr["traj"])))}
            hcode = {s: n for n, s in enumerate(sorted(set(arr["hgrp"])))}
            C, cidx, sts = [], {}, []
            for o in olist:
                for t, st in sorted(o["states"].items()):
                    cc = []
                    for q in ("ref", "cur"):
                        x = cols.encode(o["designs"].get(st[q]), D)
                        kb = x.tobytes()
                        if kb not in cidx:
                            cidx[kb] = len(C)
                            C.append(x)
                        cc.append(cidx[kb])
                    own_t = tcode.get(o["eid"], -1)
                    own_h = hcode.get(o["hgrp"], -1) if o["hgrp"] else -1
                    is_rl = o["kind"] == KIND_RL
                    th = (np.inf if refresh else thr.get((o["stage"], o["step"]), np.inf)) if is_rl else 0.0
                    sts.append((cc[0], cc[1], float(st["L"]), st["Ucur"], own_t, own_h, is_rl, th))
                    owners.append((id(o), t))
            tasks.append({"X": arr["X"], "lev": arr["lev"], "kind": arr["kind"],
                          "traj": np.array([tcode[s] for s in arr["traj"]], np.int64),
                          "hgrp": np.array([hcode[s] for s in arr["hgrp"]], np.int64), "time": arr["time"],
                          "names": cols.names, "kinds": cols.kinds,
                          "C": np.stack(C) if C else np.zeros((0, D), np.float32), "states": sts})
        feats = {}
        k = 0
        for F_ in fpool.imap(problem_features, tasks, chunksize=1):
            for row in F_:
                feats[owners[k]] = row
                k += 1
        for pid, pa in before.items():
            if pid not in new_arch:
                new_arch[pid] = pa
        pickle.dump(new_arch, open(os.path.join(a.out, f"arch_{fam}.pkl"), "wb"), protocol=4)
        print(f"[extract] {fam}: archive {sum(len(v['lev']) for v in new_arch.values())} designs over "
              f"{len(new_arch)} problems; features {time.time() - t0:.0f}s", flush=True)
        # arrays
        V = max([len(s["vh"]) for o in logs for s in o["states"].values()] or [1])
        C_ = max([len(s["ch"]) for o in logs for s in o["states"].values()] or [1])
        N = sum(len(o["states"]) for o in logs)
        vh = np.zeros((N, V), np.int32); vk = np.zeros((N, V), np.int8); vf = np.zeros((N, V, VAR_F), np.float32)
        ch = np.zeros((N, C_), np.int32); cf = np.zeros((N, C_, CON_F), np.float32)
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
                ch[k, :nc] = s["ch"]; cf[k, :nc] = s["cf"]
                g[k, :len(GLOBALS_V3)] = s["g"]
                g[k, len(GLOBALS_V3):] = feats[(id(o), t)]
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
                rows["cend"].append(rw["cend"]); rows["r1"].append(o["r1"]); rows["kind"].append(o["kind"])
                rows["sib"].append(o["sib"])
                rows["log"].append(o["log"])
                kname = {KIND_STORED: o["src"], KIND_HZN: "hzn", KIND_RL: "rl"}[o["kind"]]
                cnt[(kname, rw["phase"], "mc" if rw["complete"] else "td")] += 1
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
                 r_cend=np.asarray(rows["cend"], np.int16), r_r1=np.asarray(rows["r1"], np.float64),
                 r_kind=np.asarray(rows["kind"], np.int8), r_sib=np.asarray(rows["sib"]),
                 r_log=np.asarray(rows["log"]),
                 traj_names=np.asarray(sorted(traj_ids, key=traj_ids.get)))
        report["families"][fam] = {"logs": len(logs), "states": int(N), "V": int(V), "C": int(C_),
                                   "rows": {"|".join(k_): v for k_, v in sorted(cnt.items())},
                                   "vec_fail": int(sum(o["vec_fail"] for o in logs)),
                                   "archive_designs": int(sum(len(v["lev"]) for v in new_arch.values())),
                                   "problems_known": len(pidx[fam])}
        print(f"[extract] {fam}: logs {len(logs)} states {N} V {V} C {C_} rows {dict(cnt)}", flush=True)
    fpool.close()
    report["seconds"] = round(time.time() - t0, 1)
    json.dump(report, open(os.path.join(a.out, "extract_report.json"), "w"), indent=1)
    print("[extract] done", report["seconds"], "s; errors", len(errs), flush=True)


if __name__ == "__main__":
    main()
