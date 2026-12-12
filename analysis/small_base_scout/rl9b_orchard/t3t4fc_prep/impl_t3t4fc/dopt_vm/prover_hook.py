"""Prover credit hook of stage 64 cap4v (coordinator 12-09 build order edits 2-3; P7 prover continuation, owner approved
12-09 17:2x, live during RL; current-node start). Trainer side (verl python); the runner is dopt_vm/prover.py under the
bundle python (CPU).

Per update N
  start(N)      before generation: <run>/prover/step<NNNNN>/ctl/START.json (rollout log dir of update N, start time, seeds
                and calls per family) and one server on the trainer node, `nice -n 10 python -m dopt_vm.prover --serve-dir
                ... --workers procs_gen` (below the harness workers' own solver processes during generation). Session logs
                are taken as they complete; one unit per (session, seed k). Companion preempt CPU jobs
                (scripts/prover_companion.sbatch, `--companion <run>/prover`) serve the same directory; a server claims a
                unit (claims/) only when one of its processes is free to run it, so the units spread over every server and
                each runs once. Fewer than `companions` queued or running companion jobs of this run: one is submitted
                (sbatch; a failure is logged, never fatal).
  finish(rows)  at the start of _balance_batch (generation over): writes ctl/expected.jsonl (the update's sessions), starts a
                second trainer-node server (--takeover, procs_tail more processes; re-runs the claimed units of a server
                whose heartbeat (alive/) stopped), and waits until every unit of every expected session has a result or `cap_s` (300 s)
                have passed, then writes ctl/CLOSED (every server stops) and merges the results. A session has a prover
                value only when all K of its family's units are done; a session without one gets term 0 and is counted
                (prover/sessions_unvalued in the update's log line).
                V_mu(session) = mean over its K continuations of sum w(c) r_c over min(calls, calls left) calls from the
                session's end state (prover.py greedy_from: from the node the session's last reply created or revisited;
                the leader when none or a divergence; one restart from the leader at a local optimum); head h = phase0:
                improve -> every reward; repair -> up to the first feasible design, 0 when the end state is feasible.
                term(session) = alpha_mu[F|h] x (V_mu - mean over the uid's sessions with a value) / S_fit[F|h], i.e. in
                S_fit units of the head (V_F's S_fit); a uid with fewer than two valued sessions gives 0.
  add_terminal_terms is not used in cap4v: the trainer adds the term to the delta of the session's last decision before GAE.
alpha_mu: <prover_report> (dopt_vm/prover_fit.py) {"alpha_mu": {"T1|improve": {"alpha_mu": a, ...}, ...}}, read once at
construction; 0 for a missing file or key.
6-call amendment (coordinator 12-10): only sessions whose start cell (family | phase0) has alpha_mu > 0 get prover units.
START.json carries "cells"; the runner reads phase0 from the session log header's actor meta (agent_loop.py) and defers a log
without it until expected.jsonl (written here with the selected sessions only) names it. No selected cell: no server, no
companion, no expected unit, zero wait.
t3t4fc (coordinator 12-12 item 3): finisher units follow dopt_vm/finisher_unit.py (cap-free contract); the wait has no time
cap for them (every unit ends with a result line, complete True or False; a dead worker gets its complete False line from its
own server, prover.serve_dir); a takeover server that ends is started again; prover_cap_s bounds greedy units only.
cap5fv (stage 66, coordinator 12-11 phase 1): dopt.finisher_cells / finisher_cfg / finisher_group_n. Sessions of those start
cells get finisher units (dopt_vm/finisher.py, served by the same servers and companions; prover.py fin_plan_group) from
their group's hand-off plans (dopt_vm/handoff.py); a server runs when either selection is non-empty; finish() waits until
every greedy unit is done AND every finisher-cell session has a plan whose units are all done, or cap_s, and returns
(terms, fin_data, metrics). A design without a complete result leaves its session unvalued, and a group is valued only when
all its finisher-cell sessions are (A6, A11); the payment is the trainer's (dopt_vm/handoff.py pay_group, phase 2).
Seeds x calls: T2 / T3 / T4 8 x 20 (P7); T1 4 x 20 (order item 3: not below 4 x 10, its share within the cap; 20 calls keep
the quantity alpha_mu was fitted on, V over min(20, calls left)).
"""

from __future__ import annotations

import glob
import json
import os
import subprocess
import time
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np

SEEDS = {"T1": [4, 20], "T2": [8, 20], "T3": [8, 20], "T4": [8, 20]}


def _read_out(odir: str) -> Dict[str, dict]:
    res: Dict[str, dict] = {}
    for fp in sorted(glob.glob(os.path.join(odir, "*.jsonl"))):
        with open(fp, encoding="utf-8") as f:
            for line in f:
                try:
                    o = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if "err" in o or not o.get("key") or o["key"] in res:
                    continue
                res[o["key"]] = o
    return res


def _read_plans(pdir: str, bases) -> Dict[str, dict]:
    out: Dict[str, dict] = {}
    for b in bases:
        p = os.path.join(pdir, b + ".json")
        if os.path.exists(p):
            try:
                out[b] = json.load(open(p, encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                pass
    return out


class ProverHook:
    def __init__(self, report: str, run_dir: str, log_root: str, S_fit: Dict[str, float], seeds: Optional[dict] = None,
                 procs_gen: int = 32, procs_tail: int = 32, cap_s: float = 300.0, python: Optional[str] = None,
                 pythonpath: Optional[str] = None, companions: int = 2, companion_script: str = "",
                 log=print, finisher_cells=(), finisher_cfg: Optional[dict] = None, n_sib: int = 4):
        # cap5fv: sessions of these start cells get finisher units (dopt_vm/finisher.py) from their group's hand-off plans
        self.finisher_cells = sorted(str(c) for c in (finisher_cells or ()))
        # t3t4fc: finisher_cfg = {"finisher_modules": {family: "module:function"}, "class_keys": {family: "module:function"}}
        # (cap5fv's [max_calls, hang_s] budget does not exist: no cap of any kind)
        fc = dict(finisher_cfg or {})
        self.finisher_modules = {str(k): str(v) for k, v in dict(fc.get("finisher_modules") or {}).items()}
        self.class_keys = {str(k): str(v) for k, v in dict(fc.get("class_keys") or {}).items()}
        self.n_sib = int(n_sib)
        self.alpha: Dict[str, float] = {}
        self.report = report
        if report and os.path.exists(report):
            rep = json.load(open(report))
            self.alpha = {str(k): float(v.get("alpha_mu", 0.0)) for k, v in (rep.get("alpha_mu") or {}).items()}
        # 6-call amendment (coordinator 12-10): prover units only for sessions whose start cell has alpha_mu > 0
        self.cells = sorted(c for c, a in self.alpha.items() if a > 0.0)
        self.root = os.path.join(run_dir, "prover")
        self.run_dir = run_dir
        self.log_root = log_root
        self.S_fit = dict(S_fit)
        self.seeds = {str(k): [int(v[0]), int(v[1])] for k, v in dict(seeds or SEEDS).items()}
        self.procs_gen, self.procs_tail, self.cap_s = int(procs_gen), int(procs_tail), float(cap_s)
        self.python = python or os.environ.get("DOPT_PYTHON") or "python"
        self.pythonpath = pythonpath or os.environ.get("DOPT_B1_PYTHONPATH") or os.environ.get("PYTHONPATH", "")
        self.companions = int(companions)
        self.companion_script = companion_script
        self.log = log
        self._run: Optional[dict] = None

    @classmethod
    def from_config(cls, d, dopt_run: str, log_root: str, S_fit: Dict[str, float], log=print) -> "ProverHook":
        return cls(str(d.get("prover_report") or ""), dopt_run, log_root, S_fit, d.get("prover_seeds"),
                   int(d.get("prover_procs_gen", 32)), int(d.get("prover_procs_tail", 32)),
                   float(d.get("prover_cap_s", 300.0)), d.get("prover_python"), d.get("prover_pythonpath"),
                   int(d.get("prover_companions", 2)), str(d.get("prover_companion_script") or ""), log,
                   list(d.get("finisher_cells") or []), dict(d.get("finisher_cfg") or {}), int(d.get("finisher_group_n", 4)))

    @property
    def running(self) -> bool:
        return self._run is not None

    def _env(self) -> dict:
        env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONNOUSERSITE="1")
        if self.pythonpath:
            env["PYTHONPATH"] = self.pythonpath
        return env

    def _server(self, sdir: str, workers: int, takeover: bool, nice: int, tag: str) -> subprocess.Popen:
        cmd = ["nice", "-n", str(nice), self.python, "-m", "dopt_vm.prover", "--serve-dir", sdir, "--workers", str(workers)]
        if takeover:
            cmd.append("--takeover")
        log = open(os.path.join(sdir, f"server_{tag}.log"), "a")
        p = subprocess.Popen(cmd, env=self._env(), stdout=log, stderr=subprocess.STDOUT)
        p._dopt_log = log                                # noqa: SLF001
        return p

    def _companions(self) -> None:
        """Keep `companions` companion jobs queued or running (job name vm_prov_<run>)."""
        if self.companions <= 0 or not self.companion_script:
            return
        name = "vm_prov_" + os.path.basename(self.run_dir.rstrip("/"))
        try:
            q = subprocess.run(["squeue", "-h", "-u", os.environ.get("USER", ""), "-n", name, "-o", "%i"],
                               capture_output=True, text=True, timeout=30)
            have = len([x for x in q.stdout.split() if x.strip()])
            for _ in range(max(0, self.companions - have)):
                s = subprocess.run(["sbatch", "-J", name, "--export", "ALL,PROVER_ROOT=" + self.root,
                                    self.companion_script], capture_output=True, text=True, timeout=60)
                self.log(f"prover companion: {s.stdout.strip() or s.stderr.strip()}")
        except Exception as e:  # noqa: BLE001  companions are optional capacity
            self.log(f"prover companion check failed: {e!r}")

    def start(self, step: int) -> None:
        if self._run is not None:
            self._stop()
        sdir = os.path.join(self.root, f"step{step:05d}")
        ctl = os.path.join(sdir, "ctl")
        for d in (ctl, os.path.join(sdir, "claims"), os.path.join(sdir, "out"), os.path.join(sdir, "work"),
                  os.path.join(sdir, "plans")):
            os.makedirs(d, exist_ok=True)
        for q in ("expected.jsonl", "CLOSED"):              # a re-run of the step: earlier results and claims are kept
            if os.path.exists(os.path.join(ctl, q)):
                os.remove(os.path.join(ctl, q))
        t0 = time.time()
        tmp = os.path.join(ctl, "START.json.tmp")
        with open(tmp, "w") as f:
            json.dump({"log_dir": os.path.join(self.log_root, f"step{step:05d}"), "since": t0 - 1.0,
                       "seeds": self.seeds, "cells": self.cells, "step": int(step),
                       "finisher_cells": self.finisher_cells, "finisher_modules": self.finisher_modules,
                       "class_keys": self.class_keys, "n_sib": self.n_sib,
                       "created": time.strftime("%Y-%m-%dT%H:%M:%S")}, f)
        os.replace(tmp, os.path.join(ctl, "START.json"))
        self._run = {"step": step, "dir": sdir, "ctl": ctl, "t0": t0, "procs": []}
        if self.cells or self.finisher_cells:               # an empty selection: no server, no companion, no wait
            self._run["procs"].append(self._server(sdir, self.procs_gen, False, 10, "gen"))
            self._companions()

    def _stop(self) -> None:
        r, self._run = self._run, None
        if r is None:
            return
        try:
            open(os.path.join(r["ctl"], "CLOSED"), "w").close()
        except OSError:
            pass
        for p in r["procs"]:
            try:
                p.wait(timeout=15)
            except subprocess.TimeoutExpired:
                p.terminate()
                try:
                    p.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    p.kill()
            p._dopt_log.close()                         # noqa: SLF001

    def finish(self, rows: List[dict]) -> Tuple[Dict[Tuple[str, int], float], Dict[Tuple[str, int], dict], dict]:
        """Per session (uid, sess): the prover term in S_fit units of the head; per finisher-cell session its finisher data
        (cap5fv); metrics for the update's log line.
        fin_data[(uid, sess)] = {"base", "cell", "plan" (dict | None), "fin" {design key: finisher result | None},
                                 "valued" (plan without error and every design of it with a complete result),
                                 "group_valued" (every finisher-cell session of the uid valued: A6)}.
        A finisher-cell session absent from fin_data (no log) is unvalued for the trainer as well."""
        r = self._run
        tw = time.time()
        sess: Dict[Tuple[str, int], dict] = {}
        fsess: Dict[Tuple[str, int], dict] = {}
        sel, fsel = set(self.cells), set(self.finisher_cells)
        n_all = 0
        seen_all = set()
        for x in rows:
            s = x.get("session") or {}
            if s.get("log"):
                k_ = (str(x["uid"]), int(x["sess"]))
                v_ = {"path": s["log"], "family": str(x.get("family_id")), "head": str(x.get("phase0"))}
                n_all += int(k_ not in seen_all)
                seen_all.add(k_)
                if f"{v_['family']}|{v_['head']}" in sel:      # 6-call amendment: only cells with alpha_mu > 0
                    sess[k_] = v_
                if f"{v_['family']}|{v_['head']}" in fsel:     # cap5fv: finisher cells
                    fsess[k_] = v_
        tmp = os.path.join(r["ctl"], "expected.jsonl.tmp")
        with open(tmp, "w") as f:
            for (uid, s_) in sorted(set(sess) | set(fsess)):
                v = sess.get((uid, s_)) or fsess[(uid, s_)]
                f.write(json.dumps({"path": v["path"], "group": uid, "greedy": (uid, s_) in sess,
                                    "fin": (uid, s_) in fsess}) + "\n")
        os.replace(tmp, os.path.join(r["ctl"], "expected.jsonl"))
        if sess or fsess:
            r["procs"].append(self._server(r["dir"], self.procs_tail, True, 0, "tail"))
        want = {}
        for k, v in sess.items():
            K = self.seeds.get(v["family"], [8, 20])[0]
            want[k] = [f"{os.path.basename(v['path'])}#k{q}" for q in range(K)]
        need = {u for us in want.values() for u in us}
        pdir = os.path.join(r["dir"], "plans")
        fbase = {k: os.path.basename(v["path"])[:-len(".jsonl")] for k, v in fsess.items()}
        res: Dict[str, dict] = {}
        plans: Dict[str, dict] = {}
        n_tail_restart = 0
        while True:
            res = _read_out(os.path.join(r["dir"], "out"))
            plans = _read_plans(pdir, fbase.values())
            fneed = {u for pl in plans.values() for u in (pl.get("units") or {}).values()}
            # t3t4fc: no cap of any kind on finisher units (every unit ends with a result line, complete True or False:
            # dopt_vm/finisher_unit.py, prover.serve_dir amendment 14); cap_s applies to greedy prover units only
            fin_done = fneed <= set(res) and len(plans) == len(fbase)
            greedy_done = need <= set(res) or time.time() - tw >= self.cap_s
            if fin_done and greedy_done:
                break
            tail = r["procs"][-1] if (sess or fsess) and r["procs"] else None
            if tail is not None and tail.poll() is not None:  # the takeover server itself ended: start another one
                self.log(f"prover tail server ended (rc {tail.returncode}); starting another")
                tail._dopt_log.close()                        # noqa: SLF001
                r["procs"].append(self._server(r["dir"], self.procs_tail, True, 0, "tail"))
                n_tail_restart += 1
            time.sleep(2.0)
        t1 = time.time()
        self._stop()
        res = _read_out(os.path.join(r["dir"], "out"))  # units that landed while the servers stopped
        plans = _read_plans(pdir, fbase.values())
        fin_data, fmet = self._fin_data(fsess, fbase, plans, res)
        val: Dict[Tuple[str, int], Tuple[str, str, float]] = {}
        calls = 0
        missing_fam = defaultdict(int)
        for k, v in sess.items():
            us = [res.get(u) for u in want[k]]
            if any(u is None for u in us):
                missing_fam[v["family"]] += 1
                continue
            head, vs = v["head"], []
            for o in us:
                ev = next(e for e in o["evals"] if e["where"] == "end")
                pv = ev["prover"]
                if pv["n"] == 0 or not pv["f"]:              # no calls left at the end state: V_mu = 0 (prover_fit.seeds)
                    vs.append(0.0)
                    continue
                calls += int(sum(pv["used"]))
                if head == "improve":
                    vs.append(float(np.sum(pv["f"])))
                else:
                    vs.append(0.0 if ev["eval_phase"] == "improve" else float(np.sum(pv["t"])))
            val[k] = (v["family"], head, float(np.mean(vs)))
        groups = defaultdict(list)
        for k in val:
            groups[k[0]].append(k)
        terms: Dict[Tuple[str, int], float] = {}
        for uid, ks in groups.items():
            if len(ks) < 2:
                continue
            m = float(np.mean([val[k][2] for k in ks]))
            for k in ks:
                fam, head, v = val[k]
                cell = f"{fam}|{head}"
                terms[k] = self.alpha.get(cell, 0.0) * (v - m) / max(self.S_fit.get(cell, 1.0), 1e-12)
        nonzero = [abs(t) for t in terms.values() if t != 0.0]
        met = {"prover/wait_s": t1 - tw, "prover/wall_s": t1 - r["t0"], "prover/sessions": float(len(sess)),
               "prover/sessions_all_cells": float(n_all), "prover/cells_selected": float(len(sel)),
               "prover/sessions_valued": float(len(val)), "prover/sessions_unvalued": float(len(sess) - len(val)),
               "prover/units_expected": float(len(need)), "prover/units_done": float(len(need & set(res))),
               "prover/calls": float(calls), "prover/sessions_with_term": float(len(terms)),
               "prover/term_abs_mean": float(np.mean(nonzero)) if nonzero else 0.0,
               "prover/cap_hit": float(not need <= set(res)), "fin/tail_restarts": float(n_tail_restart)}
        for fam, n in missing_fam.items():
            met[f"prover/sessions_unvalued/{fam}"] = float(n)
        for cell, a in self.alpha.items():
            met[f"prover/alpha_mu/{cell}"] = a
        met.update(fmet)
        return terms, fin_data, met

    def _fin_data(self, fsess, fbase, plans, res):
        """cap5fv: per finisher-cell session its plan and finisher results; valued per session and per group (A6)."""
        fin_data: Dict[Tuple[str, int], dict] = {}
        n_err = n_units = n_done = n_inc = 0
        calls = cpu = 0.0
        secs = defaultdict(list)
        for k, v in fsess.items():
            b = fbase[k]
            pl = plans.get(b)
            fin, ok = {}, pl is not None and "error" not in pl
            n_err += int(pl is not None and "error" in pl)
            for dk, uk in ((pl or {}).get("units") or {}).items():
                o = res.get(uk)
                n_units += 1
                if o is not None and o.get("complete"):
                    fin[dk] = o
                    n_done += 1
                    ne = o.get("evals") if o.get("evals") is not None else o.get("calls")
                    calls += float(len(ne) if isinstance(ne, (list, tuple)) else (ne or 0))
                    cpu += float(o.get("cpu_s") or 0.0)
                    secs[v["family"]].append(float(o.get("secs") or 0.0))
                else:
                    fin[dk] = None
                    ok = False
                    n_inc += int(o is not None)
            fin_data[k] = {"base": b, "cell": f"{v['family']}|{v['head']}", "plan": pl, "fin": fin, "valued": bool(ok)}
        gv: Dict[str, bool] = defaultdict(lambda: True)
        for (uid, _s), d in fin_data.items():
            gv[uid] = gv[uid] and d["valued"]
        for (uid, _s), d in fin_data.items():
            d["group_valued"] = bool(gv[uid])
        met = {"fin/sessions": float(len(fsess)), "fin/sessions_planned": float(len(plans)),
               "fin/plan_errors": float(n_err), "fin/units": float(n_units), "fin/units_done": float(n_done),
               "fin/units_incomplete": float(n_inc),
               "fin/sessions_valued": float(sum(d["valued"] for d in fin_data.values())),
               "fin/groups": float(len(gv)), "fin/groups_valued": float(sum(gv.values())),
               "fin/calls": calls, "fin/cpu_s": cpu}
        for fam, v in secs.items():
            met[f"fin/unit_secs_mean/{fam}"] = float(np.mean(v))
            met[f"fin/unit_secs_max/{fam}"] = float(np.max(v))
        return fin_data, met
