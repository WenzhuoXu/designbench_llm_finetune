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


class ProverHook:
    def __init__(self, report: str, run_dir: str, log_root: str, S_fit: Dict[str, float], seeds: Optional[dict] = None,
                 procs_gen: int = 32, procs_tail: int = 32, cap_s: float = 300.0, python: Optional[str] = None,
                 pythonpath: Optional[str] = None, companions: int = 2, companion_script: str = "",
                 log=print):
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
                   int(d.get("prover_companions", 2)), str(d.get("prover_companion_script") or ""), log)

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
        for d in (ctl, os.path.join(sdir, "claims"), os.path.join(sdir, "out")):
            os.makedirs(d, exist_ok=True)
        for q in ("expected.jsonl", "CLOSED"):              # a re-run of the step: earlier results and claims are kept
            if os.path.exists(os.path.join(ctl, q)):
                os.remove(os.path.join(ctl, q))
        t0 = time.time()
        tmp = os.path.join(ctl, "START.json.tmp")
        with open(tmp, "w") as f:
            json.dump({"log_dir": os.path.join(self.log_root, f"step{step:05d}"), "since": t0 - 1.0,
                       "seeds": self.seeds, "cells": self.cells, "step": int(step),
                       "created": time.strftime("%Y-%m-%dT%H:%M:%S")}, f)
        os.replace(tmp, os.path.join(ctl, "START.json"))
        self._run = {"step": step, "dir": sdir, "ctl": ctl, "t0": t0, "procs": []}
        if self.cells:                                      # an empty selection: no server, no companion, no wait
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

    def finish(self, rows: List[dict]) -> Tuple[Dict[Tuple[str, int], float], dict]:
        """Per session (uid, sess): the prover term in S_fit units of the head; metrics for the update's log line."""
        r = self._run
        tw = time.time()
        sess: Dict[Tuple[str, int], dict] = {}
        sel = set(self.cells)
        n_all = 0
        for x in rows:
            s = x.get("session") or {}
            if s.get("log"):
                k_ = (str(x["uid"]), int(x["sess"]))
                v_ = {"path": s["log"], "family": str(x.get("family_id")), "head": str(x.get("phase0"))}
                n_all += int(k_ not in sess)
                if f"{v_['family']}|{v_['head']}" in sel:      # 6-call amendment: only cells with alpha_mu > 0
                    sess[k_] = v_
        tmp = os.path.join(r["ctl"], "expected.jsonl.tmp")
        with open(tmp, "w") as f:
            for (uid, _s), v in sorted(sess.items()):
                f.write(json.dumps({"path": v["path"], "group": uid}) + "\n")
        os.replace(tmp, os.path.join(r["ctl"], "expected.jsonl"))
        if sess:
            r["procs"].append(self._server(r["dir"], self.procs_tail, True, 0, "tail"))
        want = {}
        for k, v in sess.items():
            K = self.seeds.get(v["family"], [8, 20])[0]
            want[k] = [f"{os.path.basename(v['path'])}#k{q}" for q in range(K)]
        need = {u for us in want.values() for u in us}
        res: Dict[str, dict] = {}
        while True:
            res = _read_out(os.path.join(r["dir"], "out"))
            if need <= set(res) or time.time() - tw >= self.cap_s:
                break
            time.sleep(2.0)
        t1 = time.time()
        self._stop()
        res = _read_out(os.path.join(r["dir"], "out"))  # units that landed while the servers stopped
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
               "prover/cap_hit": float(not need <= set(res))}
        for fam, n in missing_fam.items():
            met[f"prover/sessions_unvalued/{fam}"] = float(n)
        for cell, a in self.alpha.items():
            met[f"prover/alpha_mu/{cell}"] = a
        return terms, met
