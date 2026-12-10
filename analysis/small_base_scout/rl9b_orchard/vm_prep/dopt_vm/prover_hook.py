"""Prover credit hook for the dopt_b1 GPG trainer (P7 prover continuation, owner approved 12-09 17:2x; coordinator
item 4). WRITTEN, NOT INSTALLED. Trainer side (verl python); the runner itself runs as a bundle-python subprocess.

What it does per update
  start(step)    before generation: launches `python -m dopt_vm.prover --watch <rollout log root> ...` on the trainer
                 node (CPU processes, --workers = procs, default 96). Session logs (agent_loop.py: <root>/step<NNNNN>/
                 <uid>__s<sess>.jsonl, written by harness_worker `end` when the session ends) are taken as they complete,
                 so the prover runs while the rest of the generation runs; one work unit per (session, seed k).
  finish(rows)   in _balance_batch, right after _row_table: lists this update's sessions (rows' dopt_session["log"]),
                 waits for the runner, merges the K = 8 seeds per session and returns per session (uid, sess)
                   term = alpha_mu[F, h] x (V_mu(s_end) - mean over the siblings of uid that have a prover value)
                 h = phase of the siblings' shared start; V_mu = mean over the K greedy continuations (common random
                 numbers per uid) of sum w(c) r_c over min(20, calls left) calls from the session's end state, greedy
                 started at the node the session's last reply created or revisited (prover.py greedy_from: leader when
                 none or a divergence; one restart from the leader at a local optimum), c counted on from the end calls (improve: every reward; repair: up to the first feasible design, 0 once the end
                 state is feasible). Units: S_B-weighted call-reward units, those of the value target (the V_F term is
                 S_fit,cell x V in the same units). A uid with one session, or alpha_mu = 0, gives 0.
  add_terminal_terms(rows, terms)
                 adds each session's term to r of its last row (largest j), so every row's reward-to-go carries it and
                 it adds to the sibling-centred weighted reward and the V_F term; the term is already centred over the
                 siblings, so the estimator's sibling centring leaves it unchanged. r_raw (progress record) is untouched.
alpha_mu: prover_report.json of dopt_vm/prover_fit.py ({"alpha_mu": {"T1|improve": {"alpha_mu": ...}, ...}}).

Install (not done; exact call sites in impl_cap4/dopt_rl/trainer.py):
  __init__, after the cap4 value-model block:
      self.prover = ProverHook.from_config(d, self.dopt_run) if d.get("prover_report") else None
  _step_once, gpg branch, before `return super()._step_once(...)` (cached and fresh steps alike):
      if self.prover is not None: self.prover.start(int(self.global_steps))
  _balance_batch, right after `rows = _row_table(keys, efs)`:
      if self.prover is not None and self.prover.running:
          terms, pm = self.prover.finish(rows); metrics.update(pm); add_terminal_terms(rows, terms)
  config keys (dopt.*): prover_report (path), prover_procs (96), prover_log_root (default <dopt_run>/rollouts_gpg),
  prover_python (default $DOPT_PYTHON), prover_pythonpath (harness : impl : vm_prep), prover_timeout_s (none).

Cost per update (measured, dopt_vm/prover.py runner, 32-48 concurrent processes, seconds per solver call including log
restore and reward replay): T1 2.2, T2 0.25, T4 0.075, T3 0.015. One session = K x min(20, calls left) <= 160 calls.
cap4's draw (96 prefixes x 8 siblings: T1 20 x 8 = 160, T2 26 x 8 = 208, T3 14 x 8 = 112, T4 36 x 8 = 288 sessions):
T1 56,320 + T2 8,320 + T4 3,456 + T3 269 = 68,365 CPU-s at 160 calls per session, 712 s (11.9 min) on 96 processes, less
the part that overlaps generation; the last session's units add at least 20 x 2.2 = 44 s after generation ends (T1).
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np

K = 8


class ProverHook:
    def __init__(self, report: str, log_root: str, workdir: str, procs: int = 96, python: Optional[str] = None,
                 pythonpath: Optional[str] = None, timeout_s: Optional[float] = None):
        rep = json.load(open(report))
        self.alpha = {str(k): float(v.get("alpha_mu", 0.0)) for k, v in rep.get("alpha_mu", {}).items()}
        self.log_root = log_root
        self.workdir = workdir
        self.procs = int(procs)
        self.python = python or os.environ.get("DOPT_PYTHON") or "python"
        self.pythonpath = pythonpath or os.environ.get("DOPT_PROVER_PYTHONPATH", "")
        self.timeout_s = timeout_s
        self._run: Optional[dict] = None

    @classmethod
    def from_config(cls, d, dopt_run: str) -> "ProverHook":
        return cls(str(d.get("prover_report")),
                   str(d.get("prover_log_root") or os.path.join(dopt_run, "rollouts_gpg")),
                   os.path.join(dopt_run, "prover"), int(d.get("prover_procs", 96)),
                   d.get("prover_python"), d.get("prover_pythonpath"),
                   None if d.get("prover_timeout_s") is None else float(d.get("prover_timeout_s")))

    @property
    def running(self) -> bool:
        return self._run is not None

    def start(self, step: int) -> None:
        if self._run is not None:                     # a step that never reached _balance_batch: drop its runner
            self._stop()
        d = os.path.join(self.workdir, f"step{step:05d}")
        ctl = os.path.join(d, "ctl")
        os.makedirs(ctl, exist_ok=True)
        for q in ("expected.jsonl", "DONE"):
            if os.path.exists(os.path.join(ctl, q)):
                os.remove(os.path.join(ctl, q))
        if os.path.exists(os.path.join(d, "prover_hook.jsonl")):
            os.remove(os.path.join(d, "prover_hook.jsonl"))
        env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                   PYTHONNOUSERSITE="1")
        if self.pythonpath:
            env["PYTHONPATH"] = self.pythonpath
        t0 = time.time()
        cmd = [self.python, "-m", "dopt_vm.prover", "--watch", self.log_root, "--since", f"{t0 - 1.0:.3f}",
               "--out", d, "--ctl", ctl, "--workers", str(self.procs)]
        log = open(os.path.join(d, "runner.log"), "a")
        self._run = {"step": step, "dir": d, "ctl": ctl, "t0": t0, "log": log,
                     "p": subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)}

    def _stop(self) -> None:
        r, self._run = self._run, None
        if r is not None and r["p"].poll() is None:
            r["p"].terminate()
            try:
                r["p"].wait(timeout=30)
            except subprocess.TimeoutExpired:
                r["p"].kill()
        if r is not None:
            r["log"].close()

    def finish(self, rows: List[dict]) -> Tuple[Dict[Tuple[str, int], float], dict]:
        r = self._run
        sess = {}
        for x in rows:
            s = x.get("session") or {}
            if s.get("log"):
                sess[(str(x["uid"]), int(x["sess"]))] = s["log"]
        tmp = os.path.join(r["ctl"], "expected.jsonl.tmp")
        with open(tmp, "w") as f:
            for (uid, _s), lp in sorted(sess.items()):
                f.write(json.dumps({"path": lp, "group": uid}) + "\n")
        os.replace(tmp, os.path.join(r["ctl"], "expected.jsonl"))
        tw = time.time()
        rc = r["p"].wait(timeout=self.timeout_s)
        t1 = time.time()
        r["log"].close()
        self._run = None
        by = defaultdict(dict)                           # log basename -> k -> unit record
        err = 0
        outp = os.path.join(r["dir"], "prover_hook.jsonl")
        for line in (open(outp) if os.path.exists(outp) else []):
            try:
                o = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "err" in o:
                err += 1
                continue
            base = o["key"].rsplit("#k", 1)[0]
            ev = next((e for e in o["evals"] if e["where"] == "end"), None)
            if ev is not None:
                for k, fk, tk, uk in zip(ev["prover"]["k"], ev["prover"]["f"], ev["prover"]["t"], ev["prover"]["used"]):
                    by[base][int(k)] = (o, ev, float(np.sum(fk)), float(np.sum(tk)), int(uk))
                if not ev["prover"]["k"]:                # no calls left: V_mu = 0
                    by[base][-1] = (o, ev, 0.0, 0.0, 0)
        val, calls = {}, 0
        for (uid, s), lp in sess.items():
            u = by.get(os.path.basename(lp))
            if not u:
                continue
            o, ev = next(iter(u.values()))[:2]
            head = o["start_phase"]
            vs = [(x[2] if head == "improve" else (0.0 if ev["eval_phase"] == "improve" else x[3])) for x in u.values()]
            calls += sum(x[4] for x in u.values())
            val[(uid, s)] = (o["family"], head, float(np.mean(vs)))
        groups = defaultdict(list)
        for k, v in val.items():
            groups[k[0]].append(k)
        terms = {}
        for uid, ks in groups.items():
            if len(ks) < 2:
                continue
            m = float(np.mean([val[k][2] for k in ks]))
            for k in ks:
                fam, head, v = val[k]
                terms[k] = self.alpha.get(f"{fam}|{head}", 0.0) * (v - m)
        done = {}
        try:
            done = json.load(open(os.path.join(r["ctl"], "DONE")))
        except Exception:  # noqa: BLE001
            pass
        met = {"prover/rc": float(rc), "prover/wall_s": t1 - r["t0"], "prover/wait_s": t1 - tw,
               "prover/sessions": float(len(sess)), "prover/sessions_valued": float(len(val)),
               "prover/unit_errors": float(err), "prover/calls": float(calls),
               "prover/term_abs_mean": float(np.mean(np.abs(list(terms.values())))) if terms else 0.0,
               "prover/tail_s": float(done.get("tail_secs", float("nan")))}
        return terms, met


def add_terminal_terms(rows: List[dict], terms: Dict[Tuple[str, int], float]) -> int:
    """Add each session's term to r of its last row (largest j). Returns the number of sessions credited."""
    last: Dict[Tuple[str, int], int] = {}
    for i, x in enumerate(rows):
        k = (str(x["uid"]), int(x["sess"]))
        if k not in last or int(x["j"]) > int(rows[last[k]]["j"]):
            last[k] = i
    n = 0
    for k, i in last.items():
        if k in terms:
            rows[i]["r"] = float(rows[i]["r"]) + float(terms[k])
            n += 1
    return n
