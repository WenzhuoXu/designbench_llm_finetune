"""diag1 trainer (review 12-29, Job 1; JOB1_SPEC_final.md): trainer_tlc17.py with the two arms' settings read from dopt.diag.

  units      56 slots (48 T1pub design-0 chains, 8 T1s), 8 replies each; 64 anchor rows from data.dopt_diag_anchors (pool_diag1.py)
  level      L(d) of diag_level.py; Lp = -Q_FEAS without a new simulated design, min(L, 0) for a budget-ended reply with one, L otherwise; set before the
             group mean is taken, so the L part sums to zero in every group
  advantage  a_i = w(c) Lp_i - group mean, then dopt.diag.advantage:
             rms        x_i = a_i / max(sigma_cell, 1e-9), re-centred; no clip, no division by a group's std; sigma_cell = the EMA (adv.SCALE_BETA) of the
                        RMS of a over the cell's contrast rows (>= adv.SCALE_MIN_ROWS_BRANCH), adv.dopt_mfr1_advantages' scale with reference 1
             scaledown  stage 17's: / max(1, S_cell / S_ref), clip at +-S_ref, re-centred
             + u_i - group mean, u_bad from dopt.mpr.u_bad
  loss, KL   losses_diag1.py = losses_mpr1.py's loss + the KL per term; beta_kl / Z_PG on the paid rows, beta_anc / Z_f per anchor family in the draw
  record     <run>/tlc17_records.jsonl (stage 17's record; late_err under "s"), <run>/diag1_updates.jsonl (one line an update: KL per term, pg_loss, kl_loss,
             grad_norm, sigma, |A_L|, |u|, crossings and first feasible calls by circuit, T1s crossing rate, think at budget)
  kept       global_step_{dopt.diag.keep}: adapter and optimiser shards linked into <run>/kept, out of veRL's rotation
"""
from __future__ import annotations

import json
import logging
import os
import statistics
import time
from collections import defaultdict
from pprint import pprint

import hydra
import numpy as np
import ray
import torch
import transfer_queue as tq
from omegaconf import OmegaConf
from tensordict import TensorDict
from transfer_queue import KVBatchMeta

from verl.workers.utils.padding import response_to_nested

from dopt_rl import sampler_true as ST
from dopt_rl import trainer_tlc17 as T17
from dopt_rl.adv import SCALE_BETA, SCALE_MIN_ROWS_BRANCH
from dopt_rl.trainer import _atomic_json
from dopt_rl.trainer_mpr1 import INVALID, THINK_BUDGET, THINK_CAP
from dopt_rl.trainer_tlc17 import CELLS, EPS, MARK, NEW, Q_FEAS, T1, T1S, TlcTrainerSync, w_call

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "INFO"))

FAM_MARK = {"T2pub": 0.1, "T3": 0.2, "T4": 0.3, "T1pub": 0.4}      # losses_diag1.TERMS
EPS_SIGMA = 1e-9
T17.MODE = "gpg_diag1"                                             # progress.jsonl


class DiagTrainerSync(TlcTrainerSync):

    def __init__(self, config):
        super().__init__(config)
        g = config.dopt.diag
        self.adv_form, self.keep_at = str(g.advantage), {int(x) for x in g.keep}
        assert self.adv_form in ("rms", "scaledown"), self.adv_form
        self._sig = {}

    # ── the level a reply is paid ─────────────────────────────────────────────────────────────────────────────────
    def _settle(self, metrics: dict) -> None:
        super()._settle(metrics)                             # the solves, the slot table's next state (it reads L, not Lp)
        rows = self._tlc["rows"]
        for i in self._tlc["paid"]:
            t = rows[i]["tlc"]
            if t.get("lost"):
                continue
            if str(rows[i]["kind"]) not in NEW:
                t["Lp"] = -Q_FEAS
            else:
                t["Lp"] = min(float(t["L"]), 0.0) if str(rows[i]["think_end"]) == "budget" else float(t["L"])

    # ── coefficients ──────────────────────────────────────────────────────────────────────────────────────────────
    def _credit(self) -> dict:
        if self.adv_form == "scaledown":
            return super()._credit()
        rows, S = self._tlc["rows"], defaultdict(list)
        for i in self._tlc["paid"]:
            if not rows[i]["tlc"].get("lost"):
                S[rows[i]["uid"]].append(i)
        aret, groups, cell_ret = {}, [], defaultdict(list)
        for uid, ix in S.items():
            t = rows[ix[0]]["tlc"]
            c = int(t["c0"]) + 1
            x = [w_call(c) * rows[i]["tlc"]["Lp"] for i in ix]
            mean = float(np.mean(x))
            a = [v - mean for v in x]
            on = len(ix) >= 2 and max(abs(v) for v in a) > 1e-9
            groups.append({"uid": uid, "slot": int(t["slot"]), "cell": t["cell"], "problem_id": t["problem_id"], "c": c, "n": len(ix), "ix": ix,
                           "designs": sum(1 for i in ix if rows[i]["tlc"].get("valued")), "spread": max(x) - min(x), "on": on,
                           "crossed": sum(1 for i in ix if rows[i]["tlc"].get("feas"))})
            if on:
                aret.update(zip(ix, a))
                cell_ret[t["cell"]].extend(a)
        S_prev, hist = self._scale_prev()
        ranges = {c: float(np.sqrt(np.mean(np.square(v)))) for c, v in cell_ret.items() if len(v) >= SCALE_MIN_ROWS_BRANCH}
        S_used = {**{c: v for c, v in ranges.items() if v > 0.0}, **S_prev}            # a cell without a state seeds itself with this update's RMS
        S_after = dict(S_prev)
        for c, v in ranges.items():
            S_after[c] = float(v) if c not in S_prev else (1.0 - SCALE_BETA) * float(S_prev[c]) + SCALE_BETA * float(v)
        adv, uu = {}, {}
        for g in groups:
            ix = g.pop("ix")
            if not g["on"]:
                continue
            s = float(S_used.get(g["cell"], 0.0))
            xs = [aret[i] / max(s, EPS_SIGMA) if s > 0.0 else aret[i] for i in ix]
            g["clipped"] = 0
            mx = float(np.mean(xs))
            u = {}
            for i in ix:
                bad = str(rows[i]["kind"]) in INVALID or str(rows[i]["think_end"]) == "budget"
                u[i] = -self.u_bad if bad else -self.u_bad * min(1.0, max(0.0, (rows[i]["think_tokens"] - THINK_CAP) / (THINK_BUDGET - THINK_CAP)))
            mu = float(np.mean(list(u.values())))
            for i, z in zip(ix, xs):
                adv[i], uu[i] = z - mx, u[i] - mu
        sig = {"form": "rms", "S_prev": S_prev, "S_used": S_used, "S_after": S_after, "ref": None, "div": dict(S_used), "ranges": ranges,
               "n_contrast": {c: len(v) for c, v in cell_ret.items()}, "clip": {c: {"on": len(cell_ret.get(c, [])), "on_clip": 0} for c in CELLS}}
        hist[str(int(self.global_steps))] = dict(sig, time=time.time())
        try:
            _atomic_json(self.scale_path, hist)
        except OSError as e:
            logger.warning("diag1: scale state not written: %s", e)
        return {"adv": adv, "u": uu, "groups": groups, "scale": sig}

    def _compute_advantage(self, batch: KVBatchMeta, metrics: dict) -> KVBatchMeta:
        """trainer_tlc17.py's, with the anchor rows' family in the row mark."""
        self._join_cache(metrics)
        self._settle(metrics)
        keys, pid = list(batch.keys), batch.partition_id
        pads = [k for k in keys if str(k).startswith("pad")]     # veRL's padding rows copy the first row's fields; their reply is one token
        if pads:
            tq.kv_batch_put(keys=pads, partition_id=pid, fields=TensorDict(
                {ST.FIELD: torch.from_numpy(ST.empty(len(pads)))[:, None, :]}, batch_size=len(pads)))
        data = tq.kv_batch_get(keys=keys, partition_id=pid, select_fields=["response_mask", "responses"])
        nested_mask = data["response_mask"]
        pad = data.to_padded_tensor()
        m, resp = pad["response_mask"].double(), pad["responses"].long()
        N, Ltok = float(m.sum()), m.sum(dim=1)
        rows, cr = self._tlc["rows"], self._credit()
        at = {self._row_i[k]: b for b, k in enumerate(keys) if k in self._row_i}      # row of the update -> row of this batch
        paid = [i for i in self._tlc["paid"] if i in at]
        anc = [i for i in self._tlc["anchors"] if i in at]
        A, W, MK = torch.zeros_like(m), torch.zeros_like(m), torch.zeros_like(m)
        tot = {i: cr["adv"][i] + cr["u"][i] for i in paid if i in cr["adv"]}
        on = [i for i in tot if abs(tot[i]) > EPS]
        Z_pg = max(1.0, float(sum(float(Ltok[at[i]]) for i in on)))
        Z_anc = defaultdict(float)
        for i in anc:
            Z_anc[rows[i]["anchor_fam"]] += float(Ltok[at[i]])
        for i in on:
            A[at[i]] = m[at[i]] * (tot[i] / Z_pg)
            MK[at[i]] = -m[at[i]] * MARK[rows[i]["tlc"]["cell"]]
            W[at[i]] = m[at[i]] * (self.beta_kl / Z_pg)
        for i in anc:
            W[at[i]] = m[at[i]] * (self.beta_anc / max(1.0, Z_anc[rows[i]["anchor_fam"]]))
            MK[at[i]] = m[at[i]] * FAM_MARK[rows[i]["anchor_fam"]]
        out = TensorDict({"advantages": response_to_nested((A * N).float(), nested_mask), "returns": response_to_nested((A * N).float(), nested_mask),
                          "rollout_is_weights": response_to_nested((W * N).float(), nested_mask), "sgo_b": response_to_nested(MK.float(), nested_mask),
                          "sgo_stopw": response_to_nested(torch.zeros_like(m).float(), nested_mask)}, batch_size=len(keys))
        put = tq.kv_batch_put(keys=keys, partition_id=pid, fields=out)
        Z = {"N": N, "Z_pg": Z_pg, "Z_anc": dict(Z_anc)}
        try:
            self._records(cr, tot, paid, anc, at, m, resp, keys, Z, metrics)
            self._sig = self._signals(cr, tot, paid, Z)
        except Exception:                                   # noqa: BLE001  a record must never stop the step
            logger.exception("diag1: records failed")
        fields = list(put.fields) if getattr(put, "fields", None) is not None else None
        return KVBatchMeta(partition_id=pid, keys=keys, tags=list(batch.tags), fields=fields, extra_info=dict(getattr(batch, "extra_info", None) or {}))

    # ── records ───────────────────────────────────────────────────────────────────────────────────────────────────
    def _signals(self, cr, tot, paid, Z) -> dict:
        rows, ended = self._tlc["rows"], self._tlc["ended"]
        out = {"step": int(self.global_steps), "form": self.adv_form, "beta_kl": self.beta_kl, "beta_anc": self.beta_anc, "u_bad": self.u_bad, **Z,
               "scale": {k: cr["scale"].get(k) for k in ("S_used", "ranges", "ref", "n_contrast")}, "cells": {}, "circuits": {},
               "think_budget": self._gpk_rate[0], "think_budget_n": [self._gpk_rate[1], self._gpk_rate[2]]}
        for c in CELLS:
            ix = [i for i in paid if rows[i]["tlc"]["cell"] == c]
            on = [i for i in ix if i in tot]
            bud = [i for i in ix if str(rows[i]["think_end"]) == "budget"]
            x = [abs(cr["adv"][i]) for i in on]
            out["cells"][c] = {"replies": len(ix), "on": len(on), "A_L_abs_mean": float(np.mean(x)) if x else 0.0, "A_L_abs_max": max(x) if x else 0.0,
                               "u_abs_mean": float(np.mean([abs(cr["u"][i]) for i in on])) if on else 0.0,
                               "crossing": sum(1 for i in ix if rows[i]["tlc"].get("feas")), "invalid": sum(1 for i in ix if str(rows[i]["kind"]) in INVALID),
                               "revisit": sum(1 for i in ix if str(rows[i]["kind"]) == "revisit"), "budget": len(bud),
                               "budget_valued": sum(1 for i in bud if rows[i]["tlc"].get("valued")),
                               "budget_crossing": sum(1 for i in bud if rows[i]["tlc"].get("feas")),
                               "clip": cr["scale"]["clip"][c], "chains_ended": sum(1 for e in ended if e["cell"] == c),
                               "chains_feasible": sum(1 for e in ended if e["cell"] == c and e["feas"])}
        for p in sorted({rows[i]["tlc"]["problem_id"] for i in paid if rows[i]["tlc"]["cell"] == T1}):
            ix = [i for i in paid if rows[i]["tlc"]["problem_id"] == p]
            en = [e for e in ended if e["problem_id"] == p]
            fc = [int(e["calls"]) for e in en if e["feas"]]
            out["circuits"][p.replace("T1pub_", "")] = {"replies": len(ix), "crossing": sum(1 for i in ix if rows[i]["tlc"].get("feas")), "chains_ended": len(en),
                                                        "chains_feasible": len(fc), "first_feasible_calls": fc,
                                                        "first_feasible_median": statistics.median(fc) if fc else None}
        return out

    def _update_actor(self, batch: KVBatchMeta, metrics: dict) -> KVBatchMeta:
        step, path = int(self.global_steps), os.path.join(self.dopt_run, "kl_terms.jsonl")
        pos = os.path.getsize(path) if os.path.exists(path) else 0
        out = super()._update_actor(batch, metrics)
        try:
            acc = defaultdict(lambda: [0, 0.0, 0.0])
            if os.path.exists(path):
                with open(path, encoding="utf-8") as f:
                    f.seek(pos)
                    for line in f:
                        r = json.loads(line)
                        if r.get("update") == step:
                            for t, v in r["terms"].items():
                                acc[t] = [a + b for a, b in zip(acc[t], v)]
            N = float(self._sig.get("N") or 0.0) or 1.0
            kl = {t: {"tokens": n, "kl_per_token": s / max(n, 1), "loss": w / N} for t, (n, s, w) in sorted(acc.items())}
            for t, v in kl.items():
                metrics[f"diag/kl_{t}"], metrics[f"diag/kl_loss_{t}"] = v["kl_per_token"], v["loss"]
            rec = dict(self._sig, kl=kl, time=time.strftime("%Y-%m-%dT%H:%M:%S"),
                       **{k.split("/")[1]: float(metrics[k]) for k in ("actor/pg_loss", "actor/kl_loss", "actor/loss", "actor/grad_norm", "actor/lr") if k in metrics})
            with open(os.path.join(self.dopt_run, "diag1_updates.jsonl"), "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            logger.warning("diag1 update %d: %s", step, json.dumps({t: round(v["kl_per_token"], 7) for t, v in kl.items()}))
        except Exception:                                   # noqa: BLE001
            logger.exception("diag1: update record failed")
        return out

    def _save_checkpoint(self):
        super()._save_checkpoint()
        step = int(self.global_steps)
        if step not in self.keep_at:
            return
        src = os.path.join(self.config.trainer.default_local_dir, f"global_step_{step}")
        dst = os.path.join(self.dopt_run, "kept", f"global_step_{step}")
        if os.path.exists(dst):
            return
        n = 0
        for d, _s, fs in os.walk(src):
            t = os.path.join(dst + ".tmp", os.path.relpath(d, src))
            os.makedirs(t, exist_ok=True)
            for x in fs:
                q = os.path.join(t, x)
                if os.path.exists(q):
                    os.remove(q)
                os.link(os.path.join(d, x), q)
                n += 1
        os.replace(dst + ".tmp", dst)
        logger.warning("diag1: checkpoint %d kept (%d files)", step, n)


# ── entry point: TaskRunnerV1 body running DiagTrainerSync ──
@ray.remote
class DiagTaskRunner:
    def __init__(self):
        self.config = None
        self.trainer = None
        self.agent_loop_manager = None

    def init_agent_loop_manager(self):
        from verl.trainer.ppo.v1 import AgentLoopManagerTQ
        from dopt_rl.pool_diag1 import BLOCKS

        class DiagLoopManager(AgentLoopManagerTQ):
            def generate_sequences(self, prompts):
                """AgentLoopManagerTQ.generate_sequences with the update's items split by BLOCKS."""
                if len(prompts) != sum(BLOCKS) or len(self.agent_loop_workers) != len(BLOCKS):
                    raise RuntimeError(f"diag1: {len(prompts)} items for {len(self.agent_loop_workers)} workers, blocks {BLOCKS}")
                ray.get([w.generate_sequences.remote(c) for w, c in zip(self.agent_loop_workers, prompts.split(BLOCKS), strict=True)])

        self.agent_loop_manager = DiagLoopManager.create(
            config=self.config, llm_client=self.trainer.get_llm_client(),
            teacher_client=self.trainer.get_teacher_client(),
            reward_loop_worker_handles=self.trainer.get_reward_handles())

    def run(self, config):
        import dopt_rl.adv      # noqa: F401  registers "dopt_b1" in this process
        from dopt.fmt import MARKER
        from verl.utils.logging_utils import configure_verl_logging
        configure_verl_logging()
        if not os.path.exists(MARKER):
            raise RuntimeError(f"dopt checkout lacks {MARKER} (prompt format v2)")
        assert config.trainer.v1.trainer_mode == "sync", "diag1 runs the V1 sync path"
        config.transfer_queue.enable = True
        pprint(OmegaConf.to_container(config, resolve=True))
        OmegaConf.resolve(config)
        self.config = config
        tq.init(config.transfer_queue)
        succeeded = False
        try:
            self.trainer = DiagTrainerSync(config=config)
            self.trainer.init()
            self.init_agent_loop_manager()
            self.trainer.fit(self.agent_loop_manager)
            succeeded = True
        finally:
            try:
                tracking = getattr(self.trainer, "logger", None)
                if tracking is not None:
                    tracking.finish(exit_code=0 if succeeded else 1)
            finally:
                tq.close()


@hydra.main(config_path="pkg://verl.trainer.config", config_name="ppo_trainer", version_base=None)
def main(config):
    """python -m dopt_rl.trainer_diag1 --config-path=<impl>/configs --config-name=b1_9b_diag1_unpin [overrides]"""
    import dopt_rl.adv      # noqa: F401
    from verl.trainer.main_ppo import run_ppo
    from verl.trainer.ppo.utils import need_critic, need_reference_policy
    from verl.utils.config import validate_config
    from verl.utils.device import auto_set_device
    auto_set_device(config)
    validate_config(config=config, use_reference_policy=need_reference_policy(config),
                    use_critic=need_critic(config))
    OmegaConf.resolve(config)
    run_ppo(config, task_runner_class=DiagTaskRunner)


if __name__ == "__main__":
    main()
