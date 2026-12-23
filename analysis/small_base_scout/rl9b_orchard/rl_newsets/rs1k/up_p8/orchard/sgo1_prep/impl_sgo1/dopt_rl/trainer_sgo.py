"""sgo1 trainer (path stage 13, 12-22; STAGE13_GEMINI_v2.md 3.2-3.6 with the coordinator gate, amendments 1-10).

sgo1L (length repair, STAGE13_LENGTH_GEMINI.md with its coordinator gate of 12-22 23:2x; on top of sgo1b's pooled think
rule; readings in sgo1_prep/SGO1_BUILD.md):
  Part B  u_i keeps only its discrete terms (-0.20 sigma_OPD on budget_any / failed turn / D < 0; the 6,400 -> 8,000 ramp
          is gone). L_len on the think tokens and </think> of the j = 0 target rows, sibling-centred, weight lambda_k from
          the PI rule on the update's pooled budget rate r_k (dopt_rl/sgo_len.py); I_k is saved with each checkpoint
          (global_step_k/sgo_lambda.json) and in <run>/sgo_lambda.json.
  Part C  think Delta of rows without bad_0 minus b_f = its mean over those scored tokens, per family and update;
          bad_0 rows keep min(0, Delta); answer tokens unchanged. sigma_OPD's EMA is fed the RMS of the Delta used.
  Part A  is in harness_worker (the 27B's render x_T); its sentence is written into every sgo_records line.
sgo1L2 (coordinator 12-23 00:30): while the deferred value files arrive, _sgo_early writes the rollout cache and runs
  the 27B pass on every j = 0 target row without a budget turn (a superset of g_eff > 0), then the old-logp and reference
  passes of the kept rows (their set does not depend on R); the stock calls then return at once. Same rows, same calls.

Scope: method and data only. Readings of the spec against the code: sgo1_prep/SGO1_BUILD.md.
Launch (one Orchard node, 4 H100; scripts/sgo_stage_9b.sh starts the two 27B teacher servers first):
  python -m dopt_rl.trainer_sgo --config-path=<impl>/configs --config-name=b1_9b_sgo1

DoptTrainerSync (trainer.py, impl_mfr1) with these steps replaced (V1 sync step, trainer_base.py _step_once):
  _balance_batch       after the rollout: per start s_k and sibling i the window's R_i, D_i (agent_loop.py / sgo_value.py),
                       model failure (any turn ended at the think budget, refused, malformed or unfinished: R_i = 0),
                       g_{-i} = clip((R_T - mean of the other valued siblings' R) / R_T, 0, 1), g_eff = 0 on budget_any,
                       bad_0 (turn 0 refused / malformed / unfinished, or D_i < 0), win_clean (R_i >= R_T, D_i = 0, no
                       failure, longest think <= 6,400); the teacher pass (teacher_worker.py) on the j = 0 rows with
                       g_eff > 0; kept rows: the j = 0 row of every target trajectory and every anchor reply; the
                       sampler's retirements (a retirable start whose four siblings all reached R_T); progress.jsonl.
  _compute_old_log_prob / _compute_ref_log_prob
                       the stock passes (log-probs at T = 1, no penalty: amendment 3), plus the </think> log-prob the
                       wrapped forward returns (losses_sgo.py), stored as old_stop_lp / ref_stop_lp.
  _compute_advantage   the per-token coefficients of losses_sgo.py's dopt_sgo loss (module docstring there):
       OPD answer   t in A_i (after </think>, the closing EOS excluded): c = g_eff Delta_ans / Z_OPD on log pi,
                    Delta_ans = lp_T - lp_theta; bad_0: min(0, .), win_clean: max(0, .)
       OPD think    t in Z_i, position <= 6,400: c = g_eff Delta_think / Z_OPD on log pi^cont = log pi - log(1 - p_stop),
                    Delta_think = (lp_T - log(1 - p_T)) - (lp_theta - log(1 - p_theta)); bad_0: min(0, .) (amendment 2)
       scored tokens: forecast sentences (sgo_forecast.py) and ids >= 248,044 are not scored; every scored token has
                    weight 1 and Z_OPD = scored tokens of the non-budget target rows (amendment 1)
       L_val        u_tilde_i / (|G| L_i) on log pi of every response token; u_i = -0.20 sigma_OPD on budget_any, a refused /
                    malformed / unfinished turn or D_i < 0, else -0.20 sigma_OPD x clip((T_max - 6,400) / 1,600, 0, 1);
                    u_tilde = u - mean over the start's siblings; sigma_OPD = EMA .2 of the RMS of the scored Delta
       L_KL-tgt     beta .05 / Z_tgt per target token (veRL low_var_kl, kl_loss_coef 1, weight in rollout_is_weights)
       L_stop       beta .05 / |G| x Bern-KL(p_theta || p_ref) on every think position and the sampled </think>
       L_KL-anc     beta_anc .50 / Z_f per anchor token, f in {T2pub, T3}
       every coefficient x N (the update's response tokens: veRL's token-mean divides by N).
  records (amendment 7): <run>/sgo_records.jsonl per update (Delta mean / RMS think and answer per family, raw and
       clamped; KL per family and per anchor family; p_stop shift; g per cell; think length per family; teacher pass
       counts and times); <run>/anchor_texts/step<k>.jsonl (the anchor replies).
Stops: progress.jsonl (mode gpg_sgo1) carries "progress" = the stratum-balanced mean over T4 and T1pub of
v = (R_i + D_i) / R_T on the fixed-half starts, and "think_budget" = one rate over all replies of the update (every
executed target turn plus every anchor reply; sgo1b, coordinator 12-22 20:35), with the target, anchor and per-cell rates
beside it; scripts/sgo_stage_9b.sh runs progress_rule.py (window 16) and the .15 rule on them.
"""
from __future__ import annotations

import json
import logging
import math
import os
import time
from collections import defaultdict
from pprint import pprint
from typing import Dict, List, Optional

import hydra
import numpy as np
import ray
import torch
import transfer_queue as tq
from omegaconf import OmegaConf
from tensordict import TensorDict
from transfer_queue import KVBatchMeta

from verl.trainer.ppo.v1.trainer_sync import PPOTrainerSync
from verl.utils.debug import marked_timer
from verl.workers.utils.padding import response_from_nested, response_to_nested

from dopt_rl.trainer import DoptTrainerSync, _atomic_json, _extra_fields, _patch_deferred, _row_table

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "INFO"))

INVALID = frozenset({"refused", "malformed", "unfinished"})   # = dopt_rl.reward.INVALID
THINK_CAP = 6400                   # OPD on think positions <= 6,400 (DAPO L_max - L_max / 5)
THINK_BUDGET = 8000
VOCAB_SHARED = 248044              # ids >= this are not scored (3.2 item 3)
U_BAD = 0.20                       # |U_bad| = 0.20 sigma_OPD
SIGMA_BETA = 0.2
EARLY_PASSES = True               # sgo1L2: teacher / old-logp / reference passes during the value wait (_sgo_early)
BETA_KL = 0.05
BETA_ANC = 0.50
STEP_MARK = "sgo1"


def _fam(fid: Optional[str]) -> str:
    return str(fid or "")


class SgoTrainerSync(DoptTrainerSync):

    def __init__(self, config):
        super().__init__(config)
        d = config.get("dopt", None) or {}
        s = d.get("sgo", None) or {}
        self.beta_kl = float(s.get("beta_kl", BETA_KL))
        self.beta_anc = float(s.get("beta_anc", BETA_ANC))
        self.u_bad = float(s.get("u_bad", U_BAD))
        self.sig_path = os.path.join(self.dopt_run, "sgo_sigma.json")
        self.sigma = None
        if os.path.exists(self.sig_path):
            with open(self.sig_path, encoding="utf-8") as f:
                self.sigma = json.load(f).get("sigma")
        from dopt_rl import teacher_worker as TW
        self.teacher = TW.from_env()
        if self.teacher is None:
            raise RuntimeError("sgo1: DOPT_SGO_TEACHER_URLS unset (scripts/sgo_stage_9b.sh starts the 27B servers)")
        self.stop_id = int(os.environ["DOPT_SGO_STOP_ID"])
        self.eos_ids = {int(x) for x in os.environ.get("DOPT_SGO_EOS_IDS", "").split(",") if x}
        self._piece: Dict[int, str] = {}
        self._sgo_rows: Dict[str, dict] = {}
        self._sgo_T: Dict[str, dict] = {}
        self._sgo_rec: dict = {}
        os.makedirs(os.path.join(self.dopt_run, "anchor_texts"), exist_ok=True)

    # ── helpers ───────────────────────────────────────────────────────────────────────────────────────────────────
    def _pieces(self, ids: List[int]) -> List[str]:
        out = []
        for t in ids:
            p = self._piece.get(t)
            if p is None:
                p = self.tokenizer.decode([int(t)], skip_special_tokens=False, clean_up_tokenization_spaces=False)
                self._piece[t] = p
            out.append(p)
        return out

    def _fc_mask(self, fam: str, ids: List[int]) -> List[int]:
        """1 per token outside the forecast sentences of the text these ids decode to (sgo_forecast.py), else 0."""
        from dopt_rl.sgo_forecast import forecast_char_spans
        ps = self._pieces(ids)
        text = "".join(ps)
        spans = forecast_char_spans(fam, text)
        m = [1] * len(ids)
        if not spans:
            return m
        pos = 0
        for i, p in enumerate(ps):
            a, b = pos, pos + len(p)
            pos = b
            if any(a < hi and b > lo for lo, hi in spans):
                m[i] = 0
        return m

    def _teacher_cache(self) -> str:
        return os.path.join(self.dopt_run, "rollout_cache", f"teacher_step{int(self.global_steps)}.pt")

    # ── 1. gate, teacher pass, kept rows ──────────────────────────────────────────────────────────────────────────
    def _balance_batch(self, batch: KVBatchMeta, metrics, logging_prefix="global_seqlen", keep_minibatch=False):
        keys, tags = list(batch.keys), list(batch.tags)
        if not keys:
            raise RuntimeError("no rows in this update: every session returned no decision")
        pid = batch.partition_id
        efs = _extra_fields(pid, keys)
        pending = any((e.get("dopt") or {}).get("defer") for e in efs)
        self._early = None
        cache_saved = False
        if pending and EARLY_PASSES and not getattr(self, "_cached_step", False):
            # sgo1L2: the passes that do not read the values run while the value files arrive
            try:
                cache_saved = self._sgo_early(pid, keys, tags, efs, batch, metrics)
            except Exception:                               # noqa: BLE001  the stock order runs instead
                logger.exception("sgo1L2: early passes failed; the old-logp / ref / teacher passes run after the values")
                self._early = None
        if pending:
            _patch_deferred(efs, metrics)
        rows = _row_table(keys, efs)
        for r, e in zip(rows, efs):
            d = e.get("dopt") or {}
            r.update({"sgo": d.get("sgo"), "sgo_val": d.get("sgo_val"), "x_T": d.get("x_T"),
                      "kind": d.get("kind"), "think_tokens": int(d.get("think_tokens") or 0),
                      "anchor_key": None})
        if not getattr(self, "_cached_step", False) and not cache_saved:
            self._save_rollout_cache(pid, keys, tags)       # a crash after this point reuses the rollout

        # trajectories of the target starts; anchors
        traj: Dict[tuple, List[int]] = defaultdict(list)
        anchors: List[int] = []
        for i, r in enumerate(rows):
            if str(r["uid"]).startswith("pad"):
                continue
            if r.get("kl_anchor"):
                anchors.append(i)
            elif r.get("sgo"):
                traj[(r["uid"], r["sess"])].append(i)
        T: Dict[tuple, dict] = {}
        for k, ix in traj.items():
            ix.sort(key=lambda i: int(rows[i]["j"]))
            f = rows[ix[0]]
            if int(f["j"]) != 0:
                continue
            sg = f["sgo"] or {}
            budget_any = any(str(rows[i]["think_end"]) == "budget" for i in ix)
            fail_any = any(str(rows[i]["kind"]) in INVALID for i in ix)
            pv = bool(f.get("pv"))
            D = float(f.get("D") or 0.0) if pv else 0.0
            R = float(f.get("Gp") or 0.0) if pv else 0.0
            if budget_any or fail_any:
                R = 0.0                                      # model-failure override (3.3 item 2)
            valued = pv or budget_any or fail_any
            tmax = max(int(rows[i]["think_tokens"]) for i in ix)
            RT = float(sg["R_T"])
            T[k] = {"key": f["key"], "uid": k[0], "sess": k[1], "cell": sg["cell"], "half": sg["half"], "R_T": RT,
                    "fam": _fam(f["family_id"]), "prefix_id": f["prefix_id"], "R": R, "D": D, "valued": valued,
                    "pv": pv, "budget_any": budget_any, "fail_any": fail_any, "turns": len(ix), "tmax": tmax,
                    "bad0": str(f["kind"]) in INVALID or D < 0.0,
                    "win_clean": pv and R >= RT and D == 0.0 and not fail_any and not budget_any and tmax <= THINK_CAP,
                    # sgo1L Part B: the 6,400 -> 8,000 overlong ramp leaves u_i; the discrete terms stay
                    "ufrac": 1.0 if (budget_any or fail_any or D < 0.0) else 0.0,
                    "x_T": f.get("x_T"), "sgo_val": f.get("sgo_val")}
        by_uid: Dict[str, List[tuple]] = defaultdict(list)
        for k in T:
            by_uid[k[0]].append(k)
        retire = []
        for u, ks in by_uid.items():
            for k in ks:
                oth = [T[m]["R"] for m in ks if m != k and T[m]["valued"]]
                t = T[k]
                g = 0.0 if not oth else min(1.0, max(0.0, (t["R_T"] - float(np.mean(oth))) / t["R_T"]))
                t["g"] = g
                t["g_eff"] = 0.0 if t["budget_any"] else g
            t0 = T[ks[0]]
            if (t0["half"] == "retirable" and len(ks) >= 4 and all(T[m]["pv"] for m in ks)
                    and all(T[m]["R"] >= T[m]["R_T"] for m in ks)):
                retire.append(t0["prefix_id"])
        # anchor family of each anchor row
        for i in anchors:
            rows[i]["anchor_fam"] = "T3" if _fam(rows[i]["family_id"]) == "T3" else "T2pub"

        # teacher pass on the j = 0 rows with g_eff > 0
        score = [t for t in T.values() if t["g_eff"] > 0.0]
        self._sgo_T = {}
        tm = {"teacher/rows": float(len(score))}
        cpath = self._teacher_cache()
        if getattr(self, "_cached_step", False) and os.path.exists(cpath):
            self._sgo_T = torch.load(cpath, weights_only=False)
            tm["teacher/cached"] = 1.0
        elif score:
            # sgo1L2: the early pass scored every j = 0 target row without a budget turn (a superset of g_eff > 0:
            # g_eff = 0 on budget_any whatever R is); the rows used are the g_eff > 0 ones, as before
            early_T = (self._early or {}).get("T") or {}
            if self._early is not None:
                tm.update(self._early.get("tm") or {})
                tm["teacher/rows_scored"] = float(len(early_T))
            miss = [t for t in score if t["key"] not in early_T]
            self._sgo_T = {t["key"]: early_T[t["key"]] for t in score if t["key"] in early_T}
            if miss:
                res, tm2 = self._teacher_score(pid, [t["key"] for t in miss], [t["x_T"] for t in miss])
                self._sgo_T.update(res)
                tm.update({(k + "_late" if self._early is not None else k): v for k, v in tm2.items()})
            tm["teacher/failed"] = float(sum(1 for t in score if not (self._sgo_T.get(t["key"]) or {}).get("ok")))
            try:
                os.makedirs(os.path.dirname(cpath), exist_ok=True)
                torch.save(self._sgo_T, cpath + ".tmp")
                os.replace(cpath + ".tmp", cpath)
            except OSError as e:
                logger.warning("sgo1: teacher cache not written: %s", e)
        metrics.update(tm)

        # sampler: retirements, next draw
        ds = getattr(self, "train_dataset", None)
        if ds is not None and hasattr(ds, "end_update"):
            metrics.update(ds.end_update(retire))
            metrics.update(ds.stats())

        # kept rows: j = 0 of every target trajectory, every anchor reply
        keep_keys = {t["key"] for t in T.values()} | {rows[i]["key"] for i in anchors}
        keep = [i for i, k in enumerate(keys) if k in keep_keys]
        self._sgo_rows = {}
        for t in T.values():
            self._sgo_rows[t["key"]] = {"kind": "target", **{k: v for k, v in t.items() if k not in ("x_T",)}}
        for i in anchors:
            self._sgo_rows[rows[i]["key"]] = {"kind": "anchor", "fam": rows[i]["anchor_fam"],
                                              "think_end": rows[i]["think_end"], "uid": rows[i]["uid"],
                                              "prefix_id": rows[i]["prefix_id"]}
        # sgo1L: think lengths of j = 0 and j >= 1 turns of the target trajectories (gate 5), per family
        lens = defaultdict(list)
        for k, ix in traj.items():
            if k not in T:
                continue
            for i in ix:
                lens[(T[k]["fam"], "j0" if int(rows[i]["j"]) == 0 else "j1+")].append(
                    (int(rows[i]["think_tokens"]), str(rows[i]["think_end"]) == "budget"))
        self._sgo_lenrec = {f"{f}|{j}": {"n": len(v), "mean": float(np.mean([z for z, _ in v])),
                                         "median": float(np.median([z for z, _ in v])),
                                         "budget": int(sum(1 for _, b in v if b))}
                            for (f, j), v in sorted(lens.items())}
        # sgo1L Part B: r_k (the stop rule's pooled rate) and lambda_k, before the backward pass of this update
        self._sgo_lambda_update(self._pooled_rate(rows, anchors)[0], metrics)
        self._sgo_progress(T, rows, anchors, metrics)
        try:                                                # token counts of the phases (scripts/phase_times_sgo.py)
            rm = tq.kv_batch_get(keys=keys, partition_id=pid, select_fields=["response_mask"])["response_mask"]
            rlen = (rm.offsets().diff() if rm.is_nested else torch.full((len(keys),), rm.shape[1])).tolist()
            plen = [int(r.get("prompt_len") or 0) for r in rows]
            ks = set(keep)
            metrics["sgo/gen_resp_tokens"] = float(sum(rlen))
            metrics["sgo/gen_rows"] = float(len(keys))
            metrics["sgo/total_tokens"] = float(sum(plen[i] + rlen[i] for i in ks))
            metrics["sgo/kept_resp_tokens"] = float(sum(rlen[i] for i in ks))
        except Exception:                                   # noqa: BLE001  a metric must never stop the step
            logger.exception("sgo1: token counts failed")
        self._dopt_skip_update = not keep
        if not keep:
            keep = [0]
        keep_set = set(keep)
        drop = [keys[i] for i in range(len(keys)) if i not in keep_set]
        if drop:
            tq.kv_clear(keys=drop, partition_id=pid)
        new = KVBatchMeta(partition_id=pid, keys=[keys[i] for i in keep], tags=[tags[i] for i in keep],
                          extra_info=dict(getattr(batch, "extra_info", None) or {}))
        metrics.update({"dopt/rows_trained": 0 if self._dopt_skip_update else len(keep),
                        "sgo/target_rows": float(len(T)), "sgo/anchor_rows": float(len(anchors))})
        self._dopt_contrast = len(T)
        if self._early is not None:
            if set(new.keys) == self._early["keys"] and not self._dopt_skip_update:
                metrics["sgo/early_used"] = 1.0
                return self._early["batch"]                 # balanced, old-logp and reference passes done
            logger.error("sgo1L2: kept rows differ from the early passes' rows; the passes run again on the kept rows")
            self._early = None
        return PPOTrainerSync._balance_batch(self, new, metrics, logging_prefix=logging_prefix,
                                             keep_minibatch=keep_minibatch)

    # ── sgo1L2: the passes that do not read the values, run during the value wait ──────────────────────────────
    def _teacher_score(self, pid: str, sk: List[str], xts: List) -> tuple:
        """The 27B pass on rows sk with their x_T (unchanged scoring call); ({key: output}, timing metrics)."""
        tm, res = {}, {}
        if not sk:
            return res, tm
        data = tq.kv_batch_get(keys=sk, partition_id=pid, select_fields=["prompts", "responses"])
        P = [x.tolist() for x in data["prompts"].unbind()]
        Y = [x.tolist() for x in data["responses"].unbind()]
        req = [{"x_S": p, "x_T": list(x or []), "y": y} for p, y, x in zip(P, Y, xts)]
        t1 = time.time()
        tm["teacher/wake_s"] = self.teacher.wake()
        t2 = time.time()
        try:
            out = self.teacher.score(req)
        finally:
            tm["teacher/sleep_s"] = self.teacher.sleep()
        tm["teacher/score_s"] = time.time() - t2
        tm["teacher/total_s"] = time.time() - t1
        tm["teacher/tokens"] = float(sum(len(r["x_T"]) + len(r["y"]) for r in req))
        for k, o in zip(sk, out):
            res[k] = o
            if not o["ok"]:
                logger.warning("sgo1 teacher: row %s not scored: %s", k, o.get("error"))
        return res, tm

    def _sgo_early(self, pid: str, keys: List[str], tags: List[dict], efs: List[dict], batch: KVBatchMeta,
                   metrics: dict) -> bool:
        """sgo1L2 (coordinator 12-23 00:30): while the deferred value files arrive (_patch_deferred), run what does not
        read them: the rollout cache, the balance of the kept rows (j = 0 of every target trajectory and every anchor
        reply: the kept set does not depend on R), the 27B pass on every j = 0 target row without a budget turn, the
        old-logp pass and the reference pass of the kept rows. Same calls, same rows, same order (teacher, old, ref) as
        after the wait; the stock calls then return at once. Returns whether the rollout cache was written."""
        t0 = time.time()
        self._save_rollout_cache(pid, keys, tags)           # the extra fields as handed back; a resume re-reads the
        metrics["sgo/early_cache_s"] = time.time() - t0     # value files (_patch_deferred), which stay on disk
        rows = _row_table(keys, efs)
        traj: Dict[tuple, List[int]] = defaultdict(list)
        anc: List[int] = []
        for i, (r, e) in enumerate(zip(rows, efs)):
            if str(r["uid"]).startswith("pad"):
                continue
            if r.get("kl_anchor"):
                anc.append(i)
            elif (e.get("dopt") or {}).get("sgo"):
                traj[(r["uid"], r["sess"])].append(i)
        j0, tsc = [], []
        for k, ix in traj.items():
            ix.sort(key=lambda i: int(rows[i]["j"]))
            if int(rows[ix[0]]["j"]) != 0:
                continue
            j0.append(ix[0])
            if not any(str(rows[i]["think_end"]) == "budget" for i in ix):
                tsc.append(ix[0])
        keep = sorted(set(j0) | set(anc))
        if not keep:
            return True
        new = KVBatchMeta(partition_id=pid, keys=[keys[i] for i in keep], tags=[tags[i] for i in keep],
                          extra_info=dict(getattr(batch, "extra_info", None) or {}))
        bal = PPOTrainerSync._balance_batch(self, new, metrics, logging_prefix="global_seqlen")
        t1 = time.time()
        res, tm = self._teacher_score(pid, [keys[i] for i in tsc], [(efs[i].get("dopt") or {}).get("x_T") for i in tsc])
        metrics["sgo/early_teacher_s"] = time.time() - t1
        t2 = time.time()
        b = self._compute_old_log_prob(bal, metrics)
        metrics["sgo/early_old_s"] = time.time() - t2
        t3 = time.time()
        if self.use_reference_policy:
            b = self._compute_ref_log_prob(b, metrics)
        metrics["sgo/early_ref_s"] = time.time() - t3
        metrics["sgo/early_total_s"] = time.time() - t0
        self._early = {"batch": b, "keys": set(new.keys), "T": res, "tm": tm, "old": True,
                       "ref": bool(self.use_reference_policy)}
        return True

    @staticmethod
    def _pooled_rate(rows: List[dict], anchors: List[int]) -> tuple:
        """sgo1b (coordinator 12-22 20:35, over spec 3.6 rule 2): ONE rate over all replies of the update, every executed
        target turn plus every anchor reply; (rate, budget replies, replies, per-cell [budget, n])."""
        tgt_rows = [r for r in rows if r.get("sgo") and not str(r["uid"]).startswith("pad")]
        n_all = len(tgt_rows) + len(anchors)
        n_bud = (sum(1 for r in tgt_rows if str(r["think_end"]) == "budget")
                 + sum(1 for i in anchors if str(rows[i]["think_end"]) == "budget"))
        cells = defaultdict(lambda: [0, 0])
        for r in tgt_rows:
            c = cells[str((r.get("sgo") or {}).get("cell"))]
            c[0] += int(str(r["think_end"]) == "budget")
            c[1] += 1
        for i in anchors:
            c = cells["anchor|" + str(rows[i].get("anchor_fam"))]
            c[0] += int(str(rows[i]["think_end"]) == "budget")
            c[1] += 1
        return (n_bud / n_all if n_all else 0.0), n_bud, n_all, cells

    # ── sgo1L Part B: the dual state I_k, lambda_k (STAGE13_LENGTH_GEMINI.md 3.2 item 1) ─────────────────────────
    def _ckpt_dir(self, step: int) -> str:
        return os.path.join(str(self.config.trainer.default_local_dir), f"global_step_{int(step)}")

    def _sgo_lambda_update(self, r_k: float, metrics: dict) -> None:
        """I_k, lambda_k of this update from I_{k-1}: global_step_{k-1}/sgo_lambda.json (saved with that checkpoint, so
        a resume keeps it), else the run's sgo_lambda.json history, else I_0 at k = 1. Recomputing a step (a resumed
        or cached update) gives the same values."""
        from dopt_rl import sgo_len as SL
        k = int(self.global_steps)
        hist_path = os.path.join(self.dopt_run, "sgo_lambda.json")
        hist = {}
        if os.path.exists(hist_path):
            with open(hist_path, encoding="utf-8") as f:
                hist = json.load(f)
        prev, src = None, None
        if k <= 1:
            prev, src = SL.I_0, "I_0"
        else:
            p = os.path.join(self._ckpt_dir(k - 1), "sgo_lambda.json")
            if os.path.exists(p):
                with open(p, encoding="utf-8") as f:
                    prev, src = float(json.load(f)["I"]), p
            elif str(k - 1) in hist:
                prev, src = float(hist[str(k - 1)]["I"]), hist_path
        if prev is None:
            raise RuntimeError(f"sgo1L: I_{k - 1} not found (checkpoint {self._ckpt_dir(k - 1)} or {hist_path})")
        i_k, lam = SL.lambda_step(prev, r_k)
        self._lam = {"step": k, "r_k": float(r_k), "I_prev": float(prev), "I": i_k, "lambda": lam, "I_prev_from": src,
                     "r_star": SL.R_STAR, "K_p": SL.K_P, "eta_I": SL.ETA_I, "lambda_max": SL.LAMBDA_MAX, "z0": SL.Z0}
        hist[str(k)] = self._lam
        _atomic_json(hist_path, hist)
        metrics.update({"sgo/len_r_k": float(r_k), "sgo/len_I": i_k, "sgo/len_lambda": lam})

    def _save_checkpoint(self):
        """sgo1L: the dual state of this update goes into global_step_k (written before the weights, so the run's Drive
        copy of the step, which starts when the tracker moves, holds it)."""
        lam = getattr(self, "_lam", None)
        if lam and int(lam.get("step", -1)) == int(self.global_steps):
            d = self._ckpt_dir(self.global_steps)
            os.makedirs(d, exist_ok=True)
            _atomic_json(os.path.join(d, "sgo_lambda.json"), lam)
        super()._save_checkpoint()

    def _sgo_progress(self, T: Dict[tuple, dict], rows: List[dict], anchors: List[int], metrics: dict) -> None:
        """progress.jsonl: v on the fixed-half starts (stratum-balanced over T4 / T1pub) and the think-budget rate."""
        try:
            by = defaultdict(list)
            for t in T.values():
                if t["half"] == "fixed" and t["valued"]:
                    by[t["fam"]].append((t["R"] + t["D"]) / t["R_T"])
            fam_means = {f: float(np.mean(v)) for f, v in by.items() if v}
            tgt_rows = [r for r in rows if r.get("sgo") and not str(r["uid"]).startswith("pad")]
            rate_t = (sum(1 for r in tgt_rows if str(r["think_end"]) == "budget") / len(tgt_rows)) if tgt_rows else 0.0
            rate_a = (sum(1 for i in anchors if str(rows[i]["think_end"]) == "budget") / len(anchors)) if anchors else 0.0
            rate_all, n_bud, n_all, cells = self._pooled_rate(rows, anchors)
            rec = {"time": time.time(), "mode": "gpg_sgo1", "step": int(getattr(self, "global_steps", 0)),
                   "rows": len(rows), "fixed_trajectories": int(sum(len(v) for v in by.values())),
                   "progress": float(np.mean(list(fam_means.values()))) if fam_means else None,
                   "by_family": fam_means, "strata": len(fam_means),
                   "think_budget": rate_all, "think_budget_n": [n_bud, n_all],
                   "think_budget_target": rate_t, "think_budget_anchor": rate_a,
                   "think_budget_by_cell": {k: [v[0], v[1], v[0] / v[1]] for k, v in sorted(cells.items())},
                   "sgo_len": dict(getattr(self, "_lam", None) or {})}
            metrics["dopt/progress_fixed"] = rec["progress"] if rec["progress"] is not None else float("nan")
            metrics["sgo/think_budget_target"] = rate_t
            metrics["sgo/think_budget_anchor"] = rate_a
            metrics["sgo/think_budget_all"] = rate_all
            run =os.environ.get("DOPT_B1_RUN")
            if run:
                with open(os.path.join(run, "progress.jsonl"), "a") as fh:
                    fh.write(json.dumps(rec) + "\n")
            self._sgo_rec = {"progress": rec}
        except Exception:                                   # noqa: BLE001  the record must never stop training
            logger.exception("sgo1: progress record failed")

    # ── 2. the stop log-probs of the old and reference passes ────────────────────────────────────────────────────
    def _stop_copy(self, batch: KVBatchMeta, dst: str) -> None:
        data = tq.kv_batch_get(keys=list(batch.keys), partition_id=batch.partition_id,
                               select_fields=["stop_log_probs", "response_mask"])
        data[dst] = response_from_nested(data.pop("stop_log_probs"), data["response_mask"])
        tq.kv_batch_put(keys=list(batch.keys), partition_id=batch.partition_id, fields=data.select(dst))

    def _compute_old_log_prob(self, batch: KVBatchMeta, metrics: dict) -> KVBatchMeta:
        e = getattr(self, "_early", None)
        if e is not None and e.get("old"):                 # sgo1L2: done in _sgo_early on these rows
            e["old"] = False
            return batch
        out = super()._compute_old_log_prob(batch, metrics)
        self._stop_copy(batch, "old_stop_lp")
        return out

    def _compute_ref_log_prob(self, batch: KVBatchMeta, metrics: dict) -> KVBatchMeta:
        e = getattr(self, "_early", None)
        if e is not None and e.get("ref"):                 # sgo1L2: done in _sgo_early on these rows
            e["ref"] = False
            return batch
        out = super()._compute_ref_log_prob(batch, metrics)
        self._stop_copy(batch, "ref_stop_lp")
        return out

    # ── 3. coefficients ───────────────────────────────────────────────────────────────────────────────────────────
    def _compute_advantage(self, batch: KVBatchMeta, metrics: dict) -> KVBatchMeta:
        keys = list(batch.keys)
        pid = batch.partition_id
        data = tq.kv_batch_get(keys=keys, partition_id=pid,
                               select_fields=["response_mask", "old_log_probs", "old_stop_lp", "ref_log_prob",
                                              "ref_stop_lp", "responses"])
        nested_mask = data["response_mask"]
        pad = data.to_padded_tensor()
        m = pad["response_mask"].double()
        Bn, L = m.shape
        N = float(m.sum())
        lp = pad["old_log_probs"].double()
        sp = torch.clamp(pad["old_stop_lp"].double(), max=0.0)
        rlp = pad["ref_log_prob"].double()
        rsp = torch.clamp(pad["ref_stop_lp"].double(), max=0.0)
        resp = pad["responses"].long()
        A = torch.zeros_like(m)
        Bc = torch.zeros_like(m)
        S = torch.zeros_like(m)
        W = torch.zeros_like(m)
        info = [self._sgo_rows.get(k) for k in keys]
        tgt = [i for i, x in enumerate(info) if x and x["kind"] == "target"]
        anc = [i for i, x in enumerate(info) if x and x["kind"] == "anchor"]
        G = max(1, len(tgt))
        Ltok = m.sum(dim=1)

        def log1m(lpv):
            p = torch.exp(lpv).clamp(max=1.0 - 1e-6)
            return torch.log1p(-p)

        # spans and scored tokens of the target rows
        span = {}
        Z = 0.0
        for i in tgt:
            n = int((m[i] > 0).nonzero().max().item()) + 1 if bool((m[i] > 0).any()) else 0
            ids = resp[i, :max(n, 1)].tolist()
            tc = next((p for p, t in enumerate(ids) if t == self.stop_id), None)
            if tc is None:
                tc = n
            ans_end = n - 1 if (n > 0 and ids[n - 1] in self.eos_ids) else n
            x = info[i]
            fm_t = self._fc_mask(x["fam"], ids[:tc])
            fm_a = self._fc_mask(x["fam"], ids[tc + 1:ans_end]) if tc + 1 < ans_end else []
            th = [p for p in range(min(tc, THINK_CAP)) if m[i, p] > 0 and fm_t[p] and ids[p] < VOCAB_SHARED]
            an = [p for p in range(tc + 1, ans_end) if m[i, p] > 0 and fm_a[p - tc - 1] and ids[p] < VOCAB_SHARED]
            span[i] = {"tc": tc, "n": n, "th": th, "an": an, "fc_masked": int(len(fm_t) - sum(fm_t) + len(fm_a) - sum(fm_a))}
            if not x["budget_any"]:
                Z += len(th) + len(an)
        Z = max(Z, 1.0)

        # Delta of every scored token (pass 1)
        from dopt_rl import sgo_len as SL
        d_raw = defaultdict(list)
        d_clp = defaultdict(list)
        d_pos = defaultdict(list)                           # gate 5: raw think Delta by think position, per family
        sc_all = []
        opd_rows = 0
        dth: Dict[int, list] = {}
        dan: Dict[int, list] = {}
        for i in tgt:
            x = info[i]
            o = self._sgo_T.get(keys[i])
            if x["g_eff"] <= 0.0 or not o or not o.get("ok"):
                continue
            opd_rows += 1
            lpT = o["lp"]
            psT = o["pstop"]
            sp_i = span[i]
            dth[i], dan[i] = [], []
            for p in sp_i["th"]:
                if p >= len(lpT) or not math.isfinite(lpT[p]):
                    continue
                pt = min(float(psT[p]), 1.0 - 1e-6)
                dl = (lpT[p] - math.log1p(-pt)) - (float(lp[i, p]) - float(log1m(sp[i, p])))
                d_raw[(x["fam"], "think")].append(dl)
                for lo, hi in SL.POS_BINS:
                    if lo <= p < hi:
                        d_pos[f"{x['fam']}|{lo}-{hi}"].append(dl)
                dth[i].append((p, dl))
            for p in sp_i["an"]:
                if p >= len(lpT) or not math.isfinite(lpT[p]):
                    continue
                dl = lpT[p] - float(lp[i, p])
                d_raw[(x["fam"], "answer")].append(dl)
                dan[i].append((p, dl))
        # sgo1L Part C (gate 1): b_f = mean Delta over the scored think tokens of the rows without bad_0, per family and
        # update (a constant: no gradient); those tokens get Delta - b_f; bad_0 rows keep min(0, Delta) uncentred; answer
        # tokens are not centred and keep their clamps
        bsum = defaultdict(lambda: [0.0, 0])
        for i, v in dth.items():
            if not info[i]["bad0"]:
                bs = bsum[info[i]["fam"]]
                bs[0] += sum(dl for _, dl in v)
                bs[1] += len(v)
        b_f = {f: (s / n if n else 0.0) for f, (s, n) in bsum.items()}
        # the OPD coefficients (pass 2)
        A_opd = torch.zeros_like(m)
        for i, v in dth.items():
            x = info[i]
            for p, dl in v:
                dl = min(0.0, dl) if x["bad0"] else dl - b_f.get(x["fam"], 0.0)
                d_clp[(x["fam"], "think")].append(dl)
                sc_all.append(dl)
                c = x["g_eff"] * dl / Z
                A_opd[i, p] += c
                Bc[i, p] -= c
        for i, v in dan.items():
            x = info[i]
            for p, dl in v:
                if x["bad0"]:
                    dl = min(0.0, dl)
                elif x["win_clean"]:
                    dl = max(0.0, dl)
                d_clp[(x["fam"], "answer")].append(dl)
                sc_all.append(dl)
                A_opd[i, p] += x["g_eff"] * dl / Z
        A += A_opd

        # sigma_OPD (EMA .2 of the RMS of the Delta actually used: centred / clamped; the first update starts it)
        rms = float(np.sqrt(np.mean(np.square(sc_all)))) if sc_all else None
        if rms is not None:
            self.sigma = rms if self.sigma is None else (1.0 - SIGMA_BETA) * float(self.sigma) + SIGMA_BETA * rms
            try:
                _atomic_json(self.sig_path, {"sigma": self.sigma, "step": int(self.global_steps), "rms": rms})
            except OSError as e:
                logger.warning("sgo1: sigma not written: %s", e)
        sig = float(self.sigma) if self.sigma is not None else 0.0

        # L_val: u_tilde_i / (|G| L_i) on every response token
        u = {i: -self.u_bad * sig * float(info[i]["ufrac"]) for i in tgt}
        grp = defaultdict(list)
        for i in tgt:
            grp[info[i]["uid"]].append(i)
        ut = {}
        A_val = torch.zeros_like(m)
        for g_, ix in grp.items():
            mu = float(np.mean([u[i] for i in ix]))
            for i in ix:
                ut[i] = u[i] - mu
                if float(Ltok[i]) > 0:
                    A_val[i] += m[i] * (ut[i] / (G * float(Ltok[i])))
        A += A_val

        # sgo1L Part B: L_len = -(lambda_k sigma_OPD / |G|) sum_i (l~_i / max(|T_i|, 1)) sum_{t in T_i} log pi(y_t), T_i = the
        # j = 0 row's think positions and its </think> when closed; e_i = 1 on budget_any or bad_0, else
        # max(0, z_i - z_0) / (L_max - z_0) with z_i the row's think length; l~_i = -(e_i - mean of e over its group)
        lam = float((getattr(self, "_lam", None) or {}).get("lambda", 0.0))
        if int((getattr(self, "_lam", None) or {}).get("step", -1)) != int(self.global_steps):
            raise RuntimeError("sgo1L: lambda_k of this update was not computed")
        A_len = torch.zeros_like(m)
        e = {}
        for i in tgt:
            x = info[i]
            z = int(span[i]["tc"])
            e[i] = 1.0 if (x["budget_any"] or x["bad0"]) else SL.hinge(z)
        lt = {}
        for g_, ix in grp.items():
            me = float(np.mean([e[i] for i in ix]))
            for i in ix:
                lt[i] = -(e[i] - me)
                tc, n = int(span[i]["tc"]), int(span[i]["n"])
                hi = min(tc + 1, n, L) if tc < n else min(n, L)        # </think> at tc when closed
                Ti = m[i, :hi]
                nT = float(Ti.sum())
                if lam > 0.0 and nT > 0:
                    A_len[i, :hi] += Ti * (lam * sig * lt[i] / (G * max(nT, 1.0)))
        A += A_len
        # |coefficient| of each term over the batch (the coefficients on log pi / log(1 - p) / the KL terms, x N later)
        self._sgo_coef = {"b_f": b_f, "e_mean": float(np.mean(list(e.values()))) if e else None,
                          "l_abs_mean": float(np.mean([abs(v) for v in lt.values()])) if lt else None,
                          "opd": float(A_opd.abs().sum()), "val": float(A_val.abs().sum()),
                          "len": float(A_len.abs().sum())}

        # KL weights and the stop-KL weight
        Z_tgt = float(sum(float(Ltok[i]) for i in tgt)) or 1.0
        for i in tgt:
            W[i] = m[i] * (self.beta_kl / Z_tgt)
            tc = span[i]["tc"]
            S[i, :min(tc + 1, L)] = m[i, :min(tc + 1, L)] * (self.beta_kl / G)
        zf = defaultdict(float)
        for i in anc:
            zf[info[i]["fam"]] += float(Ltok[i])
        for i in anc:
            W[i] = m[i] * (self.beta_anc / max(zf[info[i]["fam"]], 1.0))
        # sgo1L (gate 5): share of |coefficient| of the length term. The KL term's coefficient on log pi(y_t) is
        # W_t |1 - pi_ref / pi| (low_var_kl's derivative at the old pass); the stop-Bernoulli KL term is not included.
        try:
            r_ = (rlp - lp).clamp(-20, 20)
            kl_eff = float((W * (1.0 - torch.exp(r_)).abs() * m).sum())
            c = self._sgo_coef
            c["kl_eff"] = kl_eff
            tot_lp = c["opd"] + c["val"] + c["len"]
            c["share_len_logpi"] = c["len"] / tot_lp if tot_lp > 0 else 0.0
            c["share_len_all"] = c["len"] / (tot_lp + kl_eff) if (tot_lp + kl_eff) > 0 else 0.0
            c["share_opd_all"] = c["opd"] / (tot_lp + kl_eff) if (tot_lp + kl_eff) > 0 else 0.0
            metrics["sgo/len_share"] = c["share_len_all"]
            for f_, v in c["b_f"].items():
                metrics[f"sgo/b_f/{f_}"] = v
        except Exception:                                   # noqa: BLE001  a record must never stop the step
            logger.exception("sgo1L: coefficient shares failed")

        out = TensorDict({"advantages": response_to_nested((A * N).float(), nested_mask),
                          "returns": response_to_nested((A * N).float(), nested_mask),
                          "rollout_is_weights": response_to_nested((W * N).float(), nested_mask),
                          "sgo_b": response_to_nested((Bc * N).float(), nested_mask),
                          "sgo_stopw": response_to_nested((S * N).float(), nested_mask)}, batch_size=len(keys))
        put = tq.kv_batch_put(keys=keys, partition_id=pid, fields=out)

        # records (amendment 7)
        try:
            self._sgo_records(keys, info, tgt, anc, span, m, lp, sp, rlp, rsp, resp, d_raw, d_clp, Z, Z_tgt, zf, N,
                              rms, sig, opd_rows, metrics, d_pos)
        except Exception:                                   # noqa: BLE001  a record must never stop the step
            logger.exception("sgo1: records failed")
        fields = list(put.fields) if getattr(put, "fields", None) is not None else None
        return KVBatchMeta(partition_id=pid, keys=keys, tags=list(batch.tags), fields=fields,
                           extra_info=dict(getattr(batch, "extra_info", None) or {}))

    def _sgo_records(self, keys, info, tgt, anc, span, m, lp, sp, rlp, rsp, resp, d_raw, d_clp, Z, Z_tgt, zf, N, rms,
                     sig, opd_rows, metrics, d_pos=None):
        def st(v):
            return {"n": len(v), "mean": float(np.mean(v)) if v else None,
                    "rms": float(np.sqrt(np.mean(np.square(v)))) if v else None}
        from dopt_rl import sgo_len as SL
        # sgo1L (gate 5): b_f, lambda_k, I_k, r_k, |coefficient| shares, think lengths j = 0 / j >= 1, Delta by position
        len_rec = {"lambda": dict(getattr(self, "_lam", None) or {}), "coef": dict(getattr(self, "_sgo_coef", None) or {}),
                   "think_len": dict(getattr(self, "_sgo_lenrec", None) or {}),
                   "delta_by_pos": {k: st(v) for k, v in sorted((d_pos or {}).items())},
                   "teacher_suffix": SL.TEACHER_SUFFIX}

        rec = {"step": int(self.global_steps), "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "N": N, "Z_OPD": Z,
               "Z_tgt": Z_tgt, "Z_anchor": dict(zf), "sigma_OPD": sig, "rms_delta": rms, "opd_rows": opd_rows,
               "target_rows": len(tgt), "anchor_rows": len(anc),
               "delta_raw": {f"{f}|{s}": st(v) for (f, s), v in d_raw.items()},
               "delta_clamped": {f"{f}|{s}": st(v) for (f, s), v in d_clp.items()}, "sgo_len": len_rec}
        # KL (low_var_kl of the old pass against the reference) per family; anchors per anchor family
        kl = defaultdict(list)
        stop_shift = defaultdict(list)
        stop_kl = defaultdict(list)
        for i in tgt + anc:
            x = info[i]
            mm = m[i] > 0
            if not bool(mm.any()):
                continue
            r = (rlp[i] - lp[i])[mm].clamp(-20, 20)
            k3 = (torch.exp(r) - r - 1.0).clamp(-10, 10)
            key = x["fam"] if x["kind"] == "target" else f"anchor|{x['fam']}"
            kl[key].append(float(k3.mean()))
            if x["kind"] == "target":
                tc = span[i]["tc"]
                sel = mm.clone()
                sel[tc + 1:] = False
                if bool(sel.any()):
                    p, q = torch.exp(sp[i][sel]), torch.exp(rsp[i][sel])
                    stop_shift[x["fam"]].append(float((p - q).mean()))
                    p_, q_ = p.clamp(1e-9, 1 - 1e-9), q.clamp(1e-9, 1 - 1e-9)
                    bk = p_ * torch.log(p_ / q_) + (1 - p_) * torch.log((1 - p_) / (1 - q_))
                    stop_kl[x["fam"]].append(float(bk.sum()))
        rec["kl"] = {k: float(np.mean(v)) for k, v in kl.items()}
        rec["p_stop_shift"] = {k: float(np.mean(v)) for k, v in stop_shift.items()}
        rec["stop_bernkl_per_traj"] = {k: float(np.mean(v)) for k, v in stop_kl.items()}
        g_cell = defaultdict(list)
        ge_cell = defaultdict(list)
        think = defaultdict(list)
        flags = defaultdict(lambda: defaultdict(int))
        for x in self._sgo_rows.values():
            if x["kind"] != "target":
                continue
            g_cell[x["cell"]].append(x["g"])
            ge_cell[x["cell"]].append(x["g_eff"])
            think[x["fam"]].append(x["tmax"])
            for fl in ("budget_any", "fail_any", "bad0", "win_clean", "pv"):
                flags[x["cell"]][fl] += int(bool(x[fl]))
            flags[x["cell"]]["n"] += 1
            flags[x["cell"]]["R_ge_RT"] += int(x["R"] >= x["R_T"])
        rec["g"] = {c: float(np.mean(v)) for c, v in g_cell.items()}
        rec["g_eff"] = {c: float(np.mean(v)) for c, v in ge_cell.items()}
        rec["think_tmax"] = {f: {"mean": float(np.mean(v)), "median": float(np.median(v))} for f, v in think.items()}
        rec["flags"] = {c: dict(v) for c, v in flags.items()}
        rec["fc_masked_tokens"] = int(sum(span[i]["fc_masked"] for i in tgt))
        rec["progress"] = (self._sgo_rec or {}).get("progress")
        rec["teacher"] = {k: v for k, v in metrics.items() if str(k).startswith("teacher/")}
        rec["trajectories"] = [{k: x.get(k) for k in ("cell", "half", "prefix_id", "uid", "sess", "R", "D", "R_T",
                                                      "g", "g_eff", "bad0", "win_clean", "budget_any", "fail_any",
                                                      "tmax", "turns", "sgo_val")}
                               for x in self._sgo_rows.values() if x["kind"] == "target"]
        with open(os.path.join(self.dopt_run, "sgo_records.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        # the anchor texts
        with open(os.path.join(self.dopt_run, "anchor_texts", f"step{int(self.global_steps):05d}.jsonl"), "w",
                  encoding="utf-8") as f:
            for i in anc:
                n = int(m[i].shape[0])
                ids = [int(t) for t, mm in zip(resp[i].tolist(), m[i].tolist()) if mm > 0]
                f.write(json.dumps({"key": keys[i], "family": info[i]["fam"], "prefix_id": info[i]["prefix_id"],
                                    "think_end": info[i]["think_end"], "tokens": len(ids),
                                    "text": self.tokenizer.decode(ids, skip_special_tokens=False)}) + "\n")
        for f_, v in rec["kl"].items():
            metrics[f"sgo/kl/{f_}"] = v
        for k_, v in rec["delta_clamped"].items():
            if v["rms"] is not None:
                metrics[f"sgo/delta_rms/{k_}"] = v["rms"]
                metrics[f"sgo/delta_mean/{k_}"] = v["mean"]
        for c, v in rec["g_eff"].items():
            metrics[f"sgo/g_eff/{c}"] = v
        metrics["sgo/sigma_opd"] = sig
        metrics["sgo/Z_opd"] = Z


# ── entry point: TaskRunnerV1 body (verl/trainer/main_ppo.py:106-167) running SgoTrainerSync ──
@ray.remote
class SgoTaskRunner:
    def __init__(self):
        self.config = None
        self.trainer = None
        self.agent_loop_manager = None

    def init_agent_loop_manager(self):
        from verl.trainer.ppo.v1 import AgentLoopManagerTQ
        self.agent_loop_manager = AgentLoopManagerTQ.create(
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
        assert config.trainer.v1.trainer_mode == "sync", "sgo1 runs the V1 sync path"
        config.transfer_queue.enable = True
        pprint(OmegaConf.to_container(config, resolve=True))
        OmegaConf.resolve(config)
        self.config = config
        tq.init(config.transfer_queue)
        succeeded = False
        try:
            self.trainer = SgoTrainerSync(config=config)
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
    """python -m dopt_rl.trainer_sgo --config-path=<impl>/configs --config-name=b1_9b_sgo1 [overrides]"""
    import dopt_rl.adv      # noqa: F401
    from verl.trainer.main_ppo import run_ppo
    from verl.trainer.ppo.utils import need_critic, need_reference_policy
    from verl.utils.config import validate_config
    from verl.utils.device import auto_set_device
    auto_set_device(config)
    validate_config(config=config, use_reference_policy=need_reference_policy(config),
                    use_critic=need_critic(config))
    OmegaConf.resolve(config)
    run_ppo(config, task_runner_class=SgoTaskRunner)


if __name__ == "__main__":
    main()
