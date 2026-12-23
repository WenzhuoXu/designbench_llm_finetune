"""gpk1i (12-23, STAGE14_T4I_GEMINI.md 1.4 with the coordinator's gate): a T4|improve bridge visit holds 6 unguided sessions and one
stored 9B-written chain (agent_loop._chain_rows, session 6; no live guided session). The chain is admitted if its stored return
G_g (D_g = 0) is above every unguided G+ of the visit; then every one of its turns is an off row with weight 1:
coefficient m_fc_t A_g w_t / Z_PG on the plain prompt, w_t = r_t (0 above 1.2) against that turn's own stored log pi_ref (gid),
A_g = clip((G_g - J_K(G+)) / div, +-S_ref), J_K = 0 without a valued unguided session, KL 0, u 0. An entry retires when >= 2
unguided sessions finish clean with D = 0 and G+ >= G_g. Stored rows stay out of the think-budget rate. The other cells are
unchanged. Progress mode gpg_gpk1i: the windows count from the switch.
gpk1 trainer (gpk1g, 12-23, coordinator "use pkb1's own utilities": G, D are pkb1's basin utilities G_U, D_U (sgo_value.u_fields;
agent_loop.fin); a group with a utility value error is left out whole and logged (value_errors.jsonl); the RMS sigma_cell
scale is replaced by pkb1's per-cell rule as pkb1 ran it (S = EMA .2 of p95 - p5 of A_ret over contrast rows, >= 12 rows,
self-seeded, S_ref = median over cells, x = clip(A_ret / max(1, S_cell / S_ref), +-S_ref), re-centred; guided A_g =
clip((G_g - J_K) / max(1, S_cell / S_ref), +-S_ref); gain 1; state gpk_scale.json). The sigma lines below describe gpk1e.
gpk1e, 12-23: the rollout cache is copied and written in a thread during the early passes, joined before
the advantages; contents unchanged. Path stage 14, 12-23; STAGE14_GEMINI.md 3.3-3.5 with the coordinator gate, amendments 1-10; readings in
gpk1_prep/GPK1_BUILD.md). Flat j = 0 Pass@K RL on T4 + T1pub from merged_fcr1g17; bridge starts carry 6 unguided and 2 guided
sessions whose first reply is fcr1g17's own bridge (agent_loop._guided), continued by the current policy. No teacher model.

Scope: method and data only.
Launch (one Orchard node, 4 H100; scripts/gpk_stage_9b.sh):
  python -m dopt_rl.trainer_gpk1 --config-path=<impl>/configs --config-name=b1_9b_gpk1

SgoTrainerSync (trainer_sgo.py, impl_sgo1L2) with the teacher, OPD, stop and length terms removed and these steps replaced:
  _balance_batch   per trajectory (start uid, session) the window's G, D (sgo_value.window_value, deferred values patched in
                   as sgo1L2 does); model failure (a turn at the think budget, refused, malformed or unfinished): G = 0,
                   D = min(0, D), kept in its group; infra failure (not valued, no model failure): leaves its group.
                   T1pub|improve: G = 0 unless the j = 0 action sets SET_M or >= 2 distinct (verb, target) pairs (3.3).
                   Kept rows (independent of the values, so the old-logp and reference passes run during the value wait as in
                   sgo1L2): the j = 0 row of every unguided trajectory, of every guided trajectory (with one admitted trace,
                   session 6's row only: both guided sessions carry it), every anchor reply.
                   Retirement (amendment 2, final form item 4): counted only on an update where a guided session of the start
                   has G > 0 and D = 0; then a bridge start with n_match >= 2 among its 6 unguided siblings retires; improve
                   cells: valid and G + D >= the mean G + D of its valued guided sessions of this update; repair cells: valid
                   and G > 0.
  _compute_advantage  per token coefficient on log pi (dopt_sgo loss with sgo_b = sgo_stopw = 0):
       unguided   A_ret = adv._ret_terms(G, D, K_cell) over the group's valued unguided siblings (n >= 2; max@K sloo + RLOO D);
                  a group with max |A_ret| <= 1e-9 gives no unguided rows; sigma_cell = EMA .2 of RMS(A_ret) over the cell's
                  contrasting groups; x = beta_KL / max(sigma_cell, beta_KL) A_ret, re-centred to zero sum over the group;
                  u_i = -.010 on a model failure, else -.010 clip((T_max - 6,400) / 1,600, 0, 1) (T_max = longest think of the
                  trajectory), group-centred; A_i = x_i + u~_i; coefficient A_i / Z_PG on every response token.
       guided     (STAGE14 "Final form of the guided replies", items 2 and 3) a guided trace is admitted only if every one of
                  its valued sessions has a clean first decision (kind solve or archive, not at the think budget) and no model
                  failure, D_g = 0 and G_g > 0 (G_g, D_g = the mean over its sessions), and G_g > every valued unguided G+ of
                  the group; A_g = (G_g - J_K) x beta_KL / max(sigma_cell, beta_KL), J_K = the pass@K value of the valued
                  unguided siblings' G+ (E max of K drawn without replacement, K = min(K_cell, n)); rho_g = 1 / (number of
                  admitted traces of the start) (two admitted rows of one state count one half each);
                  coefficient rho_g m_fc_t A_g w_t / Z_PG with w_t = r_t if r_t <= 1.2 else 0, r_t = pi_theta(y_t | plain
                  prompt) / pi_ref(y_t | hinted prompt): pi_theta = exp(old log-prob) (the actor at the single optimizer step,
                  recomputed at T = 1 without penalty), log pi_ref(y_t | hinted prompt) stored at build time without the
                  presence penalty (bridge_gen4.py; ref_lp.npy keyed by the reply's gid). A row whose stored length differs
                  from its response length is not trained (counted in the records). The LUFFY taper is gone.
       Z_PG = sum over B_on of |y_i| + sum over B_off of rho_g sum_t m_fc_t  (B_on: unguided rows with |A_i| > 1e-12,
                  B_off: guided rows with A_g > 0).
       KL weights  beta_KL / Z_on on B_on tokens (Z_on = sum over B_on of |y_i|); none on guided rows; beta_anc / Z_f per
                  anchor token, f in {T2pub, T3}; every coefficient x N (veRL token-mean divides by N).
Stops: progress.jsonl (mode gpg_gpk1i): "progress" = pkb1's stratum-balanced mean of v_hat = (n / K^2) s_i + D_i over the
fixed starts' unguided siblings (strata with >= 4 values); "think_budget" = one rate over every executed target turn and every
anchor reply (amendment 6); scripts/gpk_stage_9b.sh runs progress_rule.py (window 6) and the .15 rule.
"""
from __future__ import annotations

import copy
import json
import logging
import math
import os
import re
import threading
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
from verl.workers.utils.padding import response_to_nested
from verl.utils.tensordict_utils import maybe_fix_3d_position_ids as _maybe_fix_3d

from dopt_rl.adv import SCALE_BETA, SCALE_MIN_ROWS_BRANCH, _ret_terms
from dopt_rl.trainer import DoptTrainerSync, _atomic_json, _atomic_torch, _extra_fields, _patch_deferred, _row_table
from dopt_rl.trainer_sgo import SgoTrainerSync

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "INFO"))

INVALID = frozenset({"refused", "malformed", "unfinished"})
THINK_CAP = 6400
THINK_BUDGET = 8000
BETA_KL = 0.05
BETA_ANC = 0.05
U_BAD = 0.010                      # 0.20 beta_KL
SIGMA_BETA = 0.2
GAMMA_LUFFY = 0.1
K_CELL = {"T4|improve": 3, "T4|repair": 1, "T1pub|repair": 4, "T1pub|improve": 3}
IMPROVE = frozenset({"T4|improve", "T1pub|improve"})
EARLY_PASSES = True
CALL = re.compile(r"\b([A-Z][A-Z0-9_]{2,})\(([^()]*)\)")   # = gpk1_prep/extract_gpk1.py
CLIP_R = 1.2                       # final form item 2: weight r_t where r_t <= 1.2, zero above
CLEAN0 = frozenset({"solve", "archive"})


def _jk(g: List[float], K: int) -> float:
    """pass@K value of a set of returns: E max of K drawn without replacement, K = min(K, n)."""
    v = sorted(float(x) for x in g)
    n = len(v)
    if n == 0:
        return 0.0
    K = max(1, min(int(K), n))
    cn = math.comb(n, K)
    return float(sum(math.comb(i - 1, K - 1) * v[i - 1] for i in range(K, n + 1)) / cn)


def _t1_gate(action: Optional[str]) -> bool:
    """T1pub|improve (3.3): the j = 0 action sets an integer multiplier (SET_M) or >= 2 distinct (verb, target) pairs."""
    calls = CALL.findall(str(action or ""))
    pairs = {(v, (a.split(",")[0].strip() if a else "")) for v, a in calls}
    return any(v == "SET_M" for v, _ in calls) or len(pairs) >= 2


class GpkTrainerSync(SgoTrainerSync):

    def __init__(self, config):
        DoptTrainerSync.__init__(self, config)               # no teacher (SgoTrainerSync.__init__ starts one)
        d = config.get("dopt", None) or {}
        s = d.get("gpk", None) or {}
        self.beta_kl = float(s.get("beta_kl", BETA_KL))
        self.beta_anc = float(s.get("beta_anc", BETA_ANC))
        self.u_bad = float(s.get("u_bad", U_BAD))
        self.gamma_l = float(s.get("gamma", GAMMA_LUFFY))
        self.stop_id = int(os.environ["DOPT_SGO_STOP_ID"])
        self.eos_ids = {int(x) for x in os.environ.get("DOPT_SGO_EOS_IDS", "").split(",") if x}
        self.sig_path = os.path.join(self.dopt_run, "gpk_sigma.json")
        self.scale_path = os.path.join(self.dopt_run, "gpk_scale.json")     # gpk1g: pkb1's per-cell S state
        self._piece: Dict[int, str] = {}
        self._gpk_rows: Dict[str, dict] = {}
        self._gpk_rec: dict = {}
        self._early = None
        os.makedirs(os.path.join(self.dopt_run, "anchor_texts"), exist_ok=True)
        rd = os.environ.get("DOPT_GPK_REFLP") or os.path.dirname(os.environ["DOPT_GPK_BRIDGES"])   # final form: log pi_ref per reply
        self._ref_arr = np.load(os.path.join(rd, "ref_lp.npy"), mmap_mode="r")
        with open(os.path.join(rd, "ref_lp_index.json"), encoding="utf-8") as f:
            self._ref_idx = json.load(f)

    def _ref_lp(self, gid) -> Optional[np.ndarray]:
        x = self._ref_idx.get(str(gid)) if gid is not None else None
        if x is None:
            return None
        return np.asarray(self._ref_arr[int(x[0]):int(x[0]) + int(x[1])], dtype=np.float64)

    # ── kept rows (independent of the values) ─────────────────────────────────────────────────────────────────────
    @staticmethod
    def _keep_index(rows: List[dict], efs: List[dict]):
        """(trajectories {(uid, sess): [row indices sorted by j]}, anchors, kept row indices)."""
        traj: Dict[tuple, List[int]] = defaultdict(list)
        anc: List[int] = []
        for i, (r, e) in enumerate(zip(rows, efs)):
            if str(r["uid"]).startswith("pad"):
                continue
            if r.get("kl_anchor"):
                anc.append(i)
            elif (e.get("dopt") or {}).get("sgo"):
                traj[(r["uid"], r["sess"])].append(i)
        keep = []
        for k, ix in traj.items():
            ix.sort(key=lambda i: int(rows[i]["j"]))
            f = ix[0]
            if int(rows[f]["j"]) != 0:
                continue
            sg = (efs[f].get("dopt") or {}).get("sgo") or {}
            if sg.get("guided") is not None and int(sg.get("n_traces") or 1) == 1 and int(k[1]) != 6:
                continue                                    # one admitted trace: session 6's row is the training row
            keep.extend(ix if sg.get("chain") else [f])     # gpk1i: every turn of a stored chain
        return traj, anc, sorted(set(keep) | set(anc))

    def _sgo_early(self, pid, keys, tags, efs, batch, metrics) -> bool:
        """sgo1L2's overlap without the teacher: rollout cache, balance of the kept rows, old-logp and reference passes,
        while the deferred value files arrive."""
        t0 = time.time()
        self._save_rollout_cache(pid, keys, tags)
        metrics["gpk/early_cache_s"] = time.time() - t0
        rows = _row_table(keys, efs)
        _, _, keep = self._keep_index(rows, efs)
        if not keep:
            return True
        new = KVBatchMeta(partition_id=pid, keys=[keys[i] for i in keep], tags=[tags[i] for i in keep],
                          extra_info=dict(getattr(batch, "extra_info", None) or {}))
        bal = PPOTrainerSync._balance_batch(self, new, metrics, logging_prefix="global_seqlen")
        t2 = time.time()
        b = self._compute_old_log_prob(bal, metrics)
        metrics["gpk/early_old_s"] = time.time() - t2
        t3 = time.time()
        if self.use_reference_policy:
            b = self._compute_ref_log_prob(b, metrics)
        metrics["gpk/early_ref_s"] = time.time() - t3
        metrics["gpk/early_total_s"] = time.time() - t0
        self._early = {"batch": b, "keys": set(new.keys), "old": True, "ref": bool(self.use_reference_policy)}
        return True

    # ── 1. returns, groups, kept rows ─────────────────────────────────────────────────────────────────────────────
    def _balance_batch(self, batch: KVBatchMeta, metrics, logging_prefix="global_seqlen", keep_minibatch=False):
        keys, tags = list(batch.keys), list(batch.tags)
        if not keys:
            raise RuntimeError("no rows in this update: every session returned no decision")
        pid = batch.partition_id
        efs = _extra_fields(pid, keys)
        pending = any((e.get("dopt") or {}).get("defer") for e in efs)
        self._early = None
        cache_saved = False
        t_w = time.time()
        if pending and EARLY_PASSES and not getattr(self, "_cached_step", False):
            try:
                cache_saved = self._sgo_early(pid, keys, tags, efs, batch, metrics)
            except Exception:                               # noqa: BLE001  the stock order runs instead
                logger.exception("gpk1: early passes failed; the old-logp / ref passes run after the values")
                self._early = None
        if pending:
            t_p = time.time()
            _patch_deferred(efs, metrics)
            metrics["gpk/value_wait_after_early_s"] = time.time() - t_p
        metrics["gpk/balance_head_s"] = time.time() - t_w
        rows = _row_table(keys, efs)
        for r, e in zip(rows, efs):
            d = e.get("dopt") or {}
            r.update({"sgo": d.get("sgo"), "sgo_val": d.get("sgo_val"), "kind": d.get("kind"),
                      "think_tokens": int(d.get("think_tokens") or 0), "action": d.get("action")})
        if not getattr(self, "_cached_step", False) and not cache_saved:
            self._save_rollout_cache(pid, keys, tags)
        traj, anchors, keep = self._keep_index(rows, efs)

        # trajectories
        T: Dict[tuple, dict] = {}
        for k, ix in traj.items():
            f = rows[ix[0]]
            if int(f["j"]) != 0:
                continue
            sg = f["sgo"] or {}
            budget_any = any(str(rows[i]["think_end"]) == "budget" for i in ix)
            fail_any = any(str(rows[i]["kind"]) in INVALID for i in ix)
            pv = bool(f.get("pv"))
            G = float(f.get("Gp") or 0.0) if pv else 0.0
            D = float(f.get("D") or 0.0) if pv else 0.0
            mfail = budget_any or fail_any
            if mfail:
                G, D = 0.0, min(0.0, D)                      # model failure stays in its group (3.3)
            gate = True
            if sg.get("cell") == "T1pub|improve":
                gate = _t1_gate(f.get("action"))
                if not gate:
                    G = 0.0
            tmax = max(int(rows[i]["think_tokens"]) for i in ix)
            clean0 = str(f["kind"]) in CLEAN0 and str(f["think_end"]) != "budget"
            T[k] = {"key": f["key"], "uid": k[0], "sess": int(k[1]), "cell": sg.get("cell"), "half": sg.get("half"),
                    "R_T": sg.get("R_T"), "fam": str(f["family_id"] or ""), "prefix_id": f["prefix_id"],
                    "stratum": f.get("stratum"), "G": G, "D": D, "pv": pv, "valued": pv or mfail, "mfail": mfail,
                    "budget_any": budget_any, "fail_any": fail_any, "turns": len(ix), "tmax": tmax, "t1_gate": gate,
                    "guided": sg.get("guided"), "n_traces": sg.get("n_traces"), "sgo_val": f.get("sgo_val"),
                    "gid": sg.get("gid"), "clean0": clean0, "kind0": str(f["kind"]), "chain": sg.get("chain"),
                    "turn_gids": ([(rows[i].get("sgo") or {}).get("gid") for i in ix] if sg.get("chain") else None)}
        # groups: per start uid, unguided members and guided slots
        grp: Dict[str, dict] = defaultdict(lambda: {"on": [], "off": defaultdict(list)})
        for k, t in T.items():
            g = grp[t["uid"]]
            if t["guided"] is None:
                g["on"].append(k)
            else:
                g["off"][int(t["guided"])].append(k)
        # gpk1g (coordinator item 5): a group with a value error of the utilities (an improve window without its scale or
        # offset, sgo_value.u_fields) is left out whole: no unguided or guided row of it is trained; one log line each
        bad_u: Dict[str, str] = {}
        for k, t in T.items():
            ue = (t.get("sgo_val") or {}).get("u_error")
            if ue and t["uid"] not in bad_u:
                bad_u[t["uid"]] = str(ue)
        for u, ue in bad_u.items():
            g = grp.pop(u)
            for k in list(g["on"]) + [k for ks in g["off"].values() for k in ks]:
                T[k]["valued"] = False
                T[k]["u_left_out"] = True
            logger.error("gpk1g: value error, group %s left out: %s", u, ue)
        if bad_u:
            with open(os.path.join(self.dopt_run, "value_errors.jsonl"), "a", encoding="utf-8") as f:
                for u, ue in bad_u.items():
                    f.write(json.dumps({"step": int(self.global_steps), "uid": u, "error": ue,
                                        "time": time.strftime("%Y-%m-%dT%H:%M:%S")}) + "\n")
        metrics["gpk/u_error_groups"] = float(len(bad_u))
        self._gpk_u_err = bad_u

        retire = []
        for u, g in grp.items():
            on = [T[k] for k in g["on"] if T[k]["valued"]]
            offs = []
            for tr, ks in sorted(g["off"].items()):
                v = [T[k] for k in ks if T[k]["valued"]]
                if v:
                    offs.append(float(np.mean([x["G"] + x["D"] for x in v])))
            if not g["off"] or not on:
                continue
            # final form item 4: count only on an update where a guided session has G > 0 and D = 0
            if not any(T[k]["valued"] and T[k]["G"] > 0.0 and abs(T[k]["D"]) <= 1e-12
                       for ks in g["off"].values() for k in ks):
                continue
            cell = on[0]["cell"]
            ch = [T[k] for ks in g["off"].values() for k in ks if T[k]["chain"]]
            if ch:                                          # gpk1i: |{clean, D = 0, G+ >= G_g}| >= 2
                n_match = sum(1 for x in on if not x["mfail"] and abs(x["D"]) <= 1e-12 and x["G"] >= ch[0]["G"] - 1e-12)
            elif cell in IMPROVE:
                if not offs:
                    continue
                bar = float(np.mean(offs))
                n_match = sum(1 for x in on if not x["mfail"] and x["G"] + x["D"] >= bar)
            else:
                n_match = sum(1 for x in on if not x["mfail"] and x["G"] > 0.0)
            if n_match >= 2:
                retire.append(on[0]["prefix_id"])
        for i in anchors:
            rows[i]["anchor_fam"] = "T3" if str(rows[i]["family_id"] or "") == "T3" else "T2pub"

        ds = getattr(self, "train_dataset", None)
        if ds is not None and hasattr(ds, "end_update"):
            metrics.update(ds.end_update(retire))
            metrics.update(ds.stats())
        metrics["gpk/retire_now"] = float(len(retire))

        keep_keys = {keys[i] for i in keep}
        self._gpk_T = T
        self._gpk_grp = {u: {"on": list(g["on"]), "off": {tr: list(ks) for tr, ks in g["off"].items()}} for u, g in grp.items()}
        self._gpk_rows = {}
        for k, t in T.items():
            if t["key"] in keep_keys:
                self._gpk_rows[t["key"]] = {"kind": "target", "tk": k, **t}
                if t["chain"]:                              # gpk1i: the later turns of a stored chain
                    for i in traj[k][1:]:
                        self._gpk_rows[rows[i]["key"]] = {"kind": "target", **t, "key": rows[i]["key"],
                                                          "tk": (k[0], k[1], int(rows[i]["j"]))}
        for i in anchors:
            self._gpk_rows[rows[i]["key"]] = {"kind": "anchor", "fam": rows[i]["anchor_fam"],
                                              "think_end": rows[i]["think_end"], "uid": rows[i]["uid"],
                                              "prefix_id": rows[i]["prefix_id"]}
        self._gpk_lens(traj, T, rows)
        self._gpk_rate = self._pooled_rate([dict(r, sgo=None) if (r.get("sgo") or {}).get("chain") else r for r in rows], anchors)
        try:
            rm = tq.kv_batch_get(keys=keys, partition_id=pid, select_fields=["response_mask"])["response_mask"]
            rlen = (rm.offsets().diff() if rm.is_nested else torch.full((len(keys),), rm.shape[1])).tolist()
            plen = [int(r.get("prompt_len") or 0) for r in rows]
            ks = set(keep)
            metrics["gpk/gen_resp_tokens"] = float(sum(rlen))
            metrics["gpk/gen_rows"] = float(len(keys))
            metrics["gpk/total_tokens"] = float(sum(plen[i] + rlen[i] for i in ks))
            metrics["gpk/kept_resp_tokens"] = float(sum(rlen[i] for i in ks))
        except Exception:                                   # noqa: BLE001
            logger.exception("gpk1: token counts failed")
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
                        "gpk/target_trajectories": float(len(T)), "gpk/anchor_rows": float(len(anchors))})
        self._dopt_contrast = len(T)
        if self._early is not None:
            if set(new.keys) == self._early["keys"] and not self._dopt_skip_update:
                metrics["gpk/early_used"] = 1.0
                return self._early["batch"]
            logger.error("gpk1: kept rows differ from the early passes' rows; the passes run again on the kept rows")
            self._early = None
        return PPOTrainerSync._balance_batch(self, new, metrics, logging_prefix=logging_prefix,
                                             keep_minibatch=keep_minibatch)

    def _gpk_lens(self, traj, T, rows) -> None:
        lens = defaultdict(list)
        for k, ix in traj.items():
            if k not in T:
                continue
            tag = "guided" if T[k]["guided"] is not None else "on"
            for i in ix:
                j = "j0" if int(rows[i]["j"]) == 0 else "j1+"
                lens[(T[k]["fam"], tag, j)].append((int(rows[i]["think_tokens"]), str(rows[i]["think_end"]) == "budget"))
        self._gpk_lenrec = {f"{f}|{t}|{j}": {"n": len(v), "mean": float(np.mean([z for z, _ in v])),
                                             "median": float(np.median([z for z, _ in v])),
                                             "budget": int(sum(1 for _, b in v if b))}
                            for (f, t, j), v in sorted(lens.items())}

    def _save_checkpoint(self):
        DoptTrainerSync._save_checkpoint(self)

    # ── sigma_cell: EMA state per step (a resumed or repeated step reads the state of the step before it) ─────────
    def _sigma_prev(self) -> Dict[str, float]:
        k = int(self.global_steps)
        hist = {}
        if os.path.exists(self.sig_path):
            with open(self.sig_path, encoding="utf-8") as f:
                hist = json.load(f)
        prev = {}
        for s in sorted((int(x) for x in hist), reverse=True):
            if s < k:
                prev = dict(hist[str(s)].get("sigma") or {})
                break
        return prev, hist

    def _scale_prev(self):
        """gpk1g: pkb1's S state after the latest earlier step (gpk_scale.json, keyed by step), and the whole history."""
        k = int(self.global_steps)
        hist = {}
        if os.path.exists(self.scale_path):
            with open(self.scale_path, encoding="utf-8") as f:
                hist = json.load(f)
        prev = {}
        for s in sorted((int(x) for x in hist), reverse=True):
            if s < k:
                prev = {c: float(v) for c, v in (hist[str(s)].get("S_after") or {}).items()}
                break
        return prev, hist

    # ── 2. coefficients ───────────────────────────────────────────────────────────────────────────────────────────
    # ── gpk1e: the rollout cache is written in a thread while the early GPU passes run ────────────────────────────
    def _save_rollout_cache(self, pid: str, keys: List[str], tags: List[dict]) -> None:
        """trainer.py's _save_rollout_cache with the same file and contents: the rows are read from the transfer queue
        here (before any row is dropped); the copies and the write to disk run in a thread, joined before the advantages
        (_join_cache) so the next update's cache never races this one."""
        self._join_cache()
        try:
            t0 = time.time()
            td = tq.kv_batch_get(keys=list(keys), partition_id=pid)
            _maybe_fix_3d(td)
            ds = getattr(self, "train_dataset", None)
            snap = copy.deepcopy(ds.state_dict()) if ds is not None and getattr(ds, "mix_version", 0) else None
            meta = {"keys": list(keys), "tags": [copy.deepcopy(t) for t in tags], "sampler_state": snap,
                    "global_steps": int(self.global_steps), "mode": self.dopt_mode,
                    "created": time.strftime("%Y-%m-%dT%H:%M:%S")}
            path = self._rollout_cache_path()
            self._cache_get_s = time.time() - t0
        except Exception:                                   # noqa: BLE001  the cache must never stop training
            logger.exception("rollout cache: read failed")
            return

        def write():
            try:
                t1 = time.time()
                full = []
                for n in range(len(meta["keys"])):
                    one = td[n]
                    full.append({f: (one[f].clone() if isinstance(one[f], torch.Tensor) else copy.deepcopy(one[f]))
                                 for f in one.keys()})
                os.makedirs(os.path.dirname(path), exist_ok=True)
                _atomic_torch(path, dict(meta, rows=full))
                for f in os.listdir(os.path.dirname(path)):     # one update's rollout at a time
                    if f != os.path.basename(path) and f.endswith(".pt"):
                        os.remove(os.path.join(os.path.dirname(path), f))
                self._cache_write_s = time.time() - t1
                logger.warning("rollout cache: %d rows -> %s (read %.1f s, copy + write %.1f s in a thread)",
                               len(meta["keys"]), path, self._cache_get_s, self._cache_write_s)
            except Exception:                               # noqa: BLE001
                logger.exception("rollout cache: save failed")

        self._cache_thread = threading.Thread(target=write, name="rollout_cache", daemon=True)
        self._cache_thread.start()

    def _join_cache(self, metrics: Optional[dict] = None) -> None:
        th = getattr(self, "_cache_thread", None)
        if th is None:
            return
        t0 = time.time()
        th.join()
        self._cache_thread = None
        if metrics is not None:
            metrics["gpk/cache_join_s"] = time.time() - t0
            metrics["gpk/cache_get_s"] = float(getattr(self, "_cache_get_s", 0.0) or 0.0)
            metrics["gpk/cache_write_s"] = float(getattr(self, "_cache_write_s", 0.0) or 0.0)

    def _compute_advantage(self, batch: KVBatchMeta, metrics: dict) -> KVBatchMeta:
        self._join_cache(metrics)
        keys = list(batch.keys)
        pid = batch.partition_id
        data = tq.kv_batch_get(keys=keys, partition_id=pid,
                               select_fields=["response_mask", "old_log_probs", "ref_log_prob", "responses"])
        nested_mask = data["response_mask"]
        pad = data.to_padded_tensor()
        m = pad["response_mask"].double()
        Bn, L = m.shape
        N = float(m.sum())
        lp = pad["old_log_probs"].double()
        rlp = pad["ref_log_prob"].double()
        resp = pad["responses"].long()
        Ltok = m.sum(dim=1)
        A = torch.zeros_like(m)
        W = torch.zeros_like(m)
        info = [self._gpk_rows.get(k) for k in keys]
        row_of = {x["tk"]: i for i, x in enumerate(info) if x and x["kind"] == "target"}
        anc = [i for i, x in enumerate(info) if x and x["kind"] == "anchor"]
        T, grp = self._gpk_T, self._gpk_grp

        # unguided A_ret per group
        aret: Dict[tuple, float] = {}
        vhat: Dict[tuple, float] = {}
        cell_ret = defaultdict(list)
        contrast: Dict[str, bool] = {}
        for u, g in grp.items():
            mem = [k for k in g["on"] if T[k]["valued"]]
            if len(mem) < 2:
                contrast[u] = False
                continue
            cell = T[mem[0]]["cell"]
            a, v = _ret_terms([T[k]["G"] for k in mem], [T[k]["D"] for k in mem], K_CELL[cell])
            for k, ai, vi in zip(mem, a, v):
                aret[k], vhat[k] = float(ai), float(vi)
            contrast[u] = max(abs(x) for x in a) > 1e-9
            if contrast[u]:
                cell_ret[cell].extend(float(x) for x in a)
        # gpk1g (coordinator item 3): pkb1's per-cell scale exactly as pkb1 ran it (adv.dopt_pkb1_advantages + AdvScale,
        # trainer.py _pkb1_advantages): S_cell = EMA .2 of the p95 - p5 range of A_ret over the cell's contrast rows (cells
        # with >= SCALE_MIN_ROWS_BRANCH of them); S is the state of the earlier updates, a cell without one self-seeds with
        # this update's range; S_ref = median of S over cells; x = clip(A_ret / max(1, S_cell / S_ref), +-S_ref), re-centred
        # over the group; gain 1 (pkb1's gain None). Guided rows take the same divisor and clip.
        S_prev, hist = self._scale_prev()
        ranges = {c: float(np.percentile(np.asarray(v, dtype=np.float64), 95) - np.percentile(np.asarray(v, dtype=np.float64), 5))
                  for c, v in cell_ret.items() if len(v) >= SCALE_MIN_ROWS_BRANCH}
        S_used = dict(S_prev)
        seeded = {}
        for c, v in ranges.items():
            if c not in S_used and v > 0.0:
                S_used[c] = v
                seeded[c] = v
        Sa = {c: float(v) for c, v in S_used.items() if float(v) > 0.0}
        ref = float(np.median(list(Sa.values()))) if Sa else None
        div = {c: max(1.0, v / ref) for c, v in Sa.items()} if ref else {}
        S_after = dict(S_prev)
        for c, v in ranges.items():                          # AdvScale.update: first value as is, then the EMA
            S_after[c] = float(v) if c not in S_prev else (1.0 - SCALE_BETA) * float(S_prev[c]) + SCALE_BETA * float(v)
        clip_n = defaultdict(lambda: {"on": 0, "on_clip": 0, "off": 0, "off_clip": 0})

        def scl(c, a):
            v = float(a) / div.get(c, 1.0)
            if ref is None:
                return v, False
            return min(max(v, -ref), ref), abs(v) > ref

        # A_i of the unguided rows: x re-centred + u~ (group-centred over the group's valued unguided siblings)
        A_on: Dict[tuple, float] = {}
        x_on: Dict[tuple, float] = {}
        u_on: Dict[tuple, float] = {}
        for u, g in grp.items():
            mem = [k for k in g["on"] if T[k]["valued"]]
            if len(mem) < 2 or not contrast[u]:
                continue
            c = T[mem[0]]["cell"]
            sc = [scl(c, aret[k]) for k in mem]
            xs = [v for v, _ in sc]
            clip_n[c]["on"] += len(sc)
            clip_n[c]["on_clip"] += sum(1 for _, cl in sc if cl)
            mx = float(np.mean(xs))
            uu = []
            for k in mem:
                t = T[k]
                uu.append(-self.u_bad if t["mfail"] else
                          -self.u_bad * min(1.0, max(0.0, (t["tmax"] - THINK_CAP) / (THINK_BUDGET - THINK_CAP))))
            mu = float(np.mean(uu))
            for k, xv, uv in zip(mem, xs, uu):
                x_on[k], u_on[k] = xv - mx, uv - mu
                A_on[k] = (xv - mx) + (uv - mu)
        # A_g of the guided rows
        A_off: Dict[tuple, dict] = {}
        for u, g in grp.items():
            if not g["off"]:
                continue
            mem = [k for k in g["on"] if T[k]["valued"]]
            ch = next((T[k] for ks in g["off"].values() for k in ks if T[k]["chain"]), None)
            if not mem and ch is None:
                continue
            c = T[mem[0]]["cell"] if mem else ch["cell"]
            gon = [T[k]["G"] for k in mem]
            base = _jk(gon, K_CELL[c])                       # final form item 3: the pass@K value of the unguided G+
            gmax = max(gon) if gon else 0.0                 # gpk1i: a stored chain without a valued sibling: J = 0
            adm = {}
            for tr, ks in g["off"].items():
                v = [T[k] for k in ks if T[k]["valued"]]
                if not v:
                    continue
                Gg = float(np.mean([x["G"] for x in v]))
                Dg = float(np.mean([x["D"] for x in v]))
                clean = all(x["clean0"] and not x["mfail"] for x in v)
                ok = clean and all(abs(x["D"]) <= 1e-12 for x in v) and Gg > 0.0 and Gg > gmax
                tk = next((k for k in ks if k in row_of), None)
                why = None if ok else ("unclean" if not clean else "D" if abs(Dg) > 1e-12 else "G<=0" if Gg <= 0.0
                                       else "G<=max_on")
                ag_v, ag_cl = scl(c, Gg - base) if ok else (0.0, False)   # gpk1g: pkb1's divisor and clip
                if ok:
                    clip_n[c]["off"] += 1
                    clip_n[c]["off_clip"] += int(ag_cl)
                A_off[tk if tk is not None else ks[0]] = {"A_g": ag_v, "A_g_clipped": bool(ag_cl), "G_g": Gg,
                                                          "D_g": Dg, "base": base, "max_on": gmax, "admit": ok,
                                                          "why": why, "cell": c, "row": tk, "n_sess": len(v),
                                                          "gid": v[0].get("gid"), "prefix_id": v[0]["prefix_id"],
                                                          "chain": v[0].get("chain"), "turn_gids": v[0].get("turn_gids")}
                if ok:
                    adm[tr] = tk if tk is not None else ks[0]
            for kk in adm.values():                          # two admitted rows of one state count one half each
                A_off[kk]["rho"] = 1.0 / len(adm)

        # gpk1g: the scale state of this step (a resumed or repeated step reads the state of the step before it)
        sig = {"S_prev": S_prev, "S_used": S_used, "S_after": S_after, "seeded": seeded, "ref": ref, "div": div,
               "ranges": ranges, "n_contrast": {c: len(v) for c, v in cell_ret.items()},
               "clip": {c: dict(v, on_share=(v["on_clip"] / v["on"] if v["on"] else None),
                                off_share=(v["off_clip"] / v["off"] if v["off"] else None)) for c, v in clip_n.items()}}
        rms_now = ranges
        hist[str(int(self.global_steps))] = dict(sig, time=time.time())
        try:
            _atomic_json(self.scale_path, hist)
        except OSError as e:
            logger.warning("gpk1g: scale state not written: %s", e)

        # spans, forecast masks and Z_PG
        on_rows = [(row_of[k], A_on[k]) for k in A_on if k in row_of and abs(A_on[k]) > 1e-12]
        off_rows = []
        Z_on = float(sum(float(Ltok[i]) for i, _ in on_rows))
        Z_pg = Z_on
        for k, o in A_off.items():
            if o["row"] is None or not o["admit"] or o["A_g"] <= 0.0:
                continue
            # gpk1i: one row per turn of a stored chain (its own gid, row and record), one row otherwise
            if o.get("chain"):
                o["turns"] = [{"turn": j, "gid": gd, "row": ((k[0], k[1], j) if j else o["row"]), "A_g": o["A_g"], "rho": o.get("rho", 1.0)}
                              for j, gd in enumerate(o["turn_gids"])]
            for q in (o["turns"] if o.get("chain") else [o]):
                i = row_of.get(q["row"])
                ref = self._ref_lp(q.get("gid"))
                n = int(float(Ltok[i])) if i is not None else -1
                if ref is None or len(ref) != n:
                    q.update(skip="row missing" if i is None else "ref_lp " + ("missing" if ref is None else f"length {len(ref)} != {n}"))
                    logger.error("gpk1: guided row %s (gid %s) not trained: %s", q["row"], q.get("gid"), q["skip"])
                    continue
                ids = resp[i, :max(n, 1)].tolist()
                tc = next((p for p, t in enumerate(ids) if t == self.stop_id), n)
                fam = info[i]["fam"]
                fm = self._fc_mask(fam, ids[:tc]) + [1] + (self._fc_mask(fam, ids[tc + 1:n]) if tc + 1 < n else [])
                fm = fm[:n]
                rho = float(q.get("rho", 1.0))
                q.update(mfc=int(sum(fm)), fc_masked=int(n - sum(fm)), len=n)
                off_rows.append((i, q, fm, ref))
                Z_pg += rho * float(sum(fm))
        Z_pg = max(Z_pg, 1.0)
        for i, a in on_rows:
            A[i] += m[i] * (a / Z_pg)
            W[i] = m[i] * (self.beta_kl / max(Z_on, 1.0))
        ratios = []                                         # r_t of every trained guided token (records)
        for i, o, fm, ref in off_rows:
            n = len(fm)
            r = torch.exp((lp[i, :n] - torch.as_tensor(ref, dtype=lp.dtype)).clamp(-20.0, 20.0))
            w = torch.where(r <= CLIP_R, r, torch.zeros_like(r))   # final form item 2: r_t, zero above 1.2
            fmt = torch.tensor(fm, dtype=m.dtype)
            A[i, :n] += m[i, :n] * fmt * w * (o["rho"] * o["A_g"] / Z_pg)
            sel = (m[i, :n] > 0) & (fmt > 0)
            if bool(sel.any()):
                rs = r[sel]
                ratios.extend(rs.tolist())
                o["r_mean"] = float(rs.mean())
                o["r_clip_share"] = float((rs > CLIP_R).double().mean())
                o["w_mean"] = float(w[sel].mean())
        zf = defaultdict(float)
        for i in anc:
            zf[info[i]["fam"]] += float(Ltok[i])
        for i in anc:
            W[i] = m[i] * (self.beta_anc / max(zf[info[i]["fam"]], 1.0))

        # |coefficient| accounting (the KL term's coefficient on log pi: W |1 - pi_ref / pi| at the old pass)
        r_ = (rlp - lp).clamp(-20, 20)
        klc = (W * (1.0 - torch.exp(r_)).abs() * m)
        on_ix = [i for i, _ in on_rows]
        off_ix = [i for i, _, _, _ in off_rows]
        coef = {"pg_on": float(A[on_ix].abs().sum()) if on_ix else 0.0,
                "pg_off": float(A[off_ix].abs().sum()) if off_ix else 0.0,
                "kl_tgt": float(klc[on_ix].sum()) if on_ix else 0.0}
        for f_ in ("T2pub", "T3"):
            ix = [i for i in anc if info[i]["fam"] == f_]
            coef[f"kl_anc_{f_}"] = float(klc[ix].sum()) if ix else 0.0
        tot = sum(coef.values())
        shares = {k: (v / tot if tot > 0 else 0.0) for k, v in coef.items()}

        zero = torch.zeros_like(m)
        out = TensorDict({"advantages": response_to_nested((A * N).float(), nested_mask),
                          "returns": response_to_nested((A * N).float(), nested_mask),
                          "rollout_is_weights": response_to_nested((W * N).float(), nested_mask),
                          "sgo_b": response_to_nested(zero.float(), nested_mask),
                          "sgo_stopw": response_to_nested(zero.float(), nested_mask)}, batch_size=len(keys))
        put = tq.kv_batch_put(keys=keys, partition_id=pid, fields=out)

        try:
            self._gpk_progress(vhat, metrics)
            self._gpk_records(keys, info, anc, m, lp, rlp, resp, N, Z_pg, Z_on, zf, sig, rms_now, A_on, x_on, u_on,
                              A_off, off_rows, on_rows, ratios, coef, shares, aret, contrast, metrics)
        except Exception:                                   # noqa: BLE001  a record must never stop the step
            logger.exception("gpk1: records failed")
        fields = list(put.fields) if getattr(put, "fields", None) is not None else None
        return KVBatchMeta(partition_id=pid, keys=keys, tags=list(batch.tags), fields=fields,
                           extra_info=dict(getattr(batch, "extra_info", None) or {}))

    # ── progress and records ──────────────────────────────────────────────────────────────────────────────────────
    def _gpk_progress(self, vhat: Dict[tuple, float], metrics: dict) -> None:
        T = self._gpk_T
        by_st = defaultdict(list)
        by_cell = defaultdict(list)
        for k, v in vhat.items():
            t = T[k]
            if t["half"] == "fixed" and t["guided"] is None:
                by_st[str(t["stratum"])].append(v)
                by_cell[str(t["cell"])].append(v)
        st_means = {k: float(np.mean(v)) for k, v in by_st.items() if len(v) >= 4}
        rate_all, n_bud, n_all, cells = self._gpk_rate
        rec = {"time": time.time(), "mode": "gpg_gpk1i", "step": int(getattr(self, "global_steps", 0)),
               "fixed_trajectories": int(sum(len(v) for v in by_st.values())),
               "progress": float(np.mean(list(st_means.values()))) if st_means else None,
               "by_stratum": st_means, "by_cell": {c: float(np.mean(v)) for c, v in by_cell.items()},
               "strata": len(st_means), "think_budget": rate_all, "think_budget_n": [n_bud, n_all],
               "think_budget_by_cell": {k: [v[0], v[1], v[0] / v[1]] for k, v in sorted(cells.items())}}
        metrics["dopt/progress_fixed"] = rec["progress"] if rec["progress"] is not None else float("nan")
        metrics["gpk/think_budget_all"] = rate_all
        run = os.environ.get("DOPT_B1_RUN")
        if run:
            with open(os.path.join(run, "progress.jsonl"), "a") as fh:
                fh.write(json.dumps(rec) + "\n")
        self._gpk_rec = {"progress": rec}

    def _gpk_records(self, keys, info, anc, m, lp, rlp, resp, N, Z_pg, Z_on, zf, sig, rms_now, A_on, x_on, u_on,
                     A_off, off_rows, on_rows, ratios, coef, shares, aret, contrast, metrics):
        T, grp = self._gpk_T, self._gpk_grp
        kl = defaultdict(list)
        for i, x in enumerate(info):
            if not x:
                continue
            mm = m[i] > 0
            if not bool(mm.any()):
                continue
            r = (rlp[i] - lp[i])[mm].clamp(-20, 20)
            k3 = (torch.exp(r) - r - 1.0).clamp(-10, 10)
            key = (x["fam"] + ("|guided" if x.get("guided") is not None else "")) if x["kind"] == "target" \
                else f"anchor|{x['fam']}"
            kl[key].append(float(k3.mean()))
        cells = defaultdict(lambda: defaultdict(float))
        for k, t in T.items():
            c = cells[f"{t['cell']}#{t['half']}"]
            c["traj"] += 1
            c["guided"] += int(t["guided"] is not None)
            c["valued"] += int(t["valued"])
            c["mfail"] += int(t["mfail"])
            c["G_pos"] += int(t["G"] > 0)
            c["t1_gate_off"] += int(not t["t1_gate"])
        for u, g in grp.items():
            if g["on"]:
                c = cells[f"{T[g['on'][0]]['cell']}#{T[g['on'][0]]['half']}"]
                c["groups"] += 1
                c["contrast_groups"] += int(bool(contrast.get(u)))
        ag = defaultdict(list)
        why = defaultdict(lambda: defaultdict(int))
        for k, o in A_off.items():
            ag[o["cell"]].append(o["A_g"])
            why[o["cell"]]["admitted" if o["admit"] else str(o["why"])] += 1
        rec = {"step": int(self.global_steps), "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "N": N, "Z_PG": Z_pg,
               "Z_on": Z_on, "Z_anchor": dict(zf), "scale": sig, "ranges": rms_now,
               "rows_on": len(on_rows), "rows_off": len(off_rows), "anchor_rows": len(anc),
               "A_on_abs_mean": float(np.mean([abs(v) for v in A_on.values()])) if A_on else None,
               "x_rms_by_cell": {}, "A_g": {c: {"n": len(v), "pos": int(sum(1 for z in v if z > 0)),
                                               "mean": float(np.mean(v))} for c, v in ag.items()},
               "rho": [o["rho"] for _, o, _, _ in off_rows],
               "r_t": ({"n": len(ratios), "mean": float(np.mean(ratios)), "median": float(np.median(ratios)),
                        "clip_share": float(np.mean([x > CLIP_R for x in ratios]))} if ratios else None),
               "coef_abs": coef, "coef_share": shares, "kl": {k: float(np.mean(v)) for k, v in kl.items()},
               "cells": {c: dict(v) for c, v in cells.items()}, "think_len": dict(getattr(self, "_gpk_lenrec", {}) or {}),
               "progress": (self._gpk_rec or {}).get("progress"),
               "guided_admission": {c: dict(v) for c, v in why.items()},
               "guided": [{k2: o.get(k2) for k2 in ("cell", "prefix_id", "gid", "A_g", "G_g", "D_g", "base", "max_on",
                                                    "admit", "why", "rho", "len", "mfc", "fc_masked", "r_mean",
                                                    "r_clip_share", "w_mean", "skip", "n_sess", "A_g_clipped", "chain",
                                                    "turns")} for o in A_off.values()],
               "trajectories": [{k2: t.get(k2) for k2 in ("cell", "half", "prefix_id", "uid", "sess", "G", "D", "R_T",
                                                          "guided", "n_traces", "gid", "clean0", "kind0", "mfail",
                                                          "budget_any", "fail_any", "tmax", "turns", "t1_gate", "sgo_val",
                                                          "u_left_out", "chain")}
                                | {"A_ret": aret.get(k), "x": x_on.get(k), "u": u_on.get(k), "A": A_on.get(k)}
                                for k, t in T.items()]}
        by_c = defaultdict(list)
        for k, v in x_on.items():
            by_c[T[k]["cell"]].append(v)
        rec["x_rms_by_cell"] = {c: float(np.sqrt(np.mean(np.square(v)))) for c, v in by_c.items()}
        ab = defaultdict(list)                              # gpk1g: mean |A| per cell (unguided A_i, admitted guided A_g)
        for k, v in A_on.items():
            ab[T[k]["cell"]].append(abs(v))
        for o in A_off.values():
            if o["admit"]:
                ab[o["cell"] + "|guided"].append(abs(o["A_g"]))
        rec["A_abs_mean_by_cell"] = {c: float(np.mean(v)) for c, v in ab.items()}
        rec["u_error_groups"] = dict(getattr(self, "_gpk_u_err", {}) or {})
        with open(os.path.join(self.dopt_run, "gpk_records.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        with open(os.path.join(self.dopt_run, "anchor_texts", f"step{int(self.global_steps):05d}.jsonl"), "w",
                  encoding="utf-8") as f:
            for i in anc:
                ids = [int(t) for t, mm in zip(resp[i].tolist(), m[i].tolist()) if mm > 0]
                f.write(json.dumps({"key": keys[i], "family": info[i]["fam"], "prefix_id": info[i]["prefix_id"],
                                    "think_end": info[i]["think_end"], "tokens": len(ids),
                                    "text": self.tokenizer.decode(ids, skip_special_tokens=False)}) + "\n")
        for k_, v in rec["kl"].items():
            metrics[f"gpk/kl/{k_}"] = v
        for k_, v in shares.items():
            metrics[f"gpk/share/{k_}"] = v
        for c, v in (sig.get("div") or {}).items():
            metrics[f"gpk/div/{c}"] = float(v)
        for c, v in (sig.get("clip") or {}).items():
            if v.get("on_share") is not None:
                metrics[f"gpk/clip_on/{c}"] = float(v["on_share"])
        if sig.get("ref") is not None:
            metrics["gpk/S_ref"] = float(sig["ref"])
        metrics["gpk/rows_off"] = float(len(off_rows))
        metrics["gpk/rows_on"] = float(len(on_rows))


# ── entry point: TaskRunnerV1 body running GpkTrainerSync ──
@ray.remote
class GpkTaskRunner:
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
        assert config.trainer.v1.trainer_mode == "sync", "gpk1 runs the V1 sync path"
        config.transfer_queue.enable = True
        pprint(OmegaConf.to_container(config, resolve=True))
        OmegaConf.resolve(config)
        self.config = config
        tq.init(config.transfer_queue)
        succeeded = False
        try:
            self.trainer = GpkTrainerSync(config=config)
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
    """python -m dopt_rl.trainer_gpk1 --config-path=<impl>/configs --config-name=b1_9b_gpk1 [overrides]"""
    import dopt_rl.adv      # noqa: F401
    from verl.trainer.main_ppo import run_ppo
    from verl.trainer.ppo.utils import need_critic, need_reference_policy
    from verl.utils.config import validate_config
    from verl.utils.device import auto_set_device
    auto_set_device(config)
    validate_config(config=config, use_reference_policy=need_reference_policy(config),
                    use_critic=need_critic(config))
    OmegaConf.resolve(config)
    run_ppo(config, task_runner_class=GpkTaskRunner)


if __name__ == "__main__":
    main()
