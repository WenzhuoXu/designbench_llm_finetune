"""gst18 trainer (path stage 18, 12-29; STAGE18_ORDER.md): trainer_tlc17.py with the level of a budget-ended reply changed. Turn-level sibling RL on live T1
chains, exact serving and sampler-true path of stage 15.

  units       56 slots (pool_gst18.py: 24 design-0 chains, 24 generated starts, 8 T1s), 8 replies each from the identical prompt; 64 anchor rows
  level       L(d) of the reply's own design (gst_level.py, written by the harness worker), a budget-ended reply included when its design was simulated;
              -Q_FEAS for a reply without a new simulated design (refused, malformed, unfinished, revisit)
  advantage   as stage 17: x_i = w(c) L_i, centred on the group mean, / max(1, S_cell / S_ref), clip at +-S_ref, re-centred; then the L part of a
              budget-ended reply with a simulated design is capped at 0 from above (nothing is added to its siblings); + u~_i unchanged
  loss, KL, anchors   as stage 17
  progress    mode gpg_gst18: stage 17's series over the design-0 T1pub chains only; the generated and T1s chains are in the record beside it
Launch (one Orchard node, 4 H100; scripts/gst_stage_9b.sh):
  python -m dopt_rl.trainer_gst18 --config-path=<impl>/configs --config-name=b1_9b_gst18
"""
from __future__ import annotations

import io
import json
import logging
import os
import tarfile
import time
from collections import defaultdict
from pprint import pprint
from typing import Dict, List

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

from dopt_rl import sampler_true as ST
from dopt_rl.adv import SCALE_BETA, SCALE_MIN_ROWS_BRANCH
from dopt_rl.trainer import DoptTrainerSync, _atomic_json, _extra_fields, _row_table
from dopt_rl.pool_gst18 import D0, GEN
from dopt_rl.trainer_mpr1 import INVALID, THINK_BUDGET, THINK_CAP, MprTrainerSync

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "INFO"))

MODE = "gpg_gst18"
SERIES_FROM = 41
T1, T1S = "T1pub|repair", "T1s|repair"
CELLS = (T1, T1S)
MARK = {T1: 3.0, T1S: 5.0}                       # losses_mpr1.CELL_KEYS order
EPS = 1e-12
Q_FEAS = 0.5                                     # dopt/score.py = tlc_level.Q_FEAS (harness python)
NEW = frozenset({"solve", "divergence", "archive"})   # a new simulated design
SETTLE_S = 1800.0                                # a solve has its own 180 s limit; three harness processes a worker, 28 replies


def w_call(c: int) -> float:
    return 0.3 + 0.7 * (41 - int(c)) / 40.0


class GstTrainerSync(MprTrainerSync):

    # ── the slot table follows the step ───────────────────────────────────────────────────────────────────────────
    def prepare_step(self) -> dict:
        if self.train_dataloader_it is None:                 # the first iterator loads data.pt into the data set: before the table is read, not after
            self.train_dataloader_it = iter(self.train_dataloader)
        ds = self.train_dataset
        if ds.sync(int(self.global_steps) - 1):
            logger.warning("gst18: slot table of update %d read back", int(self.global_steps) - 1)
        c = self._rollout_cache_path()                       # a rollout whose solves were not all in when the trainer stopped is drawn again
        if os.path.exists(c) and not os.path.exists(self._settled_path(self.global_steps)):
            os.remove(c)
            logger.warning("gst18: rollout cache of update %d dropped: its solves are not complete", int(self.global_steps))
        out = super().prepare_step()
        if ds.update != int(self.global_steps) - 1:
            raise RuntimeError(f"gst18: slot table of update {ds.update} at step {self.global_steps}")
        return out

    def _save_checkpoint(self):
        """The slot table and the slots' episode logs travel with the checkpoint (Drive copies the folder)."""
        try:
            ds = self.train_dataset
            d = os.path.join(self.config.trainer.default_local_dir, f"global_step_{int(self.global_steps)}")
            os.makedirs(d, exist_ok=True)
            p = os.path.join(d, "slots.tar.gz")
            with tarfile.open(p + ".tmp", "w:gz") as t:
                b = json.dumps(ds.state_dict()).encode()
                ti = tarfile.TarInfo("table.json")
                ti.size = len(b)
                t.addfile(ti, io.BytesIO(b))
                if os.path.exists(self.scale_path):
                    t.add(self.scale_path, arcname="gpk_scale.json")
                for s in ds.slots:
                    if "/chains/" in s["log"]:
                        t.add(s["log"], arcname="chains/" + s["log"].split("/chains/", 1)[1])
            os.replace(p + ".tmp", p)
        except Exception:                                   # noqa: BLE001  <run>/slots and <run>/chains hold the same
            logger.exception("gst18: slots.tar.gz not written")
        DoptTrainerSync._save_checkpoint(self)

    # ── 1. rows ────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
    def _balance_batch(self, batch: KVBatchMeta, metrics, logging_prefix="global_seqlen", keep_minibatch=False):
        keys, tags = list(batch.keys), list(batch.tags)
        if not keys:
            raise RuntimeError("no rows in this update: every session returned no decision")
        pid = batch.partition_id
        self._early = None
        efs = _extra_fields(pid, keys)
        rows = _row_table(keys, efs)
        if not getattr(self, "_cached_step", False):
            self._save_rollout_cache(pid, keys, tags)
        paid, anchors = [], []
        for i, (r, e) in enumerate(zip(rows, efs)):
            d = e.get("dopt") or {}
            r.update({"sgo": d.get("sgo"), "kind": d.get("kind"), "think_tokens": int(d.get("think_tokens") or 0), "action": d.get("action"),
                      "tlc": d.get("tlc"), "answer_tokens": d.get("answer_tokens")})
            if str(r["uid"]).startswith("pad"):
                continue
            if r.get("kl_anchor"):
                f = str(r["family_id"] or "")
                r["anchor_fam"] = f if f in ("T3", "T4", "T1pub") else "T2pub"
                anchors.append(i)
            elif r["tlc"]:
                paid.append(i)
        self._tlc = {"rows": rows, "paid": paid, "anchors": anchors, "ended": [], "chosen": {}}
        self._row_i = {k: i for i, k in enumerate(keys)}
        self._gpk_rate = self._pooled_rate(rows, anchors)
        try:
            rm = tq.kv_batch_get(keys=keys, partition_id=pid, select_fields=["response_mask"])["response_mask"]
            rlen = (rm.offsets().diff() if rm.is_nested else torch.full((len(keys),), rm.shape[1])).tolist()
            plen = [int(r.get("prompt_len") or 0) for r in rows]
            metrics.update({"gpk/gen_resp_tokens": float(sum(rlen)), "gpk/gen_rows": float(len(keys)), "gpk/total_tokens": float(sum(plen) + sum(rlen)),
                            "gpk/kept_resp_tokens": float(sum(rlen)), "gpk/gen_prompt_tokens": float(sum(plen)),
                            "gpk/cached_prompt_tokens": float(sum(float((e.get("dopt") or {}).get("cached") or 0) for e in efs))})
        except Exception:                                   # noqa: BLE001
            logger.exception("gst18: token counts failed")
        self._dopt_skip_update = not paid and not anchors
        metrics.update({"dopt/rows_trained": float(len(paid) + len(anchors)), "gpk/target_trajectories": float(len(paid)), "gpk/anchor_rows": float(len(anchors))})
        self._dopt_contrast = len(paid)
        return PPOTrainerSync._balance_batch(self, batch, metrics, logging_prefix=logging_prefix, keep_minibatch=keep_minibatch)

    # ── 2. the solves, the applied replies ────────────────────────────────────────────────────────────────────────
    def _settled_path(self, step: int) -> str:
        return os.path.join(self.dopt_run, "slots", f"settled{int(step):05d}")

    def _settle(self, metrics: dict) -> None:
        """Every reply's solve record (agent_loop_tlc17.py fin(): written while the reference pass ran), then the slot table's next state.
        A reply whose harness session failed has no record: it keeps its KL weight and leaves the group and the draw of the successor."""
        rows, paid, t0 = self._tlc["rows"], self._tlc["paid"], time.time()
        left, lost = [i for i in paid if rows[i]["tlc"].get("res")], []
        while left and time.time() - t0 < SETTLE_S:
            nxt = []
            for i in left:
                t = rows[i]["tlc"]
                try:
                    with open(t["res"], encoding="utf-8") as f:
                        res = json.load(f)
                except FileNotFoundError:
                    nxt.append(i)
                    continue
                if "error" in res:
                    lost.append((i, res["error"]))
                else:
                    t.update(res["tlc"])
                    rows[i].update({k: res["row"].get(k) for k in ("kind", "parent", "action")})
            left = nxt
            if left:
                time.sleep(1.0)
        for i, why in lost + [(i, "no record") for i in left]:
            rows[i]["tlc"]["lost"] = True
            logger.warning("gst18: reply %s has no solve: %s", rows[i]["tlc"].get("log"), str(why)[-300:])
        metrics["tlc/settle_wait_s"], metrics["tlc/lost_replies"] = time.time() - t0, float(len(lost) + len(left))
        ok = [i for i in paid if not rows[i]["tlc"].get("lost")]
        by_slot = defaultdict(list)
        for i in ok:
            floor = str(rows[i]["kind"]) not in NEW             # a budget-ended reply with a simulated design carries that design's level
            rows[i]["tlc"]["Lp"] = -Q_FEAS if floor else float(rows[i]["tlc"]["L"])
            by_slot[int(rows[i]["tlc"]["slot"])].append(dict(rows[i]["tlc"], sess=int(rows[i]["sess"]), new=str(rows[i]["kind"]) in NEW))
        ds = self.train_dataset
        self._tlc.update(ds.end_update(int(self.global_steps), by_slot))
        metrics.update(ds.stats())
        with open(self._settled_path(self.global_steps), "w") as f:
            f.write("%d\n" % len(ok))
        try:                                                # simulation against generation, wall clock of the sessions
            t = [rows[i]["tlc"] for i in ok]
            g1, end, b = sorted(x["t_gen1"] for x in t), max(x["t_end"] for x in t), min(x["t_open"] for x in t)
            sim = [x["t_sim"] - x["t_gen1"] for x in t if x["cell"] == T1]
            metrics.update({"tlc/sim_tail_s": float(end - g1[-1]), "tlc/gen_last_reply_s": float(g1[-1] - b), "tlc/gen_p90_reply_s": float(g1[int(0.9 * (len(g1) - 1))] - b),
                            "tlc/open_s_mean": float(np.mean([x["t_gen0"] - x["t_open"] for x in t])),
                            "tlc/t1pub_solve_wait_s_mean": float(np.mean(sim)), "tlc/t1pub_solve_wait_s_max": float(max(sim))})
        except Exception:                                   # noqa: BLE001
            logger.exception("gst18: solve times not read")

    # ── 3. coefficients ───────────────────────────────────────────────────────────────────────────────────────────
    def _credit(self) -> dict:
        """Per paid row {scaled level part, u part}; the groups; the scale state (trainer_mpr1.py's per-cell S, same constants, same file)."""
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
        ranges = {c: float(np.percentile(v, 95) - np.percentile(v, 5)) for c, v in cell_ret.items() if len(v) >= SCALE_MIN_ROWS_BRANCH}
        S_used = {**{c: v for c, v in ranges.items() if v > 0.0}, **S_prev}            # a cell without a state seeds itself with this update's range
        Sa = {c: float(v) for c, v in S_used.items() if float(v) > 0.0}
        ref = float(np.median(list(Sa.values()))) if Sa else None
        div = {c: max(1.0, v / ref) for c, v in Sa.items()} if ref else {}
        S_after = dict(S_prev)
        for c, v in ranges.items():
            S_after[c] = float(v) if c not in S_prev else (1.0 - SCALE_BETA) * float(S_prev[c]) + SCALE_BETA * float(v)
        adv, uu, clip = {}, {}, {c: [0, 0] for c in CELLS}
        for g in groups:
            ix = g.pop("ix")
            if not g["on"]:
                continue
            v = [aret[i] / div.get(g["cell"], 1.0) for i in ix]
            xs = v if ref is None else [min(max(z, -ref), ref) for z in v]
            g["clipped"] = 0 if ref is None else sum(1 for z in v if abs(z) > ref)
            clip[g["cell"]][0] += g["clipped"]
            clip[g["cell"]][1] += len(ix)
            mx = float(np.mean(xs))
            u = {}
            for i in ix:
                bad = str(rows[i]["kind"]) in INVALID or str(rows[i]["think_end"]) == "budget"
                u[i] = -self.u_bad if bad else -self.u_bad * min(1.0, max(0.0, (rows[i]["think_tokens"] - THINK_CAP) / (THINK_BUDGET - THINK_CAP)))
            mu, g["capped"] = float(np.mean(list(u.values()))), 0
            for i, z in zip(ix, xs):
                adv[i], uu[i] = z - mx, u[i] - mu
                if str(rows[i]["think_end"]) == "budget" and str(rows[i]["kind"]) in NEW and adv[i] > 0.0:
                    adv[i], g["capped"] = 0.0, g["capped"] + 1
        sig = {"S_prev": S_prev, "S_used": S_used, "S_after": S_after, "ref": ref, "div": div, "ranges": ranges,
               "n_contrast": {c: len(v) for c, v in cell_ret.items()}, "clip": {c: {"on": n, "on_clip": k} for c, (k, n) in clip.items()}}
        hist[str(int(self.global_steps))] = dict(sig, time=time.time())
        try:
            _atomic_json(self.scale_path, hist)
        except OSError as e:
            logger.warning("gst18: scale state not written: %s", e)
        return {"adv": adv, "u": uu, "groups": groups, "scale": sig}

    def _compute_advantage(self, batch: KVBatchMeta, metrics: dict) -> KVBatchMeta:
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
        out = TensorDict({"advantages": response_to_nested((A * N).float(), nested_mask), "returns": response_to_nested((A * N).float(), nested_mask),
                          "rollout_is_weights": response_to_nested((W * N).float(), nested_mask), "sgo_b": response_to_nested(MK.float(), nested_mask),
                          "sgo_stopw": response_to_nested(torch.zeros_like(m).float(), nested_mask)}, batch_size=len(keys))
        put = tq.kv_batch_put(keys=keys, partition_id=pid, fields=out)
        try:
            self._records(cr, tot, paid, anc, at, m, resp, keys, {"N": N, "Z_pg": Z_pg, "Z_anc": dict(Z_anc)}, metrics)
        except Exception:                                   # noqa: BLE001  a record must never stop the step
            logger.exception("gst18: records failed")
        fields = list(put.fields) if getattr(put, "fields", None) is not None else None
        return KVBatchMeta(partition_id=pid, keys=keys, tags=list(batch.tags), fields=fields, extra_info=dict(getattr(batch, "extra_info", None) or {}))

    # ── records ───────────────────────────────────────────────────────────────────────────────────────────────────
    def _records(self, cr, tot, paid, anc, at, m, resp, keys, Z, metrics) -> None:
        rows, step = self._tlc["rows"], int(self.global_steps)
        ended = self._tlc["ended"]
        vals = [e["value"] for e in ended if e["cell"] == T1 and e["kind"] == D0 and e["value"] is not None]
        gen = [e["value"] for e in ended if e["cell"] == T1 and e["kind"] == GEN and e["value"] is not None]
        raw = float(np.mean(vals)) if vals else None
        rate, n_bud, n_all, cells = self._gpk_rate
        prog = {"time": time.time(), "mode": MODE, "step": step, "progress": raw if step >= SERIES_FROM else None, "progress_raw": raw,
                "chain_values": vals, "generated_values": gen, "levels": {c: [v["h"], sum(v["ok"]), len(v["ok"])] for c, v in self.train_dataset.lev.items()},
                "ended": [{k: v for k, v in e.items() if k != "log"} for e in ended], "think_budget": rate,
                "think_budget_n": [n_bud, n_all], "think_budget_by_cell": {k: [v[0], v[1], v[0] / v[1]] for k, v in sorted(cells.items())}}
        with open(os.path.join(self.dopt_run, "progress.jsonl"), "a") as f:
            f.write(json.dumps(prog) + "\n")
        metrics["dopt/progress_fixed"] = raw if raw is not None else float("nan")
        metrics["gpk/think_budget_all"] = rate
        by: Dict[str, dict] = {}
        for c in CELLS:
            g = [x for x in cr["groups"] if x["cell"] == c]
            ix = [i for i in paid if rows[i]["tlc"]["cell"] == c]
            val = [i for i in ix if rows[i]["tlc"].get("valued")]
            on = [abs(tot[i]) for i in ix if i in tot]
            by[c] = {"groups": len(g), "groups_on": sum(x["on"] for x in g), "replies": len(ix), "designs": len(val),
                     "invalid": sum(1 for i in ix if str(rows[i]["kind"]) in INVALID), "budget": sum(1 for i in ix if str(rows[i]["think_end"]) == "budget"),
                     "budget_valued": sum(1 for i in val if str(rows[i]["think_end"]) == "budget"), "capped": sum(int(x.get("capped") or 0) for x in g),
                     "crossing": sum(1 for i in val if rows[i]["tlc"]["feas"]), "groups_crossing": sum(1 for x in g if x["crossed"]),
                     "A_abs_mean": float(np.mean(on)) if on else 0.0, "A_L_abs_mean": float(np.mean([abs(cr["adv"][i]) for i in ix if i in tot])) if on else 0.0,
                     "u_abs_mean": float(np.mean([abs(cr["u"][i]) for i in ix if i in tot])) if on else 0.0,
                     "L_mean": float(np.mean([rows[i]["tlc"]["Lp"] for i in ix if "Lp" in rows[i]["tlc"]] or [0.0])),
                     "clip_share": (cr["scale"]["clip"][c]["on_clip"] / cr["scale"]["clip"][c]["on"]) if cr["scale"]["clip"][c]["on"] else 0.0,
                     "div": float(cr["scale"]["div"].get(c, 1.0)), "S": float(cr["scale"]["S_used"].get(c, 0.0)),
                     "revisit": sum(1 for i in ix if str(rows[i]["kind"]) == "revisit"), "p_mean": float(np.mean([rows[i]["tlc"]["p"] for i in val])) if val else None,
                     "think_mean": float(np.mean([rows[i]["think_tokens"] for i in ix])) if ix else None, "ended": sum(1 for e in ended if e["cell"] == c),
                     "ended_feasible": sum(1 for e in ended if e["cell"] == c and e["feas"]),
                     **({} if c != T1 else {f"ended_{a}_{k}": sum(1 for e in ended if e["cell"] == c and e["kind"] == k and (a == "all" or e["feas"])) for k in (D0, GEN) for a in ("all", "feasible")})}
            tag = c.split("|")[0]
            metrics.update({f"tlc/{k}/{tag}": float(v) for k, v in by[c].items() if v is not None})
        rec = {"step": step, "time": time.strftime("%Y-%m-%dT%H:%M:%S"), **Z, "cells": by, "groups": cr["groups"], "scale": cr["scale"],
               "chosen": {str(k): v for k, v in self._tlc["chosen"].items()}, "progress": prog,
               "anchors": {f: sum(1 for i in anc if rows[i]["anchor_fam"] == f) for f in ("T2pub", "T3", "T4", "T1pub")},
               "anchor_think_mean": {f: float(np.mean([rows[i]["think_tokens"] for i in anc if rows[i]["anchor_fam"] == f] or [0.0])) for f in ("T2pub", "T3", "T4", "T1pub")},
               "rows": [{**{k: rows[i]["tlc"].get(k) for k in ("slot", "ep", "problem_id", "c0", "valued", "L", "Lp", "p", "feas", "s", "late_err", "obj", "failure", "end_calls")},
                         "uid": rows[i]["uid"], "sess": int(rows[i]["sess"]), "kind": rows[i]["kind"], "parent": rows[i].get("parent"), "action": rows[i]["action"],
                         "think": rows[i]["think_tokens"], "think_end": rows[i]["think_end"], "aL": cr["adv"].get(i), "u": cr["u"].get(i), "A": tot.get(i),
                         "t": [round(rows[i]["tlc"][k] - rows[i]["tlc"]["t_open"], 1) for k in ("t_gen0", "t_gen1", "t_sim", "t_end") if k in rows[i]["tlc"]]} for i in paid]}
        with open(os.path.join(self.dopt_run, "gst18_records.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        with open(os.path.join(self.dopt_run, "anchor_texts", f"step{step:05d}.jsonl"), "w", encoding="utf-8") as f:
            for i in anc:
                b = at[i]
                ids = [int(t) for t, mm in zip(resp[b].tolist(), m[b].tolist()) if mm > 0]
                f.write(json.dumps({"key": keys[b], "family": rows[i]["anchor_fam"], "prefix_id": rows[i]["prefix_id"], "think_end": rows[i]["think_end"],
                                    "tokens": len(ids), "text": self.tokenizer.decode(ids, skip_special_tokens=False)}) + "\n")


# ── entry point: TaskRunnerV1 body running GstTrainerSync ──
@ray.remote
class GstTaskRunner:
    def __init__(self):
        self.config = None
        self.trainer = None
        self.agent_loop_manager = None

    def init_agent_loop_manager(self):
        from verl.trainer.ppo.v1 import AgentLoopManagerTQ
        from dopt_rl.pool_gst18 import BLOCKS

        class GstLoopManager(AgentLoopManagerTQ):
            def generate_sequences(self, prompts):
                """AgentLoopManagerTQ.generate_sequences with the update's items split by BLOCKS."""
                if len(prompts) != sum(BLOCKS) or len(self.agent_loop_workers) != len(BLOCKS):
                    raise RuntimeError(f"gst18: {len(prompts)} items for {len(self.agent_loop_workers)} workers, blocks {BLOCKS}")
                ray.get([w.generate_sequences.remote(c) for w, c in zip(self.agent_loop_workers, prompts.split(BLOCKS), strict=True)])

        self.agent_loop_manager = GstLoopManager.create(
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
        assert config.trainer.v1.trainer_mode == "sync", "gst18 runs the V1 sync path"
        config.transfer_queue.enable = True
        pprint(OmegaConf.to_container(config, resolve=True))
        OmegaConf.resolve(config)
        self.config = config
        tq.init(config.transfer_queue)
        succeeded = False
        try:
            self.trainer = GstTrainerSync(config=config)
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
    """python -m dopt_rl.trainer_gst18 --config-path=<impl>/configs --config-name=b1_9b_gst18 [overrides]"""
    import dopt_rl.adv      # noqa: F401
    from verl.trainer.main_ppo import run_ppo
    from verl.trainer.ppo.utils import need_critic, need_reference_policy
    from verl.utils.config import validate_config
    from verl.utils.device import auto_set_device
    auto_set_device(config)
    validate_config(config=config, use_reference_policy=need_reference_policy(config),
                    use_critic=need_critic(config))
    OmegaConf.resolve(config)
    run_ppo(config, task_runner_class=GstTaskRunner)


if __name__ == "__main__":
    main()
