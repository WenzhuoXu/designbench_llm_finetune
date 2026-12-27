"""tlc17 (path stage 17, 12-27): one unit of a slot = one reply to the slot's prompt, its design simulated once, the whole episode log written.

A slot item (extra_info["tlc"], pool_tlc17.py) opens the slot's own episode log at its last decision, generates one reply with the installed two-request
decision and returns its row; the solve and the episode log with this decision appended follow in the background, their record in <log>.res.json (the
trainer applies one of the eight logs as the slot's next state). Anchor items take the installed path (agent_loop.py) unchanged."""
from __future__ import annotations

import logging
import os
import time
from typing import List
from uuid import uuid4

from verl.experimental.agent_loop.agent_loop import AgentLoopMetrics

from dopt_rl.agent_loop import AgentLoopOutput, DoptB1AgentLoop, _defer_start, _global_steps, _harness_pool

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


class TlcAgentLoop(DoptB1AgentLoop):

    async def _session(self, sampling_params, info, uid, sess, step) -> List[AgentLoopOutput]:
        tl = info.get("tlc")
        if not tl:
            return await DoptB1AgentLoop._session(self, sampling_params, info, uid, sess, step)
        if self.pp <= 0:
            raise RuntimeError("tlc17: the 9B measurement sampler needs presence_penalty > 0")
        hp = _harness_pool(self.model_path)
        meta = self._meta_sampling(sampling_params, step)
        key = f"{uid}_{sess}_{uuid4().hex[:8]}"
        log_path = os.path.join(self.log_dir, f"step{step:05d}", f"s{int(tl['slot']):02d}_e{int(tl['ep'])}_c{int(tl['c0'])}__{uid}__s{sess}.jsonl")
        t0 = time.time()
        h = await hp.acquire()
        opened = handed = False
        try:
            res = await hp.call(h, "open", key=key, info=info, meta=meta, k_calls=1, k_dec_max=1, answer_cap=self.cap)
            if res.get("mismatch"):
                logger.warning("tlc17: slot %s restore mismatches %s: no row", tl, res["mismatch"])
                return []
            opened = True
            nxt = res["next"]
            if nxt.get("P") is None:
                logger.warning("tlc17: slot %s has no prompt (%s): no row", tl, nxt.get("why"))
                return []
            P = list(nxt["P"])
            t1 = time.time()
            d = await self._decide2(uuid4().hex, P, dict(sampling_params), int(res["think_budget"]), list(hp.close_ids))
            t2 = time.time()

            async def fin():
                """The solve and the log, after the row is handed back: the reference pass runs meanwhile; the trainer reads this record
                (trainer_tlc17.py _settle) before the advantages."""
                ended = False
                try:
                    st = await hp.call(h, "step", key=key, reply=d["reply"])
                    t3 = time.time()
                    en = await hp.call(h, "end", key=key, log_path=log_path, value=False)
                    ended = True
                finally:
                    if not ended:
                        hp.notify(h, "close", key=key)
                    hp.release(h)
                return {"row": {k: st.get(k) for k in ("kind", "call", "parent", "action", "node", "c_abs")},
                        "tlc": {**dict(st["tlc"]), "end_calls": int(en["end_calls"]), "upto": int(en["decisions_end"]), "done": bool(en["done"]),
                                "fits": en["end_fit"] is not None, "feas_end": bool(en["feasible_end"]), "t_sim": t3, "t_end": time.time()}}

            _defer_start(log_path + ".res.json", fin())
            handed = True
        finally:
            if not handed:
                if opened:
                    hp.notify(h, "close", key=key)
                hp.release(h)
        resp = d["think"] + d["close"] + d["ans"]
        mask = [1] * len(d["think"]) + [0] * len(d["close"]) + [1] * len(d["ans"])
        lps = d["tl"] + [0.0] * len(d["close"]) + d["al"]
        gmin, gmax = _global_steps(d["xfs"], max(0, step - 1))
        o = AgentLoopOutput(
            prompt_ids=P, response_ids=resp, response_mask=mask,
            response_logprobs=lps if sampling_params.get("logprobs") else None,
            num_turns=2, metrics=AgentLoopMetrics(),
            extra_fields={
                "min_global_steps": gmin, "max_global_steps": gmax, "kept": d.get("kept"),
                "dopt": {
                    "j": 0, "c": 0, "r": 0.0, "u": 0.0, "kind": None, "call": None, "parent": None, "action": None,   # _settle fills them
                    "think_end": d["reply"]["think_end"],
                    "think_tokens": d["reply"]["think_tokens"], "answer_tokens": len(d["ans"]), "gen_requests": d["n_req"],
                    "hidden_stop": d.get("hidden_stop", 0), "cached": (d["xfs"][0] or {}).get("num_cached_tokens"),
                    "prefix_id": info["prefix_id"], "stratum": info["stratum"], "family_id": info["family_id"], "phase0": "repair",
                    "prompt_len": len(P), "k_used": nxt.get("k_used"), "node": None, "lin": True, "c_abs": None,
                    "k_calls": 1, "rep": None, "Gp": None, "D": None, "pv": False,
                    "sgo": {"cell": tl["cell"], "half": "slot", "R_T": None, "guided": None},
                    "tlc": {**{k: tl[k] for k in ("slot", "ep", "cell", "c0")}, "problem_id": info["problem_id"],
                            "log": log_path, "res": log_path + ".res.json", "t_open": t0, "t_gen0": t1, "t_gen1": t2}}})
        o.reward_score = 0.0
        o.extra_fields["reward_extra_info"] = {"R": 0.0, "G": 0.0, "n_dec": 1.0, "feasible_end": 0.0}
        o.extra_fields["dopt_session"] = None
        return [o]
