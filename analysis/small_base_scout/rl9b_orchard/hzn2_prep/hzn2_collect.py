"""hzn2 collection (coordinator 12-08 14:20): does an action from a stronger source keep its lead when cs3 continues?
Same instrument as hzn1 (hzn1_prep/hzn_collect.py; this file differs only where marked hzn2): rollout only, cs3 =
merged_run3 without adapter, the training sampler (T 1.0, top-p .95, top-k 20, presence 1.5, think 8,000 force-closed,
answer cap 1,024, max-model-len 131072), the stage's OpenAI vLLM servers.

  starts   starts_hzn2.jsonl: 100 decision states of the seed-0 Flash teacher episodes (hzn2_draw.py), 25 per family
  phase A  sibling i = 0: the teacher's stored reply replayed (hzn2): Episode.from_log of the teacher log up to
           t_upto = upto + n_t (decision upto, plus upto+1 when upto was a free revisit), no model call; the A log is
           that state, its meta counts the calls from the start state (start_calls = the state before the teacher's
           decision). Siblings i = 1..3: cs3 from the start state as in hzn1 (seed i, 1 counted call, at most 2 decisions)
  phase B  every A log's end state x continuation m = 0..2 by cs3, exactly as hzn1 (9 counted calls, budget end or
           18 decisions; seed 10 (i + 1) + m)
Resume, sharding (s // 4) % N, solver slots: as hzn1.

  PYTHONPATH=<harness> $DOPT_PY hzn2_collect.py --starts S.jsonl --pool TEACHER_DIR --out RUN_DIR --base-url U1,U2,..       --model base --tokenizer MODEL_DIR --shard j --nshards N --conc C --solve-slots K
"""
from __future__ import annotations

import argparse
import functools
import json
import os
import sys
import threading
import time
import traceback
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

from dopt.context import context_record, fit_messages
from dopt.episode import Episode
from dopt.families import make_env
from dopt.fmt import require_format_v2
from dopt.llm import ContextOverflow, LLMActor, decision_seed, load_tokenizer
from dopt.replay import read_log

N_SIB, N_CONT = 4, 3
A_CALLS, A_DEC = 1, 2
B_CALLS, B_DEC = 9, 18


def jdump(obj, path):
    tmp = f"{path}.tmp{threading.get_ident()}"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, sort_keys=True)
    os.replace(tmp, path)


def jload(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def write_ep(ep, path):
    tmp = f"{path}.tmp{threading.get_ident()}"
    ep.write(tmp)
    os.replace(tmp, path)


@functools.lru_cache(maxsize=256)
def _records(path):
    return tuple(read_log(path)[0])


class Run:
    def __init__(self, a):
        self.a = a
        self.tok = load_tokenizer(a.tokenizer)
        self.solve = threading.Semaphore(a.solve_slots)
        self.lock = threading.Lock()
        self.n = {"A_done": 0, "B_done": 0, "failed": 0, "decisions": 0}
        self.t0 = time.time()

    def actor(self, seed):
        a = self.a
        return LLMActor(a.base_url, a.model, self.tok, answer_cap=1024, max_model_len=131072, temperature=1.0,
                        top_p=0.95, top_k=20, presence_penalty=1.5, seed=seed, actor_id=a.actor_id,
                        checkpoint=a.checkpoint, keep_token_ids=False)

    # one continuation: the decision loop of dopt/llm.py run_llm_episode with harness_worker's limits and lean context
    def cont(self, ep, actor, start_calls, k_calls, k_dec_max, n_dec, partial):
        while True:
            if ep.done:
                return "done", n_dec
            if ep.calls - start_calls >= k_calls:
                return "calls", n_dec
            if n_dec >= k_dec_max:
                return "decisions", n_dec
            msgs, k_used, plen = fit_messages(ep, actor.count, actor.max_model_len, ep.think_budget,
                                              actor.answer_cap + len(actor.close_ids))
            ctx = context_record(msgs, k_used, plen)
            ctx.pop("messages", None)
            try:
                rep = actor.reply(msgs, ep.think_budget, decision_seed(ep, actor.seed))
            except ContextOverflow:
                return "overflow", n_dec
            with self.solve:
                ep.step_reply(rep, context=ctx, actor=actor.meta)
            n_dec += 1
            write_ep(ep, partial)
            with self.lock:
                self.n["decisions"] += 1

    def task(self, kind, e, i, m=None):
        """kind A: from the pool prefix; kind B: from the finished A log of sibling i."""
        a = self.a
        s = int(e["s"])
        name = f"s{s:03d}_i{i}" if kind == "A" else f"s{s:03d}_i{i}_m{m}"
        out = os.path.join(a.out, kind, name + ".jsonl")
        meta_p, partial = out[:-6] + ".meta", out + ".partial"
        meta = jload(meta_p)
        if meta and meta.get("end") and os.path.exists(out):
            return meta                                   # finished in an earlier run
        if meta and meta.get("final_fail"):
            return meta
        k_calls, k_dec = (A_CALLS, A_DEC) if kind == "A" else (B_CALLS, B_DEC)
        actor = self.actor(seed=i if kind == "A" else 10 * (i + 1) + m)
        env = make_env(e["family"])
        if meta and os.path.exists(partial):              # resume a checkpointed continuation
            ep, mism = Episode.from_log(list(read_log(partial)[0]), env, resolve=False)
            if mism:
                ep = None
        else:
            ep = None
        teacher = kind == "A" and i == 0                  # hzn2: the teacher's stored reply as sibling 0
        if ep is None:
            if kind == "A":
                src = os.path.join(a.pool, e["log"])
                upto = int(e["t_upto"]) if teacher else int(e["upto"])
            else:
                src, upto = os.path.join(a.out, "A", f"s{s:03d}_i{i}.jsonl"), None
            ep, mism = Episode.from_log([dict(r) for r in _records(src)], env, upto=upto, resolve=False,
                                        branch=True, actor=actor.meta, method="hzn2")   # copies as harness_worker
            if mism:
                meta = {"kind": kind, "s": s, "i": i, "m": m, "final_fail": f"restore mismatch {mism[:2]}"}
                jdump(meta, meta_p)
                return meta
            if teacher:                                    # hzn2: counted from the state before the teacher's decision
                meta = {"kind": kind, "s": s, "i": i, "m": m, "src": src, "src_upto": upto, "teacher": True,
                        "start_calls": int(e["calls"]), "start_decisions": int(e["upto"]), "B": int(ep.B),
                        "k_calls": k_calls, "k_dec_max": k_dec, "episode_id": ep.episode_id,
                        "prefix_id": e["prefix_id"], "problem_id": e["problem_id"], "family_id": e["family_id"],
                        "stratum": e["stratum"], "phase0": e["phase"], "s_P": e["s_P"], "started": time.time()}
                write_ep(ep, out)
                meta.update({"end": time.time(), "why": "teacher", "n_dec": int(e["t_n"]), "end_calls": int(ep.calls),
                             "calls_made": int(ep.calls) - int(e["calls"]), "done": bool(ep.done),
                             "phase_end": "improve" if ep.incumbent() is not None else "repair"})
                jdump(meta, meta_p)
                with self.lock:
                    self.n["A_done"] += 1
                return meta
            meta = {"kind": kind, "s": s, "i": i, "m": m, "src": src, "src_upto": upto,
                    "start_calls": int(ep.calls), "start_decisions": len(ep.records), "B": int(ep.B),
                    "k_calls": k_calls, "k_dec_max": k_dec, "episode_id": ep.episode_id,
                    "prefix_id": e["prefix_id"], "problem_id": e["problem_id"], "family_id": e["family_id"],
                    "stratum": e["stratum"], "phase0": e["phase"], "s_P": e["s_P"], "started": time.time()}
            jdump(meta, meta_p)
            write_ep(ep, partial)
        n_dec = len(ep.records) - int(meta["start_decisions"])
        why, n_dec = self.cont(ep, actor, int(meta["start_calls"]), k_calls, k_dec, n_dec, partial)
        write_ep(ep, out)
        meta.update({"end": time.time(), "why": why, "n_dec": n_dec, "end_calls": int(ep.calls),
                     "calls_made": int(ep.calls) - int(meta["start_calls"]), "done": bool(ep.done),
                     "phase_end": "improve" if ep.incumbent() is not None else "repair"})
        jdump(meta, meta_p)
        try:
            os.remove(partial)
        except OSError:
            pass
        with self.lock:
            self.n[kind + "_done"] += 1
        return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--starts", required=True)
    ap.add_argument("--pool", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", default="base")
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--actor-id", default=None)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--conc", type=int, default=25)
    ap.add_argument("--solve-slots", type=int, default=6)
    a = ap.parse_args()
    require_format_v2()
    for d in ("A", "B"):
        os.makedirs(os.path.join(a.out, d), exist_ok=True)
    starts = [json.loads(l) for l in open(a.starts, encoding="utf-8") if l.strip()]
    mine = [e for e in starts if (int(e["s"]) // 4) % a.nshards == a.shard]
    R = Run(a)
    stop = os.path.join(a.out, "STOP")
    print(f"shard {a.shard}/{a.nshards}: {len(mine)} starts, conc {a.conc}, solve slots {a.solve_slots}", flush=True)
    with ThreadPoolExecutor(a.conc) as ex:
        fut = {}
        for e in mine:
            for i in range(N_SIB):
                fut[ex.submit(R.task, "A", e, i)] = ("A", e, i, None)
        last = 0.0
        while fut:
            done, _ = wait(list(fut), timeout=60, return_when=FIRST_COMPLETED)
            for f in done:
                kind, e, i, m = fut.pop(f)
                try:
                    meta = f.result()
                except Exception:                     # noqa: BLE001  endpoint / harness failure: rerun next pass
                    R.n["failed"] += 1
                    print(f"FAILED {kind} s{e['s']} i{i} m{m}: {traceback.format_exc()[-1500:]}", flush=True)
                    continue
                if kind == "A" and meta.get("end") and not os.path.exists(stop):
                    for mm in range(N_CONT):
                        fut[ex.submit(R.task, "B", e, i, mm)] = ("B", e, i, mm)
            if time.time() - last > 300 or not fut:
                last = time.time()
                print(f"{time.strftime('%F %T')} shard {a.shard}: {json.dumps(R.n)} in flight/queued {len(fut)} "
                      f"elapsed {int(time.time() - R.t0)} s", flush=True)
            if os.path.exists(stop):
                print("STOP file: no new tasks; in-flight continuations keep their checkpoints", flush=True)
                for f in list(fut):
                    f.cancel()
                break
    sys.exit(1 if R.n["failed"] else 0)


if __name__ == "__main__":
    main()
