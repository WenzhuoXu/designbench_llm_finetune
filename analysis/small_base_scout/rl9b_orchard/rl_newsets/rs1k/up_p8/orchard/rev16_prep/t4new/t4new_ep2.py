"""t4new_ep2.py RECORDS OUT BASE_URL[,BASE_URL2] TOKENIZER CONC (t4new_ep.py over several engines; ends when every round is done) (bundle python, PYTHONPATH = harness_rs1): one plain-prompt 40-call episode of the
base 27B per member board, the stored 27B contract (done_c2 / cbd1: think 8000, answer cap 1024, context 131072, T 1.0, top-p .95,
top-k 20, presence penalty 1.5, k_recent 3), seed 0.

Order: round r holds the r-th board of every component count 4-7 in index order; rounds run in order and a board is started only when
all four counts have an r-th board. RECORDS is read again while it runs, so new boards join. A board whose finished episode holds a
feasible design without hardware (membership (d)) leaves and the next board of its count takes the place. Every decision is
checkpointed; a rerun resumes. OUT/STOP ends the run after the decisions in flight.
"""
import collections
import json
import os
import re
import sys
import threading
import time
import traceback
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

METHOD = "t4new_27b"
SAMPLING = dict(answer_cap=1024, max_model_len=131072, temperature=1.0, top_p=0.95, top_k=20, presence_penalty=1.5)


def bare_feasible(ep_records, k_board):
    """(d): a feasible design with no sheet and every region at the base conductivity."""
    for r in ep_records:
        n = r.get("node")
        if n and n["result"]["feasible"] and all(v is None for v in n["design"]["spreader"].values()) \
                and all(abs(float(v) - k_board) <= 0.005 for v in n["design"]["k"].values()):
            return True
    return False


def main():
    recs, out, url, tk, conc = sys.argv[1:6]
    urls = url.split(",")                                             # one engine per entry; a board stays on one engine
    from dopt.cli import _finished
    from dopt.episode import Episode
    from dopt.families import make_env
    from dopt.fmt import require_format_v2
    from dopt.llm import LLMActor, load_tokenizer, run_llm_episode
    from dopt.replay import read_log
    require_format_v2()
    tok = load_tokenizer(tk)
    os.makedirs(out + "/ep", exist_ok=True)
    stop = threading.Event()

    class Stop(Exception):
        pass

    def one(p):
        path = f"{out}/ep/{p['problem_id']}.jsonl"
        if not _finished(path):
            part, env, ep, t0 = path + ".partial", make_env(p["family"]), None, time.time()
            actor = LLMActor(urls[int(p["problem_id"].split("_")[-1]) % len(urls)], "rl9b", tok, seed=0, actor_id="Qwen/Qwen3.8-27B@1d4bf0f2", checkpoint=f"base model, no adapter ({tk})",
                             keep_token_ids=False, **SAMPLING)
            if os.path.exists(part):
                try:
                    ep, mism = Episode.from_log(read_log(part)[0], env, resolve=False)
                    ep = None if mism else ep
                except Exception:                                 # noqa: BLE001
                    ep = None
            if ep is None:
                ep = Episode(p, env, method=METHOD, actor=actor.meta, seed=0, context_cfg={"k_recent": 3},
                             episode_id=f"{p['problem_id']}__{METHOD}__s0")
            assert int(ep.think_budget) == 8000 and int(ep.B) == 40, p["problem_id"]

            def note(_r):
                ep.write(part + ".tmp")
                os.replace(part + ".tmp", part)
                if stop.is_set():
                    raise Stop()
            try:
                run_llm_episode(ep, actor, on_decision=note)
            except Stop:
                return p, "stopped", None
            except Exception:                                     # noqa: BLE001
                ep.fail("harness exception: " + traceback.format_exc()[-2000:])
            if ep.failed:
                return p, "failed: " + str(ep.failed)[-300:], None
            ep.write(path + ".tmp")
            os.replace(path + ".tmp", path)
            os.remove(part)
        rs = [json.loads(l) for l in open(path)]
        d = [r for r in rs if r["type"] == "decision"]
        bad = bare_feasible(rs, float(p["spec"]["k_board"]))
        o = {"problem_id": p["problem_id"], "group": p["group_id"], "start": p["start"], "member_d": not bad, "decisions": len(d),
             "calls": sum(int(r["outcome"].get("charged") or 0) for r in d), "reply_tokens": sum(int((r.get("reply") or {}).get(k) or 0) for r in d
                                                                                      for k in ("think_tokens", "answer_tokens")),
             "prompt_tokens": sum(int((r.get("reply") or {}).get("prompt_tokens") or 0) for r in d),
             "latency_s": round(sum(float((r.get("reply") or {}).get("latency_s") or 0) for r in d), 1), "feasible": rs[-1]["incumbent"] is not None}
        return p, None, o

    done, running, bad, fails = {}, {}, set(), collections.Counter()
    with ThreadPoolExecutor(int(conc)) as ex:
        while True:
            q = collections.defaultdict(list)
            for l in open(recs):
                p = json.loads(l)
                if p["problem_id"] not in bad:
                    q[int(re.search(r"/n(\d)$", p["group_id"]).group(1))].append(p)
            for v in q.values():
                v.sort(key=lambda p: int(p["problem_id"][-4:]) if len(p["problem_id"]) == 13 else int(p["problem_id"].split("_")[-1]))
            R = min(len(q[n]) for n in (4, 5, 6, 7))
            todo = [q[n][r] for r in range(R) for n in (4, 5, 6, 7)]
            if os.path.exists(out + "/STOP"):
                stop.set()
            for p in todo:
                b = p["problem_id"]
                if stop.is_set() or len(running) >= int(conc):
                    break
                if b not in done and b not in running.values() and fails[b] < 5:
                    running[ex.submit(one, p)] = b
            comp = 0
            while comp < R and all(q[n][comp]["problem_id"] in done for n in (4, 5, 6, 7)):
                comp += 1
            with open(out + "/rounds.json.tmp", "w") as f:
                json.dump({"complete_rounds": comp, "rounds_available": R, "boards": [[q[n][r]["problem_id"] for n in (4, 5, 6, 7)] for r in range(comp)],
                           "left_by_d": sorted(bad), "time": time.strftime("%F %T")}, f)
            os.replace(out + "/rounds.json.tmp", out + "/rounds.json")
            if not running:
                if stop.is_set() or all(p["problem_id"] in done or fails[p["problem_id"]] >= 5 for p in todo):
                    break
                time.sleep(60)
                continue
            for f in wait(running, timeout=60, return_when=FIRST_COMPLETED)[0]:
                b = running.pop(f)
                try:
                    p, err, o = f.result()
                except Exception:                                 # noqa: BLE001
                    err, o = traceback.format_exc()[-400:], None
                if o is None:
                    fails[b] += err != "stopped"
                    print(time.strftime("%F %T"), b, err, flush=True)
                    continue
                if o["member_d"]:
                    done[b] = o
                else:
                    bad.add(b)
                print(time.strftime("%F %T"), json.dumps(o), flush=True)
    print("END complete rounds", comp, flush=True)


if __name__ == "__main__":
    main()
