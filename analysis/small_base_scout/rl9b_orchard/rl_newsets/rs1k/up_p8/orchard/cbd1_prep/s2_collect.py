"""cbd1 Stream 2 (SFT_GEMINI.md 3.2 Stream 2, DAgger windows): ONE stage of W = 3 base-27B continuations of H_f counted
calls (H = 4 on T4 / T3, 6 on T1pub) from each start of s2_prep.py, every branch valued by Stream 1's oracle. Imports
beam_collect.py (Stream 1's collector, unchanged): run_branch, oracle, start_value, _gain, _rank, the 27B contract
(think 8000, answer cap 1024, T 1.0, top-p .95, top-k 20, presence 1.5).

Per start (OUT/roots/<root_id>/, the Stream 1 layout read by cbd_gates.py): stage_1.json (every branch, gains, winner)
and DONE.json (root, stop 's2_window', trajectory = the winner's log when a branch gains, else the start log).
T4|improve: a start whose own basin value already reaches (<=) Stream 1's finished value of the board (DONE.json oracle of
the board's Stream 1 root, read from --s1-roots) is skipped (stop 'at_s1_quality'): M_RL did not stay below Stream 1 there.
A rerun skips roots with DONE.json.
usage (bundle python, PYTHONPATH=<harness_rs1>:<impl>:<this dir>:<cbd1_s1 code dir>):
  python -c "import s2_collect; s2_collect.main()" --roots roots_s2.json --starts DIR --out OUT --base-url URL
         --tokenizer SNAP --s1-roots DIR [DIR ...] [--conc-roots 8] [--only ids]
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed

import beam_collect as BC


def _s1_value(s1_dirs, pid):
    for d in s1_dirs:
        for rid in (pid + "__r0",):
            p = os.path.join(d, rid, "DONE.json")
            if os.path.exists(p):
                dn = json.load(open(p))
                if dn.get("stop") in ("assigned_orchard", "assigned_drc"):
                    continue
                o = dn.get("oracle") or {}
                if o.get("mode") == "basin" and o.get("value") is not None:
                    return float(o["value"])
    return None


def run_root(root: dict, a, pool) -> dict:
    rd = os.path.join(a.out, "roots", root["root_id"])
    os.makedirs(rd, exist_ok=True)
    done_p = os.path.join(rd, "DONE.json")
    if os.path.exists(done_p):
        return json.load(open(done_p))
    fam, H = root["family"], BC.H_OF[root["family"]]
    state = os.path.join(a.starts, root["log"])
    t0 = time.time()
    start_or = None
    if root["cell_kind"] in ("T4|improve", "T3|improve"):
        start_or = pool.submit(BC.start_value, {"state_log": state}).result()
    if root["cell_kind"] == "T4|improve":
        s1 = _s1_value(a.s1_roots, root["problem_id"])
        sv = (start_or or {}).get("value")
        if s1 is not None and sv is not None and sv <= s1:
            d = {"root": root, "stop": "at_s1_quality", "stages": 0, "trajectory": None, "oracle": None,
                 "s1_value": s1, "start_value": sv, "wall_s_this_run": round(time.time() - t0, 1), "time": time.time()}
            json.dump(d, open(done_p, "w"), indent=1)
            return d
    res = None
    for attempt in range(3):
        tasks = [{"state_log": state, "out_log": os.path.join(rd, f"s1_b{k}.jsonl"), "H": H, "branch": k,
                  "actor_seed": int(root["seed"]) * 1000 + 10 + k, "base_url": a.base_url,
                  "tokenizer": a.tokenizer} for k in range(BC.W)]
        res = list(pool.map(BC.run_branch, tasks))
        ok = [x for x in res if x["ok"] and x["oracle"] is not None]
        if ok:
            break
    if not ok:
        st = {"stage": 1, "stop": "failed", "state_before": state, "state_after": state, "winner": None,
              "branches": res, "wall_s": round(time.time() - t0, 1)}
        json.dump(st, open(os.path.join(rd, "stage_1.json"), "w"), indent=1)
        d = {"root": root, "stop": "failed", "stages": 1, "trajectory": None, "oracle": None,
             "wall_s_this_run": round(time.time() - t0, 1), "time": time.time()}
        json.dump(d, open(done_p, "w"), indent=1)
        return d
    mode = ok[0]["oracle"]["mode"]
    sref = start_or if (mode == "basin" and fam != "T1pub") else {}
    gains = {x["branch"]: BC._gain(fam, mode, sref or {}, x["oracle"]) for x in ok}
    best = max(ok, key=lambda x: (BC._rank(fam, mode, x["oracle"]), -x["branch"]))
    any_gain = any(gains.values())
    winner = best["branch"] if any_gain else None
    st = {"stage": 1, "mode": mode, "H": H, "state_before": state,
          "state_after": best["log"] if any_gain else state, "winner": winner, "gains": gains, "any_gain": any_gain,
          "start_value": sref or None, "stop": "s2_window", "branches": res, "wall_s": round(time.time() - t0, 1)}
    json.dump(st, open(os.path.join(rd, "stage_1.json"), "w"), indent=1)
    d = {"root": root, "stop": "s2_window", "stages": 1, "trajectory": st["state_after"],
         "oracle": best["oracle"] if any_gain else None, "wall_s_this_run": round(time.time() - t0, 1),
         "time": time.time()}
    json.dump(d, open(done_p, "w"), indent=1)
    with open(os.path.join(a.out, "progress.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps({"t": time.time(), "root": root["root_id"], "family": fam, "mode": mode, "gain": any_gain,
                            "winner": winner, "values": {x["branch"]: x["oracle"].get("value") for x in ok},
                            "start_value": (sref or {}).get("value"), "wall_s": st["wall_s"],
                            "think": [dd["think_tokens"] for x in res for dd in x.get("decisions", [])]}) + "\n")
    return d


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--roots", required=True)
    p.add_argument("--starts", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--base-url", required=True)
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--s1-roots", nargs="+", required=True)
    p.add_argument("--conc-roots", type=int, default=8)
    p.add_argument("--only", default="")
    a = p.parse_args(argv)
    roots = json.load(open(a.roots))["roots"]
    if a.only:
        keep = set(a.only.split(","))
        roots = [r for r in roots if r["root_id"] in keep]
    os.makedirs(os.path.join(a.out, "roots"), exist_ok=True)
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=BC.W * a.conc_roots + 2, mp_context=ctx) as pool, \
            ThreadPoolExecutor(a.conc_roots) as th:
        futs = {th.submit(run_root, r, a, pool): r for r in roots}
        for f in as_completed(futs):
            r = futs[f]
            try:
                d = f.result()
                print(json.dumps({"root": r["root_id"], "stop": d["stop"], "wall_s": d["wall_s_this_run"]}), flush=True)
            except Exception:                               # noqa: BLE001
                print("ERROR", r["root_id"], traceback.format_exc(), flush=True)


if __name__ == "__main__":
    main()
