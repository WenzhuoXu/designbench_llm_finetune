"""imp1 build check: reward lsv1 on restored pool starts whose searches the seed run has finished, through the same calls
harness_worker.op_step makes (Episode.from_log restore, ep.incumbent nodes, absolute ep.calls, reward.get_reward("lsv1")).
The cache is an empty directory and DOPT_LS_SEED the seed cache, so a value read means the reward's cache key equals the
seed run's; lsearch.STATS["run"] must stay 0 (no search run here).
  python check_lsv1.py SEED_IN SEED_OUT POOL_DIR...   (bundle python; DOPT_LS_CACHE, DOPT_LS_SEED, DOPT_LS_STABLE set)
"""
import json, os, sys
from dopt.episode import Episode
from dopt.families import make_env
from dopt_rl import lsearch
from dopt_rl.reward import Step, get_reward, held_state

seed_in, seed_out, pools = sys.argv[1], sys.argv[2], sys.argv[3:]
done = {}
for l in open(seed_out):
    o = json.loads(l)
    if "error" not in o:
        done[o["id"]] = o
rows = {json.loads(l)["id"]: json.loads(l) for l in open(seed_in)}
have = {(r["problem_id"], r["crn_key"], r["design"] and json.dumps(r["design"], sort_keys=True)) for i, r in rows.items() if i in done}
fn, n = get_reward("lsv1"), 0
for pdir in pools:
    for line in open(os.path.join(pdir, "pool.jsonl")):
        e = json.loads(line)
        if e["family_id"] != "T1pub" or e["phase"] != "improve":
            continue
        recs = [json.loads(x) for x in open(os.path.join(pdir, e["log"]))]
        ep, mism = Episode.from_log(recs, make_env(e["family"]), upto=int(e["upto"]), resolve=False)
        d0, d = lsearch.first_feasible(ep), ep.incumbent()
        pid = ep.problem["problem_id"]; crn = f"{pid}|{d0.key}"
        need = [(pid, crn, json.dumps(x.design, sort_keys=True)) for x in ([d0] if d0.key == d.key else [d0, d])]
        if not all(k in have for k in need):
            continue
        c = int(ep.calls)
        hs = held_state(ep)
        same = fn(Step(before=hs, after=hs, start=hs, kind="solve", direction=ep.direction, scale=float("nan"), phase0="improve",
                       c_before=0, c_after=1, window=2, last=False, ep=ep, node_before=d, node_after=d, calls_before=c,
                       calls_after=c + 1))
        bad = fn(Step(before=hs, after=hs, start=hs, kind="malformed", direction=ep.direction, scale=float("nan"),
                      phase0="improve", c_before=0, c_after=0, window=2, last=False, ep=ep, node_before=d, node_after=d,
                      calls_before=c, calls_after=c))
        rise = fn(Step(before=hs, after=hs, start=hs, kind="solve", direction=ep.direction, scale=float("nan"), phase0="improve",
                       c_before=0, c_after=1, window=2, last=False, ep=ep, node_before=d0, node_after=d, calls_before=c,
                       calls_after=c + 1))
        print(f"{e['prefix_id']} {pid} calls {c} d0 obj {d0.result.objective:.1f} d obj {d.result.objective:.1f} "
              f"V(d) {lsearch.V(ep, d):.4f} s {lsearch.s_table().get(pid)} | unchanged incumbent r,u {same} | malformed {bad} | d0->d {rise}")
        n += 1
        if n >= 6:
            break
    if n >= 6:
        break
# the cache key of the reward path equals the seed run's: L(d0) of finished d0 rows read through the episode's own env
seen = set()
for pdir in pools:
    for line in open(os.path.join(pdir, "pool.jsonl")):
        e = json.loads(line)
        if e["family_id"] != "T1pub" or e["phase"] != "improve":
            continue
        recs = [json.loads(x) for x in open(os.path.join(pdir, e["log"]))]
        ep, mism = Episode.from_log(recs, make_env(e["family"]), upto=int(e["upto"]), resolve=False)
        d0 = lsearch.first_feasible(ep); pid = ep.problem["problem_id"]; crn = f"{pid}|{d0.key}"
        if (pid, crn) in seen or (pid, crn, json.dumps(d0.design, sort_keys=True)) not in have:
            continue
        seen.add((pid, crn))
        o = lsearch.value(ep.env, ep.problem, d0.design, d0.result, crn, design_key=d0.key)
        ref = [x for i, x in done.items() if rows[i]["crn_key"] == crn and rows[i]["is_d0"]][0]
        print(f"L(d0) {pid} via episode: cached {o['cached']} best {o['best_obj']} | seed run best {ref['best_obj']}")
print("starts checked", n, "searches run here", lsearch.STATS["run"], "cache reads", lsearch.STATS["cached"])
sys.exit(0 if n and lsearch.STATS["run"] == 0 and seen else 1)
