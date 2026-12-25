"""t4new_val.py T4NEW_DIR OUT.jsonl WORKERS (bundle python through rs16_env.sh): the v4.2 records of the new T4 boards of complete rounds
with their `better` label (REV16_ORDER.md, T4 board pool, Labels).

T4NEW_DIR holds records.jsonl (t4new_rec.py) and run/{rounds.json, ep/*.jsonl} (the 27B episodes).
`better` = the training-label rule of v4.2 (T4REV2_FAMILY_20261213.md: the lowest hw-finished cost over the stored designs, written in the
design format), here over the feasible designs of the board's 27B episode. A class (sheet materials, rotations, positions: all a finish
holds fixed) is finished from its first feasible design, as the installed valuer does and from its cache; a raw design below every finish
is the label itself. The label's design is the finish's own feasible write-out. Private: no trainer file reads witnesses_private.
A board already in OUT.jsonl is kept as it is.
"""
import json
import os
import sys
from multiprocessing import Pool


def label(a):
    rec, log = a
    from dopt.episode import Episode
    from dopt.families import make_env
    from dopt.families.common import witness_entry
    from dopt.replay import read_log
    from dopt_rl import t4val
    recs = [dict(r) for r in read_log(log)[0]]
    ep, mism = Episode.from_log(recs, make_env("T4"), resolve=False)
    if mism or ep.problem["problem_id"] != rec["problem_id"]:
        raise RuntimeError(f"{rec['problem_id']}: restore mismatch {mism[:1]}")
    best, seen, n = None, set(), 0
    for x in ep.nodes:
        if not t4val.feasible(x):
            continue
        n += 1
        c = [(float(x.result.objective), 1, x)]
        k = t4val.class_key(x.design)
        if k not in seen:
            seen.add(k)
            o = t4val.finished(ep.problem, x)
            if o.get("objective") is None:
                raise RuntimeError(f"{rec['problem_id']} node {x.id}: no finish: {o.get('error')}")
            c.append((float(o["objective"]), 0, x))
        for y in c:
            if best is None or y[:2] < best[:2]:
                best = y
    cost, raw, x = best
    if raw:
        d, how = x.design, "raw design"
    else:
        sys.path[:0] = [os.environ["DOPT_T4D1_KIT"], os.environ["DOPT_T4D1_FIN_SITE"]]
        import fin_t4d1
        ret = fin_t4d1.finish(ep.problem, x.design)["ret"]
        if abs(ret["objective"] - cost) > 1e-9 * max(1.0, cost):
            raise RuntimeError(f"{rec['problem_id']}: finish {ret['objective']} against the stored {cost}")
        d, how = ret["design"], "hw finish (format write-out)"
    env = make_env("T4")
    env.load(ep.problem)
    w = witness_entry(env, d, f"best known on rev2: {how} of design {x.id} of the board's 27B episode")
    if not w["feasible"] or abs(float(w["objective"]) - cost) > 1e-9 * max(1.0, cost):
        raise RuntimeError(f"{rec['problem_id']}: label design solves to {w['objective']} {w['feasible']}, not {cost}")
    rec["witnesses_private"]["better"] = w
    return rec, n, len(seen)


def main():
    t, out, nw = sys.argv[1:4]
    recs = {r["problem_id"]: r for r in map(json.loads, open(t + "/records.jsonl"))}
    order = [b for r in json.load(open(t + "/run/rounds.json"))["boards"] for b in r]
    have = {r["problem_id"]: r for r in map(json.loads, open(out))} if os.path.exists(out) else {}
    todo = [(recs[b], f"{t}/run/ep/{b}.jsonl") for b in order if b not in have]
    with Pool(int(nw)) as p:
        for r, n, k in p.imap_unordered(label, todo, chunksize=1):
            w = r["witnesses_private"]
            have[r["problem_id"]] = r
            print(f"{r['problem_id']} {r['group_id']} {r['start']}: ordinary {w['ordinary']['objective']:.4g} better {w['better']['objective']:.4g} "
                  f"({n} feasible designs, {k} classes) {w['better']['construction'][20:]}", flush=True)
    with open(out + ".tmp", "w") as f:
        for b in order:
            f.write(json.dumps(have[b]) + "\n")
    os.replace(out + ".tmp", out)
    print("records with labels:", len(order))


if __name__ == "__main__":
    main()
