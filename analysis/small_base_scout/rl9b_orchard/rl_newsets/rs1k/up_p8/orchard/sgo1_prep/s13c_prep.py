"""sgo1 collection starts (STAGE13_GEMINI_v2.md, coordinator gate amendments 4 and 5): Stream-2 starts for base-27B
windows taken from the 9B's OWN training histories, the stored session logs of fcr1's training rollouts
($R9/fcr1/rollouts_gpg/step*/<uid>__s<k>.jsonl, the learner global_step 1..18 of the fcr1g17 run), T4 and T1pub, training
problems only (header split == "train"; run_branch asserts it again).

State rule per session log: the session's own decisions are those after header.branch.at_decision. Candidate states are the
prefixes after k = 1 .. n_own own decisions with at least H_f counted calls left (40 - calls >= H_f; H_f = 4 on T4, 6 on
T1pub, beam_collect.H_OF). One candidate per session, k chosen by a hash of the log path (deterministic). Duplicates
(same problem, same current design key, same call count) are dropped. Cell: repair when no node of the prefix is feasible
(cbd_common.feas), else improve.
Order: inside each of the 4 cells (T4|repair, T4|improve, T1pub|repair, T1pub|improve) problems are visited round-robin
(problem order and state order by hash), and the 4 cells are interleaved, so any finished prefix of the list is split
evenly over cells and problems. Machine split by list position: every 4th start (i % 4 == 3) goes to drc GPU 4, the rest
alternate between the two Orchard servers (roots_a / roots_b).
usage (bundle python, PYTHONPATH=<harness_rs1>:<impl_mfr1>:<cbd1_build>):
  python s13c_prep.py OUT_DIR [N_DRC_MAX]      -> OUT_DIR/starts/<root_id>.jsonl, roots_s13.json, roots_{a,b,drc}.txt
"""
import glob
import hashlib
import json
import multiprocessing as mp
import os
import sys
import traceback
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

R9 = "/project/community/wxu2/dopt_b1_9b"
for _d in (R9 + "/cbd1_build",):                           # cbd_common (the bundle wrapper sets its own path)
    if _d not in sys.path:
        sys.path.append(_d)
H_OF = {"T4": 4, "T1pub": 6}
OUT = None


def _h(s):
    return int(hashlib.md5(s.encode()).hexdigest()[:12], 16)


def one(path):
    """-> (record or None, reason)"""
    try:
        from dopt.episode import Episode
        from dopt.families import make_env
        from dopt.replay import read_log
        from cbd_common import feas
        recs = read_log(path)[0]
        h = recs[0]
        fam = (h.get("problem") or {}).get("family") or h.get("family")
        if fam not in H_OF:
            return None, "family"
        if h.get("split") != "train" or (h.get("problem") or {}).get("split", "train") != "train":
            return None, "split"
        at = int((h.get("branch") or {}).get("at_decision") or 0)
        env = make_env(fam)
        full, mism = Episode.from_log(recs, env, resolve=False)
        if mism:
            return None, "replay mismatch"
        n_dec = sum(1 for r in recs if r.get("type") == "decision")
        H = H_OF[fam]
        ks = []
        for k in range(1, n_dec - at + 1):
            ep, mm = Episode.from_log(recs, make_env(fam), upto=at + k, resolve=False)
            if mm:
                break
            if 40 - int(ep.calls) >= H:
                ks.append((k, ep))
            else:
                break
        if not ks:
            return None, "no own state with H_f calls left"
        k, ep = ks[_h(path) % len(ks)]
        phase = "improve" if any(feas(n) for n in ep.nodes) else "repair"
        cur = ep.nodes[ep.current]
        pid = ep.problem["problem_id"]
        key = f"{pid}|{getattr(cur, 'key', cur.id)}|{int(ep.calls)}"
        step = os.path.basename(os.path.dirname(path))
        uid = os.path.basename(path)[:-6]
        rid = f"S13_{step}_{uid}"
        sp = os.path.join(OUT, "starts", rid + ".jsonl")
        ep.write(sp + ".tmp")
        os.replace(sp + ".tmp", sp)
        return {"root_id": rid, "family": fam, "problem_id": pid, "log": os.path.basename(sp), "cell_kind": f"{fam}|{phase}",
                "cell": f"{fam}|{phase}", "run": "fcr1", "step": step, "uid": uid, "source_log": path,
                "branch_at": at, "own_k": k, "at_decision": at + k, "calls": int(ep.calls), "dkey": key}, "ok"
    except Exception:                                      # noqa: BLE001
        return None, "error " + traceback.format_exc()[-300:].replace("\n", " ")


def init(out):
    global OUT
    OUT = out


def main():
    out = sys.argv[1]
    n_drc_max = int(sys.argv[2]) if len(sys.argv) > 2 else 10 ** 9
    os.makedirs(os.path.join(out, "starts"), exist_ok=True)
    paths = sorted(glob.glob(R9 + "/fcr1/rollouts_gpg/step*/*.jsonl"))
    # header filter in the main process (cheap): T4 / T1pub, train
    keep = []
    for p in paths:
        with open(p) as f:
            h = json.loads(f.readline())
        if h.get("family") in H_OF and h.get("split") == "train":
            keep.append(p)
    print("session logs", len(paths), "T4/T1pub train", len(keep), flush=True)
    why = Counter()
    recs = []
    with ProcessPoolExecutor(int(os.environ.get("S13_PROCS", "16")), mp_context=mp.get_context("spawn"),
                             initializer=init, initargs=(out,)) as ex:
        for r, w in ex.map(one, keep, chunksize=8):
            why[w.split(" ")[0] if w.startswith("error") else w] += 1
            if w.startswith("error") and why["error"] <= 3:
                print(w, flush=True)
            if r is not None:
                recs.append(r)
    seen, uniq = set(), []
    for r in sorted(recs, key=lambda r: _h(r["root_id"])):
        if r["dkey"] in seen:
            why["duplicate state"] += 1
            os.remove(os.path.join(out, "starts", r["log"]))
            continue
        seen.add(r["dkey"])
        uniq.append(r)
    cells = ["T4|repair", "T1pub|repair", "T4|improve", "T1pub|improve"]
    per = {}
    for c in cells:
        byp = defaultdict(list)
        for r in uniq:
            if r["cell_kind"] == c:
                byp[r["problem_id"]].append(r)
        probs = sorted(byp, key=_h)
        q, i = [], 0
        while any(byp[p] for p in probs):
            for p in probs:
                if byp[p]:
                    q.append(byp[p].pop(0))
        for j, r in enumerate(q):                           # machine by position inside the cell: every 4th -> drc
            r["machine"] = "drc" if j % 4 == 3 else "orchard"
        per[c] = q
    order = []
    while any(per[c] for c in cells):
        for c in cells:
            if per[c]:
                order.append(per[c].pop(0))
    a, b, d = [], [], []
    for i, r in enumerate(order):
        r["seed"] = 600000 + i
        if r["machine"] == "drc" and len(d) < n_drc_max:
            d.append(r["root_id"])
        else:
            r["machine"] = "orchard"
            (a if len(a) <= len(b) else b).append(r["root_id"])
    json.dump({"roots": order, "rule": __doc__}, open(os.path.join(out, "roots_s13.json"), "w"), indent=1)
    for n, L in (("a", a), ("b", b), ("drc", d)):
        open(os.path.join(out, f"roots_{n}.txt"), "w").write("".join(x + "\n" for x in L))
    c = Counter((r["cell_kind"], r["machine"]) for r in order)
    np_ = defaultdict(set)
    for r in order:
        np_[r["cell_kind"]].add(r["problem_id"])
    for k, v in sorted(why.items()):
        print("why", k, v)
    for k, v in sorted(c.items()):
        print("starts", k, v)
    for k, v in sorted(np_.items()):
        print("problems", k, len(v))
    print("total", len(order), "orchard", len(a) + len(b), "drc", len(d))


if __name__ == "__main__":
    main()
