"""cbd1: the batch plan of the CBD training stage and its anchor inputs (SFT_GEMINI.md 3.6 with the coordinator gate).

  python cbd_plan.py plan PAIRS OUT_DIR [--per-batch 64] [--seed 0]
      OUT_DIR/plan.json  {"batches": [[line index into PAIRS, ...], ...], "per_batch", "seed", "counts", "shares"}
      One epoch, no pair repeated. Families are stratified in proportion to their totals: within a family the pairs
      are shuffled (seed), the k-th pair of family f (n_f pairs) sits at (k + 0.5) / n_f of the epoch, and the sorted
      sequence is cut into consecutive batches of --per-batch (the last one holds the remainder). shares = each
      family's pairs per full batch at this mix, beside the equal share per_batch / families.
  python cbd_plan.py anchors T2PUB_POOL PKB1_POOL OUT_DIR [--per-family 16]
      OUT_DIR/anchor_pool.jsonl  T2pub entries of T2PUB_POOL (mfr1's anchor pool = the 3,448 T2pub entries of pool_exr1,
      amendment 1) + the T4, T3 and T1pub entries of PKB1_POOL (the RL training pool of merged_fcr1g17's line), every
      "log" made absolute; OUT_DIR/QUOTAS.json {"cell_counts": {}, "cell_fix_lrn": {}, "anchor": {"<f>|anchor": 16}}.
"""
import argparse
import collections
import json
import os
import random

FAMS_ANCHOR = ("T1pub", "T2pub", "T3", "T4")


def plan(a):
    fams = []
    with open(a.pairs, encoding="utf-8") as f:
        for line in f:
            fams.append(json.loads(line)["family"])
    by = collections.defaultdict(list)
    for i, f in enumerate(fams):
        by[f].append(i)
    rng = random.Random(a.seed)
    keyed = []
    for fi, f in enumerate(sorted(by)):
        idx = list(by[f])
        rng.shuffle(idx)
        n = len(idx)
        keyed += [((k + 0.5) / n, fi, i) for k, i in enumerate(idx)]
    order = [i for _, _, i in sorted(keyed)]
    B = a.per_batch
    batches = [order[j:j + B] for j in range(0, len(order), B)]
    counts = {f: len(v) for f, v in sorted(by.items())}
    N = max(1, len(fams))
    out = {"batches": batches, "per_batch": B, "seed": a.seed, "pairs": len(fams), "counts": counts,
           "shares": {f: round(B * n / N, 2) for f, n in counts.items()},
           "equal_share": round(B / max(1, len(counts)), 2),
           "per_batch_family": [dict(collections.Counter(fams[i] for i in b)) for b in batches]}
    os.makedirs(a.out, exist_ok=True)
    tmp = os.path.join(a.out, "plan.json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(out, f)
    os.replace(tmp, os.path.join(a.out, "plan.json"))
    print(json.dumps({k: out[k] for k in ("pairs", "counts", "shares", "equal_share")}),
          "batches", len(batches), "last", len(batches[-1]) if batches else 0)


def anchors(a):
    out, n = [], collections.Counter()
    for path, keep in ((a.t2pub, {"T2pub"}), (a.pkb1, {"T1pub", "T3", "T4"})):
        root = os.path.dirname(os.path.abspath(path))
        with open(path, encoding="utf-8") as f:
            for line in f:
                e = json.loads(line)
                fam = str(e.get("family_id"))
                if fam not in keep:
                    continue
                if not os.path.isabs(e["log"]):
                    e["log"] = os.path.join(root, e["log"])
                out.append(e)
                n[fam] += 1
    missing = sorted(set(FAMS_ANCHOR) - set(n))
    assert not missing, f"no anchor entries for {missing}"
    os.makedirs(a.out, exist_ok=True)
    tmp = os.path.join(a.out, "anchor_pool.jsonl.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for e in out:
            f.write(json.dumps(e) + "\n")
    os.replace(tmp, os.path.join(a.out, "anchor_pool.jsonl"))
    q = {"cell_counts": {}, "cell_fix_lrn": {}, "anchor": {f"{f}|anchor": a.per_family for f in FAMS_ANCHOR}}
    with open(os.path.join(a.out, "QUOTAS.json"), "w", encoding="utf-8") as f:
        json.dump(q, f)
    print("anchor entries", dict(n), "problems",
          {f: len({e["problem_id"] for e in out if e["family_id"] == f}) for f in FAMS_ANCHOR})


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("pairs")
    p.add_argument("out")
    p.add_argument("--per-batch", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)
    q = sub.add_parser("anchors")
    q.add_argument("t2pub")
    q.add_argument("pkb1")
    q.add_argument("out")
    q.add_argument("--per-family", type=int, default=16)
    a = ap.parse_args()
    plan(a) if a.cmd == "plan" else anchors(a)


if __name__ == "__main__":
    main()
