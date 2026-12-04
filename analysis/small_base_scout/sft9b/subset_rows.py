"""Row subset for the 110-step run (coordinator 12-04 00:22): N rows of rows_9b.jsonl, stratified by family in
proportion to the current family counts (largest remainder), each family's repair / improve mix kept (largest
remainder within the family), drawn with a fixed seed; rows written in source order (the trainer shuffles).

usage: python subset_rows.py SRC N SEED OUT_ROWS OUT_IDS
OUT_IDS: one line per kept row: episode_id#j <tab> family <tab> phase <tab> prompt+target tokens
"""
import json
import random
import re
import sys
from collections import Counter, defaultdict


def largest_remainder(total, weights):
    s = sum(weights.values())
    raw = {k: total * w / s for k, w in weights.items()}
    out = {k: int(v) for k, v in raw.items()}
    for k in sorted(raw, key=lambda k: (-(raw[k] - out[k]), k))[: total - sum(out.values())]:
        out[k] += 1
    return out


def main():
    src, n, seed, out_rows, out_ids = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5]
    meta = []
    for i, line in enumerate(open(src, encoding="utf-8")):
        if not line.strip():
            continue
        head = line[:4000]
        ep = re.search(r'"episode_id": "([^"]*)"', head).group(1)
        j = int(re.search(r'"j": (\d+)', head).group(1))
        ph = re.search(r'"phase": "(\w+)"', head).group(1)
        dom = re.findall(r'"domain": "([^"]*)"', line)[-1]
        meta.append((i, dom, ph, ep, j))
    fam = Counter(m[1] for m in meta)
    q_f = largest_remainder(n, fam)
    rng = random.Random(seed)
    keep = set()
    report = {}
    for f in sorted(fam):
        by_ph = defaultdict(list)
        for m in meta:
            if m[1] == f:
                by_ph[m[2]].append(m[0])
        q_p = largest_remainder(q_f[f], {p: len(v) for p, v in by_ph.items()})
        for p in sorted(by_ph):
            keep.update(rng.sample(sorted(by_ph[p]), q_p[p]))
        report[f] = {"rows": q_f[f], **{p: q_p[p] for p in sorted(q_p)},
                     "source": fam[f], **{"source_" + p: len(v) for p, v in sorted(by_ph.items())}}
    tok = Counter()
    with open(out_rows, "w", encoding="utf-8") as fo, open(out_ids, "w", encoding="utf-8") as fi:
        for i, line in enumerate(open(src, encoding="utf-8")):
            if i not in keep:
                continue
            r = json.loads(line)
            t = len(r["prompt_ids"]) + len(r["completion_ids"])
            tok[r["domain"]] += t
            fo.write(line if line.endswith("\n") else line + "\n")
            fi.write("%s#%d\t%s\t%s\t%d\n" % (r["episode_id"], r["j"], r["domain"], r["phase"], t))
    for f in report:
        report[f]["tokens"] = tok[f]
    print(json.dumps({"n": len(keep), "seed": seed, "families": report, "tokens": sum(tok.values())}))


if __name__ == "__main__":
    main()
