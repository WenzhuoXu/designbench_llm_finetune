"""Merge the per-source T1 fills into one file with per-source counts.

    python -m dopt.scripts.merge_t1_filled --in T1.jsonl.gz --out T1_filled.jsonl.gz \
        T1_filled_slic.jsonl.gz T1_filled_loadbench.jsonl.gz ...

Each part is the output of fill_t1_records.py (with its .summary.json and
.solve_seconds.json). The summary counts, per source and per
source_group|split: records in the W1 input, records filled, records with a
witness pair, records excluded (and why), and per-call solve time by
convention.
"""

from __future__ import annotations

import argparse
import collections
import gzip
import json
import os
import statistics

from dopt.scripts.fill_t1_records import EXCLUDED_GROUPS, EXCLUSION_NOTE, SOURCE_OF


def stats(v):
    v = sorted(v)
    return {"n": len(v), "median": statistics.median(v), "mean": statistics.mean(v),
            "p90": v[int(0.9 * (len(v) - 1))], "max": v[-1]} if v else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("parts", nargs="+")
    a = ap.parse_args()

    w1 = collections.Counter()
    w1_groups = collections.Counter()
    with gzip.open(a.inp, "rt") as f:
        for line in f:
            r = json.loads(line)
            if r.get("family") not in ("T1", None) and not str(r.get("problem_id", "")).startswith("T1"):
                continue
            w1["%s|%s" % (r.get("source_group"), r.get("split"))] += 1
            w1_groups[r.get("source_group")] += 1

    filled = collections.Counter()
    witnessed = collections.Counter()
    by_source = collections.defaultdict(collections.Counter)
    times = collections.defaultdict(list)
    times_src = collections.defaultdict(list)
    errors = []
    seen = set()
    with gzip.open(a.out, "wt") as fo:
        for p in a.parts:
            part_src = None
            with gzip.open(p, "rt") as f:
                for line in f:
                    r = json.loads(line)
                    if r["problem_id"] in seen:
                        continue
                    seen.add(r["problem_id"])
                    fo.write(line if line.endswith("\n") else line + "\n")
                    k = "%s|%s" % (r.get("source_group"), r.get("split"))
                    filled[k] += 1
                    has_w = bool((r.get("witnesses_private") or {}).get("ordinary"))
                    witnessed[k] += has_w
                    s = SOURCE_OF(r)
                    part_src = part_src or s
                    by_source[s]["filled"] += 1
                    by_source[s]["with_witness_pair"] += has_w
                    by_source[s]["prior_evals_%d" % len(r.get("prior_evals") or [])] += 1
            base = p.replace(".jsonl.gz", "")
            if os.path.exists(base + ".solve_seconds.json"):
                for c, v in json.load(open(base + ".solve_seconds.json")).items():
                    times[c] += v
                    times_src["%s (%s)" % (part_src, c)] += v
            if os.path.exists(base + ".summary.json"):
                sm = json.load(open(base + ".summary.json"))
                errors += sm.get("errors", [])

    excluded = {g: {"records": w1_groups.get(g, 0), "reason": why} for g, why in EXCLUDED_GROUPS.items()}
    for k, n in w1.items():
        s = k.split(":")[0].split("|")[0]
        by_source[s]["w1_records"] += n
    summ = {
        "records_total": sum(filled.values()),
        "w1_records_total": sum(w1.values()),
        "by_source": {s: dict(c) for s, c in sorted(by_source.items())},
        "by_source_group_split": {k: {"w1": w1.get(k, 0), "filled": filled.get(k, 0),
                                      "with_witness_pair": witnessed.get(k, 0)}
                                  for k in sorted(set(w1) | set(filled))},
        "excluded_groups": excluded,
        "exclusion_note": EXCLUSION_NOTE,
        "solve_seconds_by_convention": {c: stats(v) for c, v in times.items()},
        "solve_seconds_by_source": {c: stats(v) for c, v in times_src.items()},
        "errors": errors,
        "parts": a.parts,
    }
    with open(a.out.replace(".jsonl.gz", "") + ".summary.json", "w") as fh:
        json.dump(summ, fh, indent=1)
    print(json.dumps({k: summ[k] for k in ("records_total", "w1_records_total", "by_source",
                                           "excluded_groups", "solve_seconds_by_convention",
                                           "solve_seconds_by_source")}, indent=1))


if __name__ == "__main__":
    main()
