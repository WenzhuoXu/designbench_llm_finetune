"""u9_chain.py RUN: chain visits of gpk1g per update since the switch (gpk_records.jsonl, stdlib), beside the updates before it."""
import collections
import json
import sys

RUN = sys.argv[1]
REC = [json.loads(l) for l in open(RUN + "/gpk_records.jsonl")]
C = collections.Counter
for r in REC:
    a = r["coef_abs"]
    pg = sum(v for k, v in a.items() if k.startswith("pg_"))
    p = r["progress"] or {}
    print(f"\nstep {r['step']}  rows on/off {r['rows_on']}/{r['rows_off']}  guided share of PG |coef| {a.get('pg_off', 0) / pg:.4f}  guided share of PG tokens "
          f"{1 - r['Z_on'] / r['Z_PG']:.4f}  think-budget {p.get('think_budget'):.4f} {p.get('think_budget_n')}  adm {r['guided_admission']}")
    g = [x for x in r["guided"] if x.get("chain")]
    if not g:
        continue
    print("  think-budget by cell", {k: [v[0], v[1], round(v[2], 3)] for k, v in p["think_budget_by_cell"].items()})
    print("  T4|improve unguided: G > 0", sum(t["G"] > 0 for t in r["trajectories"] if t["cell"] == "T4|improve" and t["guided"] is None and not t.get("chain")),
          "of", sum(1 for t in r["trajectories"] if t["cell"] == "T4|improve" and t["guided"] is None and not t.get("chain")))
    tl = lambda x: len(x["turns"] or [])                                         # noqa: E731
    print(f"  chains drawn {len(g)}, admitted {sum(x['admit'] for x in g)}, why {dict(C(x['why'] or 'admitted' for x in g))}, "
          f"A_g of admitted {[round(x['A_g'], 3) for x in g if x['admit']]}, at the clip {sum(bool(x['A_g_clipped']) for x in g if x['admit'])}, "
          f"admitted by number of turns {dict(C(tl(x) for x in g if x['admit']))}")
    by = collections.defaultdict(list)
    for x in g:
        if x["admit"]:
            for t in x["turns"]:
                by[t["turn"]].append((t["mfc"], t["r_mean"], t["r_clip_share"]))
    for j in sorted(by):
        n = sum(t[0] for t in by[j])
        print(f"  turn {j + 1}: rows {len(by[j])}, tokens {n}, ratio mean {sum(t[0] * t[1] for t in by[j]) / n:.4f}, clipped share {sum(t[0] * t[2] for t in by[j]) / n:.4f}, "
              f"lowest / highest row mean {min(t[1] for t in by[j]):.3f} / {max(t[1] for t in by[j]):.3f}")
    print("  r_t all chain tokens", r["r_t"])
