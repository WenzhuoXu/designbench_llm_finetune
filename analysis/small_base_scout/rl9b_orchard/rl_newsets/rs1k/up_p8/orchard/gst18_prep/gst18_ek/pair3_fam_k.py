"""pair3_fam_k.py --seeds 0,1,...,K-1 <arguments of lab27/step5/pair3_fam.py>: pair3_fam's paired table on a named seed list.
pair3_fam, t4pair3 and t4pair take the seeds from t4pair.SEEDS (0-2); this script sets that name before they are imported and
changes nothing else: seed k with seed k, (a) / (b) split at the first call both are feasible, se over the problem means and
se over the per-seed means. It adds one section, the raw row of each line as in BASELINES_C2.md, from the same recomputed
S_B (four stored cs3 footers hold no score), and the count of episodes with a feasible design per problem (JSON key "lines")."""
import json
import sys

import t4pair

i = sys.argv.index("--seeds")
SEEDS = tuple(int(x) for x in sys.argv[i + 1].split(","))
del sys.argv[i:i + 2]
t4pair.SEEDS = SEEDS
LAB = f"seeds {SEEDS[0]}-{SEEDS[-1]}"

import pair3_fam                                      # noqa: E402  (binds t4pair.SEEDS on import)
import t4pair3                                        # noqa: E402
from readout_seed3 import mean, se_of                 # noqa: E402
from t4pair import f3                                 # noqa: E402

assert pair3_fam.SEEDS == t4pair3.SEEDS == SEEDS
FAM = pair3_fam.FAM


def line(sb, ffc):
    """One line's row from the recomputed S_B and first feasible call of the paired episodes: {problem: {seed: value}} each."""
    P = sorted(sb)
    return {"n": sum(len(sb[p]) for p in P), "S_B": mean([mean([sb[p][k] for k in SEEDS]) for p in P]),
            "se_problems": se_of([mean([sb[p][k] for k in SEEDS]) for p in P]),
            "se_seeds": se_of([mean([sb[p][k] for p in P]) for k in SEEDS]),
            "feasible_B": sum(ffc[p][k] is not None for p in P for k in SEEDS),
            "feasible_by_problem": {p: [sum(ffc[p][k] is not None for k in SEEDS), len(SEEDS)] for p in P}}


base = pair3_fam.write_md


def write_md(res, path):
    res["seeds"] = list(SEEDS)
    res["lines"] = {nm: line({p: {k: s["seeds"][k]["arm"] for k in SEEDS} for p, s in res["pairs"][nm]["per_problem"].items()},
                             {p: {k: s["seeds"][k]["ffc"] for k in SEEDS} for p, s in res["pairs"][nm]["per_problem"].items()})
                    for nm in res["arms"]}
    res["lines"][res["ref"]] = line(res["ref_S_B"], res["ref_ffc"])
    json.dump(res, open(path[:-3] + ".json", "w", encoding="utf-8"), indent=1)
    base(res, path)
    t = open(path, encoding="utf-8").read().replace("three seeds paired", f"{LAB} paired", 1)
    P = sorted({p for r in res["lines"].values() for p in r["feasible_by_problem"]})
    L = ["", f"## 3. Each line alone, {LAB} (S_B recomputed from the stored episodes; form of the raw table of BASELINES_C2.md)", "",
         "| line | family | n | S_B | SE problems | SE seeds | feasible at B | " + " | ".join(P) + " |", "|---" * (7 + len(P)) + "|"]
    for nm, r in res["lines"].items():
        c = [r["feasible_by_problem"].get(p, [0, 0]) for p in P]
        L.append(f"| {nm} | {FAM} | {r['n']} | {f3(r['S_B'])} | {f3(r['se_problems'])} | {f3(r['se_seeds'])} | "
                 f"{r['feasible_B']}/{r['n']} ({r['feasible_B'] / max(1, r['n']):.2f}) | " + " | ".join(f"{a}/{b}" for a, b in c) + " |")
    open(path, "w", encoding="utf-8").write(t + "\n".join(L) + "\n")


t4pair3.write_md = write_md

if __name__ == "__main__":
    t4pair3.main()
