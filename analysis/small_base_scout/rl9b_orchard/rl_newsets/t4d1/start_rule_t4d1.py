"""t4d1 start rule (PLAN_t4disc_20261214.md "Start"; r2 4.5): cs3, unless rs1 passes the both-standard-errors rule on this
stage's target against its own start.

Scope: method and data only.

  python start_rule_t4d1.py SCORE_DIR ARM REF      (SCORE_DIR holds the kit scorer's score_ARM.json and score_REF.json)

Target = part (b) (calls from the one at which both episodes of a pair hold a feasible design, plus the .3 final term) of
the paired difference ARM - REF in the best-class finished S_40 (the scorer's `stage` reading and its own `split`), seed k
paired with seed k, on the 10 held-out T4 v4.2 problems x 3 seeds.
  mean         mean over problems of the problem's mean over its seeds
  se_problems  standard error of those problem means
  se_seeds     standard error of the per-seed means (each the mean over the problems of that seed)
ARM passes when mean > 0, mean > se_problems and mean > se_seeds, on all 30 pairs. Prints one JSON line; exit 0.
"""
import importlib.util
import json
import os
import sys


def main():
    d, arm, ref = sys.argv[1:4]
    spec = importlib.util.spec_from_file_location("t4d1_score_kit", os.path.join(d, "t4d1_score.py"))
    SC = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(SC)
    A = json.load(open(os.path.join(d, f"score_{arm}.json")))
    R = {(e["problem_id"], e["seed"]): e for e in json.load(open(os.path.join(d, f"score_{ref}.json")))}
    by_p, by_s = {}, {}
    for e in A:
        c = R.get((e["problem_id"], e["seed"]))
        if c is None:
            continue
        b = SC.split(e, c, "stage")[2]
        by_p.setdefault(e["problem_id"], []).append(b)
        by_s.setdefault(e["seed"], []).append(b)
    pairs = sum(len(v) for v in by_p.values())
    pm = [SC.mean(v) for v in by_p.values()]
    sm = [SC.mean(v) for v in by_s.values()]
    mean, se_p, se_s = SC.mean(pm), SC.se(pm), SC.se(sm)
    ok = (pairs == 30 and len(by_p) == 10 and len(by_s) == 3 and mean is not None and se_p is not None
          and se_s is not None and mean > 0.0 and mean > se_p and mean > se_s)
    print(json.dumps({"arm": arm, "ref": ref, "target": "stage S_40 part (b)", "pairs": pairs, "problems": len(by_p),
                      "seeds": len(by_s), "mean": mean, "se_problems": se_p, "se_seeds": se_s, "passes": bool(ok)}))


if __name__ == "__main__":
    main()
