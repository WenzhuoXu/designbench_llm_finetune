"""lab27 step 5, three-seed paired S_B table on a held-out family other than T4 (coordinator 12-13 12:1x: T2pub against the
labelled held-out file, as for T4). The numbers are t4pair3.py's (t4pair.load / readout_d.episode with the problem file's own
witnesses_private and objective, seed k paired with seed k, the (a) / (b) split at the first call both episodes of a pair are
feasible, se_problems and se_seeds); this script only writes the table with the family's name and scale of record and
without t4pair3's T4 edit sections (spreader sheets, component rotations).

  PYTHONPATH=<this dir>:<step4 dir>:<harness>:<seed3> $DOPT_PY pair3_fam.py --family T2pub --ref 'GLOB_WITH_{k}' \
      --arm 'NAME=GLOB_WITH_{k}' --problems F --out PREFIX
"""
from __future__ import annotations

import json
import sys

import t4pair3
from readout_seed3 import mean
from t4pair import SEEDS, f3, pm


def _pop_family(argv):
    i = argv.index("--family")
    fam = argv[i + 1]
    del argv[i:i + 2]
    return fam


FAM = _pop_family(sys.argv)


def write_md(res, path):
    ref, arms, PR = res["ref"], res["arms"], res["pairs"]
    sc = sorted({(json.loads(l)["objective"].get("q_scale") or "linear")
                 for l in open(res["problems_file"], encoding="utf-8") if l.strip()})
    L = [f"# {', '.join(arms)} - {ref} on held-out {FAM}, three seeds paired (seed k with seed k)", "",
         f"Problem file `{res['problems_file']}` ({res['n_problems_file']} problems); paired {len(res['paired'])} "
         f"(problems every arm and {ref} have at every seed); missing {res['missing'] or 'none'}; excluded files "
         f"(failed or seed mismatch) {len(res['excluded_files'])}; B {res['B']}.", ""]
    L += [f"- {nm}: `{res['globs'][nm]}`" for nm in [*arms, ref]]
    L += ["", f"Record scale ({FAM} {'/'.join(sc)}). (a) = calls before both episodes of the pair are feasible; (b) = calls "
          "from then on plus the .3 final term (to (a) when one is never feasible by B). d = a + b, arm - " + ref + ". "
          "Definitions in t4pair.py.", "",
          "## 1. Per seed (mean over problems, se over problems)", "",
          f"| cell (n) | arm | seed | arm S_B | {ref} S_B | d (se) W/L | (a) (se) | (b) (se) | both feasible at call 0 | "
          "one never feasible |", "|---" * 10 + "|"]
    for c in PR[arms[0]]["cells"]:
        for nm in arms:
            r = PR[nm]["cells"][c]
            for k, q in r["per_seed"].items():
                L.append(f"| {c} ({r['n']}) | {nm} | {k} | {f3(q['arm'])} | {f3(q['ref'])} | {pm(q['d'])} {q['W']}/{q['L']} | "
                         f"{pm(q['a'])} | {pm(q['b'])} | {q['both_at0']} | {q['one_never']} |")
            L.append(f"| {c} ({r['n']}) | {nm} | mean over seeds (se_problems; se_seeds) | {f3(r['arm'])} | {f3(r['ref'])} | "
                     + " | ".join(f"{f3(r[key]['mean'], sign=True)} ({f3(r[key]['se_problems'])}; {f3(r[key]['se_seeds'])})"
                                  + (f" {r[key]['W']}/{r[key]['L']}" if key == "d" else "") for key in ("d", "a", "b"))
                     + " | | |")
    hdr = " | ".join(f"{nm} S_B | {nm} d | {nm} (a) | {nm} (b) | {nm} Fb" for nm in arms)
    L += ["", "## 2. Per problem and seed", "",
          f"| problem | seed | {ref} S_B | {hdr} | first feasible call {' / '.join([*arms, ref])} |",
          "|---" * (4 + 5 * len(arms)) + "|"]
    for p in res["paired"]:
        for k in SEEDS:
            cols = " | ".join(f"{f3(q['arm'])} | {f3(q['d'], sign=True)} | {f3(q['a'], sign=True)} | {f3(q['b'], sign=True)} | "
                              f"{q['Fb']}" for q in [PR[nm]["per_problem"][p]["seeds"][k] for nm in arms])
            ffc = " / ".join([str(PR[nm]["per_problem"][p]["seeds"][k]["ffc"]) for nm in arms] + [str(res["ref_ffc"][p][k])])
            L.append(f"| {p} | {k} | {f3(res['ref_S_B'][p][k])} | {cols} | {ffc} |")
        cols = " | ".join(f"{f3(m['arm'])} | {f3(m['d'], sign=True)} | {f3(m['a'], sign=True)} | {f3(m['b'], sign=True)} | "
                          for m in [PR[nm]["per_problem"][p]["mean"] for nm in arms])
        L.append(f"| {p} | mean | {f3(mean([res['ref_S_B'][p][k] for k in SEEDS]))} | {cols} | |")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")


t4pair3.write_md = write_md

if __name__ == "__main__":
    t4pair3.main()
