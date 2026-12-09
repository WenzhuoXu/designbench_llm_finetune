"""cs3 three-seed held-out reference (coordinator 12-08 22:15).

Per-seed S_B, overall and per family; the three-seed mean with two se's; the per-problem table.

Scoring is as in dopt.rescore. Each episode takes its problem's witnesses_private and objective from the problem files,
and is scored at the problem file's own q_scale (the scale of record: log for the T4 rev-2 file, linear elsewhere).

  seed_table.py MEAS_DIR OUT_PREFIX REF_RESCORE_JSON PROBLEMS_FILE...

REF_RESCORE_JSON is the stored seed-0 rescore (meas_r3/rescore_s1.json). The script reprints its cs3 family values beside
the seed-0 values computed here.
"""
import copy
import glob
import json
import math
import os
import sys
from collections import defaultdict

from dopt.families import family_of
from dopt.replay import read_log
from dopt.score import episode_score

M, OUT, REF = sys.argv[1], sys.argv[2], sys.argv[3]
PF = sys.argv[4:]
prob = {}
for f in PF:
    for line in open(f, encoding="utf-8"):
        if line.strip():
            p = json.loads(line)
            prob[p["problem_id"]] = p

SB = defaultdict(dict)    # (family, problem_id) -> {seed: S_B}
S20 = defaultdict(dict)
scale = {}
failed, method = [], set()
for path in sorted(glob.glob(os.path.join(M, "runs", "sft", "episodes_*", "*", "*.jsonl"))):
    for recs in read_log(path):
        h, foot = recs[0], recs[-1]
        if foot.get("type") != "footer":
            continue
        pid, seed = h["problem_id"], int(h.get("seed"))
        fam = family_of(h["problem"]["family"])
        method.add(h["method"])
        p = copy.deepcopy(h["problem"])
        p["witnesses_private"] = prob[pid]["witnesses_private"]
        p["objective"] = dict(prob[pid]["objective"])
        s = p["objective"].get("q_scale", "linear")
        p["objective"]["q_scale"] = s
        scale[(fam, pid)] = s
        if foot.get("failed"):
            failed.append((pid, seed))
            continue
        sc = episode_score([dict(recs[0], problem=p)] + recs[1:])
        SB[(fam, pid)][seed] = sc["S_B"]
        S20[(fam, pid)][seed] = sc["S_20"]

SEEDS = sorted({k for d in SB.values() for k in d})
FAMS = sorted({f for f, _ in SB})
mean = lambda xs: sum(xs) / len(xs) if xs else float("nan")
sd = lambda xs: math.sqrt(sum((x - mean(xs)) ** 2 for x in xs) / (len(xs) - 1)) if len(xs) > 1 else float("nan")
f3 = lambda x: "-" if x is None or (isinstance(x, float) and math.isnan(x)) else "%.3f" % x


def group(fam=None):
    return sorted(k for k in SB if fam is None or k[0] == fam)


res = {"method": sorted(method), "seeds": SEEDS, "failed_episodes": failed, "per_seed": {}, "three_seed": {}, "per_problem": []}
L = ["# cs3 (SFT 9B round 3) held-out reference, seeds %s" % ", ".join(map(str, SEEDS)), "",
     "S_B at each problem's scale of record (T4 log, others linear), as dopt.rescore and the compare tables. %d failed episodes%s." % (
         len(failed), (": " + ", ".join("%s s%d" % x for x in failed)) if failed else ""), "",
     "## S_B per seed", "", "| seed | all (n) | " + " | ".join(FAMS) + " |", "|---|---|" + "---|" * len(FAMS)]
for s in SEEDS:
    row = {}
    for fam in [None] + FAMS:
        xs = [SB[k][s] for k in group(fam) if s in SB[k]]
        row[fam or "all"] = {"S_B": mean(xs), "n": len(xs)}
    res["per_seed"][s] = row
    L.append("| %d | %s (%d) | %s |" % (s, f3(row["all"]["S_B"]), row["all"]["n"], " | ".join(f3(row[f]["S_B"]) for f in FAMS)))

L += ["", "## Three-seed mean", "",
      "se_seeds = sd of the per-seed values / sqrt(seeds); se_problems = sd over problems of the per-problem seed means / sqrt(problems).", "",
      "| group | problems | S_B mean | se_seeds | se_problems | S_20 mean |", "|---|---|---|---|---|---|"]
for fam in [None] + FAMS:
    ks = [k for k in group(fam) if all(s in SB[k] for s in SEEDS)]
    per_seed = [mean([SB[k][s] for k in ks]) for s in SEEDS]
    pm = [mean([SB[k][s] for s in SEEDS]) for k in ks]
    p20 = [mean([S20[k][s] for s in SEEDS]) for k in ks]
    v = {"problems": len(ks), "S_B": mean(pm), "se_seeds": sd(per_seed) / math.sqrt(len(SEEDS)),
         "se_problems": sd(pm) / math.sqrt(len(pm)) if pm else float("nan"), "S_20": mean(p20)}
    res["three_seed"][fam or "all"] = v
    L.append("| %s | %d | %s | %s | %s | %s |" % (fam or "all", v["problems"], f3(v["S_B"]), f3(v["se_seeds"]), f3(v["se_problems"]), f3(v["S_20"])))

L += ["", "## Per problem (S_B)", "",
      "| family | problem | scale | " + " | ".join("s%d" % s for s in SEEDS) + " | mean | sd over seeds |",
      "|---|---|---|" + "---|" * (len(SEEDS) + 2)]
for k in group():
    xs = [SB[k].get(s) for s in SEEDS]
    ok = [x for x in xs if x is not None]
    r = {"family": k[0], "problem_id": k[1], "scale_of_record": scale[k],
         "S_B": {str(s): SB[k].get(s) for s in SEEDS}, "S_20": {str(s): S20[k].get(s) for s in SEEDS},
         "S_B_mean": mean(ok), "S_B_sd": sd(ok)}
    res["per_problem"].append(r)
    L.append("| %s | %s | %s | %s | %s | %s |" % (k[0], k[1], scale[k], " | ".join(f3(x) for x in xs), f3(r["S_B_mean"]), f3(r["S_B_sd"])))

# Stored seed-0 values (meas_r3 rescore, cs3 arm), at each family's scale of record, beside this script's seed 0.
try:
    ref = json.load(open(REF))
    by = {(a["scale"], a["method"]): a for a in ref["aggregate"]}
    fam_scale = {k[0]: scale[k] for k in scale}
    chk = []
    for fam in FAMS:
        a = by.get((fam_scale[fam], "cs3_qwen35_9b"))
        if a and 0 in res["per_seed"]:
            chk.append("%s %s stored %.4f / here %.4f" % (fam, fam_scale[fam], a["families"][fam]["S_B"], res["per_seed"][0][fam]["S_B"]))
    L += ["", "Seed 0 against the stored meas_r3 rescore: " + "; ".join(chk)]
    res["seed0_vs_stored"] = chk
except Exception as e:
    L += ["", "stored seed-0 comparison not available: %r" % e]

open(OUT + ".md", "w", encoding="utf-8").write("\n".join(L) + "\n")
json.dump(res, open(OUT + ".json", "w", encoding="utf-8"), indent=1)
print("\n".join(L))
