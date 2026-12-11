"""cap5fv2 build check (read only): impl_cap5fv2's handoff.plan_group on the T4|improve groups of a stored cap5fv update
reproduces cap5fv's stored plans (start, n_dec, calls, kinds, h0, h, kept) and adds inc_raw0 / inc_raw; pay_group under the new
rule vs the cap5fv rule on the stored finishes (rows with r_raw 0, S 1); a cap5fv plan (old version, no inc_raw) is unvalued.
  PYTHONPATH=harness_cap5fv2:impl_cap5fv2 $DOPT_PYTHON check_cap5fv2_plans.py <cap5fv/prover/stepNNNNN>"""
import collections
import glob
import json
import math
import os
import sys

from dopt_vm import handoff, prover

S = sys.argv[1]
plans = {os.path.basename(p)[:-5]: json.load(open(p)) for p in glob.glob(S + "/plans/*.json")}
res = {}
for f in glob.glob(S + "/out/*.jsonl"):
    for line in open(f):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if r.get("mode") == "finisher":
            res[r["key"]] = r
groups = collections.defaultdict(dict)
for b, pl in plans.items():
    if pl.get("phase0") == "improve" and "error" not in pl:
        groups[b.rsplit("__", 1)[0]][b] = pl


def u_old(fr):
    if not fr or not fr.get("complete"):
        return None
    return handoff.U_FAIL if fr.get("f_fin") is None else math.log(handoff.U_NUM / (max(0.0, float(fr["f_fin"])) + handoff.U_EPS))


cfg = {"cell": "T4|improve", "S_fit": {"T4|improve": 1.0}}
n = mism = same = differ = none_fin = unval_old = raw_none = 0
for g, mem in sorted(groups.items()):
    recs = {b: prover._load_recs(pl["log"]) for b, pl in mem.items()}
    h = recs[next(iter(recs))][0]
    fam, prob = str(h["family"])[:2], h["problem"]
    new = handoff.plan_group(recs, prover._env(fam, prob), fam)
    for b, pl in sorted(mem.items()):
        n += 1
        nb = new[b]
        bad = [k for k in ("start", "n_dec", "calls", "kinds", "h0", "h", "kept") if nb[k] != pl[k]]
        if bad:
            mism += 1
            print("PLAN MISMATCH", b, bad)
        assert len(nb["inc_raw"]) == nb["n_dec"] and nb["version"] == handoff.VERSION
        raw_none += sum(v is None for v in [nb["inc_raw0"]] + nb["inc_raw"])
        fin = {d: res.get(u) for d, u in pl["units"].items()}
        rows = {b: [{"c_abs": c, "r_raw": 0.0} for c in pl["calls"]]}
        pn = handoff.pay_group({b: nb}, fin, rows, cfg)[b]
        if handoff.pay_group({b: pl}, fin, rows, cfg)[b] is None:
            unval_old += 1
        U = {k: u_old(fin.get(k)) for k in [pl["h0"]] + pl["h"]}
        if any(v is None for v in U.values()):
            print("unvalued (incomplete finish):", b, "new:", pn)
            continue
        du_old, prev = [], pl["h0"]
        for hk in pl["h"]:
            du_old.append(0.0 if hk == prev else U[hk] - U[prev])
            prev = hk
        nf = sum(fin[k].get("f_fin") is None for k in [pl["h0"]] + pl["h"])
        none_fin += nf > 0
        if pn and all(abs(a - c) < 1e-12 for a, c in zip(pn["dU"], du_old)):
            same += 1
        else:
            differ += 1
            print(f"{b}: finishes without a feasible design {nf}; inc_raw0 {nb['inc_raw0']} inc_raw {nb['inc_raw']}; "
                  f"f_fin {[fin[k].get('f_fin') for k in [pl['h0']] + pl['h']]}; dU cap5fv {[round(x, 4) for x in du_old]} "
                  f"-> cap5fv2 {[round(x, 4) for x in pn['dU']] if pn else pn}")
print(f"sessions {n} in {len(groups)} groups: plan mismatches {mism}; dU equal {same}, differ {differ}; sessions with a "
      f"finish without a feasible design {none_fin}; inc_raw None entries {raw_none}; cap5fv plans unvalued under cap5fv2 "
      f"{unval_old}/{n}")
