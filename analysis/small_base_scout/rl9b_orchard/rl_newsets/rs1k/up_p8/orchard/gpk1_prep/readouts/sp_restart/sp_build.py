"""sp_build.py OUT_DIR: per-problem scales for the gpk1 pools (no simulation).
  sp_pool.json   pool_pkb1's s_P (dopt_rl.reward.objective_scale as pool.py stamps it), one value per family|problem:
                 the non-1 values of the problem's pool_pkb1 rows (the 1 of T1pub improve rows is reward.improve_scale's
                 S_P_LOG, not a scale); two values -> listed in sp_two.json, the one of the later pool (pkb1_work/pool_new,
                 family unit over the union of the T4 train files) kept
  o_board.json   pkb1's T4 offset t4val.board_offset per T4 problem, from the problem spec
  s_t1.json      pkb1's T1pub scale lsearch.s_table (configs/s_table_imp1.json)"""
import json, os, sys
from collections import defaultdict
R9 = "/project/community/wxu2/dopt_b1_9b"
OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)
from dopt.families.t4_thermal import env as T4
vals = defaultdict(lambda: defaultdict(set))
for l in open(f"{R9}/pool_pkb1/pool.jsonl"):
    e = json.loads(l)
    sp = e.get("s_P")
    if sp is None:
        continue
    sp = float(sp)
    if e.get("family_id") == "T1pub" and e.get("phase") == "improve" and sp == 1.0:
        continue
    vals[f"{e['family_id']}|{e['problem_id']}"][e.get("pool_source")].add(round(sp, 9))
sp, two = {}, {}
for k, by in vals.items():
    allv = sorted(set().union(*by.values()))
    if len(allv) == 1:
        sp[k] = allv[0]
    else:
        two[k] = {src: sorted(v) for src, v in by.items()}
        nv = by.get("pool_new")
        if nv is None or len(nv) != 1:
            raise SystemExit(f"{k}: two values and no single pool_new value: {two[k]}")
        sp[k] = sorted(nv)[0]
need = set()
for p in (f"{R9}/pool_gpk1c/pool.jsonl", f"{R9}/pool_gpk1c/fixed_27b.jsonl", f"{R9}/pool_pkb1/pool.jsonl"):
    for l in open(p):
        e = json.loads(l)
        need.add(f"{e.get('family_id') or e.get('family')}|{e['problem_id']}")
print("problems in the three pools", len(need), "with a pool scale", len(need & set(sp)), "without", sorted(need - set(sp)))
print("two values:", len(two))
for k, v in sorted(two.items()):
    print("  ", k, v, "->", sp[k])
ob = {}
probs = {}
for f in (f"{R9}/lab27/r5/data/T4_v42_train_prelim.jsonl", f"{R9}/pkb1_prep/data/T4_new40_train.jsonl"):
    for l in open(f):
        p = json.loads(l)
        probs[p["problem_id"]] = p
for k in sorted(need):
    fam, pid = k.split("|", 1)
    if fam != "T4":
        continue
    s = probs[pid]["spec"]
    cm2 = (float(s["Lx_mm"]) / int(s["grid_cols"])) * (float(s["Ly_mm"]) / int(s["grid_rows"])) / 100.0
    ob[pid] = 0.01 * cm2 * T4.FILL_PRICE / (T4.K_CU - float(s["k_board"]))
st = json.load(open(f"{R9}/impl_gpk1d/configs/s_table_imp1.json"))
json.dump(sp, open(f"{OUT}/sp_pool.json", "w"), indent=1, sort_keys=True)
json.dump(two, open(f"{OUT}/sp_two.json", "w"), indent=1, sort_keys=True)
json.dump(ob, open(f"{OUT}/o_board.json", "w"), indent=1, sort_keys=True)
json.dump(st["s"], open(f"{OUT}/s_t1.json", "w"), indent=1, sort_keys=True)
print("o_board range", min(ob.values()), max(ob.values()), "n", len(ob))
print("T1pub:", {k: (sp.get(k), st["s"].get(k.split("|")[1])) for k in sorted(need) if k.startswith("T1pub")})
print("s_table rule:", st.get("rule"), "| circuits_without:", st.get("circuits_without"))
