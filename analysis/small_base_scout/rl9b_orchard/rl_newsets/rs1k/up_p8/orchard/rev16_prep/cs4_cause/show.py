import json, sys
arm, ep, a, b, cap = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
K = {"PM_min": "PM", "gain": "gain", "Ts": "Ts", "PSRR_pos": "P+", "PSRR_neg": "P-", "CMRR": "CM", "vos_abs": "vos"}
for l in open("e1.jsonl"):
    x = json.loads(l)
    if x["arm"] != arm or x["ep"] != ep or not a <= (x["call"] or x["t"]) <= b: continue
    t = (x["ans"] or "").split("ACTION:")[0].strip().replace("\n", " ")
    v = " ".join(f"{s}{'*' if n in x['viol'] or (n == 'PM_min' and 'PM_max' in x['viol']) else ''}={x['vals'][n]:.3g}" for n, s in K.items()) if "vals" in x else x["kind"]
    act = (x["action"] or "").replace("CAPACITOR_", "C").replace("CURRENT_0_BIAS", "I").replace("_PMOS", "p").replace("_NMOS", "n")
    print(f"[{x['call']}] #{x.get('node')}<-#{x['parent']} pnv {x.get('pnv')}->{x.get('nv')} think {x['think']} | {act}\n    {v}\n    {t[:cap]}")
    if x.get("feas"): break
