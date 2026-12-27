import json, sys
arm, ep, a, b, cap = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
pr = None
for l in open("t3.jsonl"):
    x = json.loads(l)
    if x["arm"] != arm or x["ep"] != ep: continue
    if x["call"] is not None: pr = x["call"]
    if not a <= (pr or 0) <= b: continue
    t = (x["shown"] or "").split("ACTION:")[0].strip().replace("\n", " ")
    print(f"[{x['call']}] {x['kind']} on #{x['parent']} think {x['think']} obj {x.get('obj') and round(x['obj'], 1)} {'FEAS' if x.get('feas') else x.get('fails')} {'BETTER' if x.get('better') else ''} inc {x.get('inc') and round(x['inc'], 1)} | {(x['action'] or '')[:160]}\n     {t[:cap]}")
