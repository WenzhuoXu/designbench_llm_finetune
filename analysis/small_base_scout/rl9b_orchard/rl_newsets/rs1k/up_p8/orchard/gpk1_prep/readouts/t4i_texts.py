"""t4i_texts.py GEN_DIR OUT_DIR: one readable text per L_g = 2, 3, 4: the chain from s_0 whose G is the median of its L_g group."""
import json, os, sys
gen, out = sys.argv[1:3]
os.makedirs(out, exist_ok=True)
X = json.load(open(gen + "/chain_texts.json"))
for L in (2, 3, 4):
    g = sorted((x for x in X if x["k0"] == 0 and len(x["turns"]) == L), key=lambda x: x["G"])
    x = g[len(g) // 2]
    o = [f"{x['problem_id']}  window {x['root']}   9B chain L_g = {L} (median G of the {len(g)} chains from s_0 with this length)",
         f"trained return G = {x['G']:.4f} (D = 0); raw return {x['R']:.4f}, the 27B's {x['R_T']:.4f} over its L = {x['L_27B']}", "", "27B's chain:"]
    o += [f"  {i + 1}. {a}" for i, a in enumerate(x["a27B"])]
    for i, t in enumerate(x["turns"]):
        o += ["", "=" * 110, f"TURN {i + 1}   tier {t['tier']}, {'feasible' if t['feasible'] else 'infeasible'}, window G after this turn {t['G_so_far']:.4f}",
              "HINT (build time only, not in the training prompt):" + t["hint"].replace("\n", " "), "", "THINKING", t["z"].strip(), "", "ANSWER", t["answer"].strip()]
    fn = f"{out}/chain_L{L}_{x['problem_id']}.txt"
    open(fn, "w", encoding="utf-8").write("\n".join(o) + "\n")
    print(fn, len("\n".join(o)))
