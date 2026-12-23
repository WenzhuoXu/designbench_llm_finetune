"""examples4.py BRIDGE_DIR OUT_DIR: one text per cell from bridge4 (the first state, by prefix_id, with an admitted reply whose
verb set differs from the 27B's if there is one, else the first): hint, the 27B's action, every admitted reply (thinking + answer)."""
import json
import os
import sys

br, out = sys.argv[1:3]
os.makedirs(out, exist_ok=True)
B = sorted((json.loads(l) for l in open(os.path.join(br, "bridges.jsonl"), encoding="utf-8")), key=lambda e: e["prefix_id"])
for cell in sorted({e["cell"] for e in B}):
    es = [e for e in B if e["cell"] == cell]
    e = next((x for x in es if any(not g["verb_set_equal"] for g in x["guided"])), es[0])
    L = [f"cell {cell}   state {e['prefix_id']}   problem {e['problem_id']}   admitted replies {len(e['guided'])}",
         "", "HINT (appended to the hinted prompt only):", e["hint"].strip(), "",
         f"27B ACTION: {e['a_action']}   PARENT #{e['a_parent']}", ""]
    for g in e["guided"]:
        L += ["=" * 100, f"reply {g['gid']}   think {g['think_tokens']} tok   native {g['native']:.3f}   moves {g['moves']}   "
              f"verbs {g['verbs']}   verb set = 27B: {g['verb_set_equal']}   parent = 27B: {g['parent_equal']}", "",
              "<think>", g["z"].strip(), "</think>", "", g["answer"].strip(), ""]
    name = cell.replace("|", "_")
    with open(os.path.join(out, name + ".txt.tmp"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    os.replace(os.path.join(out, name + ".txt.tmp"), os.path.join(out, name + ".txt"))
    print(os.path.join(out, name + ".txt"))
