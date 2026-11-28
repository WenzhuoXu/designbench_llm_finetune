"""For the plumbing test of v3ra: the first problem of each family in a problems file (-> test_problems.jsonl) and a
few legal moves of its start design as the model would write them, with the family's DOMAIN line (-> moves.json).

usage: python gen_moves.py <v3ra> <code dir> <problems.jsonl> <families,> <out dir>
"""
import importlib.util
import json
import os
import sys

h_path, code, probs, fams, out = sys.argv[1:6]
sp = importlib.util.spec_from_file_location("h", h_path)
H = importlib.util.module_from_spec(sp)
sp.loader.exec_module(H)
D, L, R, get_domain = H.import_dataxp(code)
C = H.import_common()
import numpy as np  # noqa: E402

first = {}
for line in open(probs):
    r = json.loads(line)
    first.setdefault(r["variant"], r)
os.makedirs(out, exist_ok=True)
moves = {}
with open(os.path.join(out, "test_problems.jsonl"), "w") as fo:
    for v in fams.split(","):
        r = first[v]
        fo.write(json.dumps(r) + "\n")
        spec = r["spec"]
        dom = get_domain(v)
        st = dom.load(spec)
        ev = D.PhiEvaluator(dom, spec)
        cur = ev.score(st, seed0=D.stable_seed(spec["problem_id"], "eval", "s", 0))
        m = dict(cur.agg_metrics)
        system, _ = H.observation_native(C, dom, spec, st, m, L._binding_constraint(ev.program, m), [], None, v, "served")
        rng = np.random.default_rng(0)
        if H.is_native(dom):
            ms = [dom.format_move(x) for x in dom.legal_moves(st, rng)]
        else:
            ms = [dom.format_move(D.Move.from_dict({"i": c.i, "p": c.p, "v": c.v}))
                  for c in D.enumerate_candidates(dom, st, rng)]
        moves[v] = {"domain": system.splitlines()[0], "moves": ms[:: max(1, len(ms) // 6)][:6],
                    "problem_id": spec["problem_id"], "n_legal": len(ms)}
        print(v, spec["problem_id"], len(ms), "legal; e.g.", moves[v]["moves"][:2], flush=True)
json.dump(moves, open(os.path.join(out, "moves.json"), "w"), indent=1)
