"""show_t1s8.py DIR: deterministic reading of the T1s pool of stage 18 against pool_t1s: names, call statement, the prompt of a start, a one-line summary."""
import collections, difflib, json, re, sys
from dopt import context as CX
from dopt.episode import Episode
from dopt.families import make_env
from dopt_rl import t1s_env, t1s8_env
D, S = sys.argv[1], "/project/community/wxu2/dopt_b1_9b/pool_t1s"
rows = [json.loads(l) for l in open(D + "/pool.jsonl")]
C, names, shown = collections.Counter(), collections.Counter(), 0
for e in rows:
    a, b = ([json.loads(l) for l in open(f"{d}/{e['log']}")] for d in (S, D))
    p, q = a[0]["problem"], b[0]["problem"]
    C["other problem fields changed"] += any(p[k] != q[k] for k in p if k not in ("budget_B", "reading0"))
    C["stored result changed"] += p["reading0"]["result"] != q["reading0"]["result"]
    n = q["reading0"]["result"]["diagnostics"]["native"]
    dev = {d for d in (q["spec"].get("source_design0") or {}).get("tunable") or {} if "MM" in d}
    if any("_DC" in str(r[0]) for r in n.get("op") or []):
        op = {r[0] for r in t1s8_env.op_rows(n["op"])}
        names["op names = netlist instance names" if op == dev else "differ"] += 1
    t0, t1 = p["reading0"]["text"].split("\n"), q["reading0"]["text"].split("\n")
    ch = [l for l in difflib.unified_diff(t0, t1, lineterm="", n=0) if l[:1] in "+-" and l[:3] not in ("+++", "---")]
    for l in ch:
        C["changed line: " + ("op row" if re.match(r"[+-]X", l) else l[:1] + l[1:].split(" ")[0])] += 1
    st = n["eval"]["phase_margin_status"]
    if (shown == 0 and "XDUT_DC.MM0" in json.dumps(n["op"])) or (shown == 1 and st == "stable_no_crossing"):
        shown += 1
        ep, m = Episode.from_log(b, make_env("T1s"), upto=0)
        x = CX.build_messages(ep, 3)
        print("=" * 30, e["topology"], m)
        print("\n".join(l for l in x[0]["content"].split("\n") if "simulator calls" in l or l.startswith("CONSTRAINTS")))
        print(x[1]["content"])
        print("ONE LINE:", CX._constraint_values(ep.nodes[0].result, ep.env), CX._worst_txt(ep.nodes[0].result))
print(dict(C)); print(dict(names))
