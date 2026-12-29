#!/usr/bin/env python3
"""Deterministic row checks on the 13 design-0 readings of the t1op files. No solver is run. argv: 'new' or 'old'
('old' prints only the token counts of the present files under harness_rs1, for the side-by-side)."""
import copy, json, math, os, re, sys
sys.dont_write_bytecode = True
R9 = "/project/community/wxu2/dopt_b1_9b"
NEW = sys.argv[1] == "new"
sys.path.insert(0, R9 + ("/harness_t1op" if NEW else "/harness_rs1"))
os.environ["DOPT_AGFEAS"] = R9 + ("/lab27/t1op" if NEW else "/lab27/t1c") + "/stack/agfeas"
from transformers import AutoTokenizer
from dopt.context import build_messages, render_ids
from dopt.env import Edit
from dopt.episode import Episode
from dopt.families import make_env
TOK = AutoTokenizer.from_pretrained("/project/community/wxu2/hf/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a")
OLDF = [R9 + "/rs1_prep/heldout/T1pub.jsonl", R9 + "/lab27/t1c/data/train.jsonl"]
NEWF = [R9 + "/t1op_prep/heldout/T1pub_t1op.jsonl", R9 + "/lab27/t1op/data/train_t1op.jsonl"]
rows = lambda fs: [json.loads(l) for f in fs for l in open(f).read().splitlines()]
ntok = lambda s: len(TOK.encode(s, add_special_tokens=False))
old = {r["problem_id"]: r for r in rows(OLDF)}
bad = 0
for r in rows(NEWF if NEW else OLDF):
    pid = r["problem_id"]
    env = make_env("T1pub")
    ep = Episode(r, env, method="count")
    txt = r["reading0"]["text"]
    assert ep.nodes[0].reading == txt
    call1 = len(render_ids(TOK, build_messages(ep)))
    if not NEW:
        print("OLD %-18s reading %5d call-1 prompt %5d" % (pid, ntok(txt), call1))
        continue
    net, o = env.A["netlist"], old[pid]
    insts = [l.split()[0].lower() for l in net.splitlines() if re.match(r"xm\w+\s", l, re.I)]
    trows = [l.split() for l in txt.split("OPERATING POINT", 1)[1].splitlines()[1:] if l.startswith("  xm")]
    ok_rows = sorted(x[0] for x in trows) == sorted(insts) and len(set(insts)) == len(insts)
    na = sum("n/a" in l for l in txt.splitlines() if l.startswith("  xm"))
    # groups straight from the netlist text, independent of env and agfeas_eval
    grp = {}
    for a, k, b in re.findall(r"MOSFET_(\d+_\d+)_([LWM])_(\w+?MOS)\b", net):
        grp.setdefault((a, b), {})[k] = "MOSFET_%s_%s_%s" % (a, k, b)
    d0, P = r["design0"], r["design0"]["params"]
    s = sum(P[g["L"]] * P[g["W"]] * P[g["M"]] for g in grp.values())
    s += sum(v * 1e3 * 1e-3 * 5 for p, v in P.items() if p.startswith("RESISTOR")) + sum(v * 1085 for p, v in P.items() if p.startswith("CAPACITOR"))
    area, M, MO = math.sqrt(s), r["reading0"]["result"]["diagnostics"]["native"]["metrics"], o["reading0"]["result"]["diagnostics"]["native"]["metrics"]
    ok_area = abs(area - M["area"]) < 1e-9 * area and "AREA %.4g\n" % area in txt
    # every group has its own DESIGN line carrying its values, and its own table name
    desc = env.describe(d0).splitlines()
    names = {env.dev_of[g["W"]] for g in grp.values()}
    ok_desc = len(names) == len(grp) == len(env.dev) and all(
        sum(l.split()[0] == n and l.endswith("m %s" % P[env.dev[n]["M"]]) for l in desc) == 1 for n in names)
    ok_names = {x[1] for x in trows} == names
    # one verb on each formerly unreachable group: the .param line that changes
    role = {}
    for (a, b), g in sorted(grp.items()):
        role.setdefault(b, []).append((a, g))
    par = lambda d: {k: ".param %s=%r" % (k, float(v)) for k, v in env.net_params(d).items()}
    verbs = []
    if any(len(v) > 1 for v in role.values()):
        seen = {}
        for p, k in env.kind.items():        # the device map of the present env.py: the last group of a role wins
            m = re.match(r"MOSFET_\d+_\d+_([LWM])_(\w+?MOS)$", p)
            if m:
                seen[(m.group(2), k)] = p
        for (a, b), g in sorted(grp.items()):
            if seen[(b, "W")] != g["W"]:
                n = env.dev_of[g["W"]]
                nd, why = env.apply(d0, Edit("SET_W", (n, 2.5)))
                a0, a1 = par(d0), par(nd)
                diff = [k for k in a0 if a0[k] != a1[k]]
                okv = why is None and diff == [g["W"]]
                verbs.append((okv, "SET_W(%s, 2.5): %s -> %s" % (n, a0[g["W"]], a1[g["W"]])))
    mt = [k for k in M if k != "area" and M[k] != MO.get(k) and not (M[k] != M[k] and MO.get(k) != MO.get(k))]
    strip = lambda t: [l for l in t.splitlines() if not l.startswith(("  xm", "OPERATING", "AREA", "area"))]
    same = strip(txt) == strip(o["reading0"]["text"])
    ok = ok_rows and ok_area and ok_desc and ok_names and na == 0 and all(v[0] for v in verbs)
    bad += not ok
    print("NEW %-18s %s rows %d/%d n/a %d | groups %d, area %.3f (old %.3f) %s | DESIGN lines %d/%d, names %s | reading %5d call-1 prompt %5d | "
          "other lines as before %s, metrics that differ %s | errors %d (old %d)" % (
              pid, "ok" if ok else "FAIL", len(trows), len(insts), na, len(grp), M["area"], MO["area"], ok_area, len(names), len(grp), ok_names and ok_desc,
              ntok(txt), call1, same, mt, len(r["reading0"]["result"]["diagnostics"]["native"]["errors"]),
              len(o["reading0"]["result"]["diagnostics"]["native"]["errors"])))
    for v in verbs:
        print("    %s %s" % ("ok  " if v[0] else "FAIL", v[1]))
    # private reference designs: only whether the area limit changes sides (nothing of them is printed)
    flips = 0
    for w in (r.get("witnesses_private") or {}).values():
        Q = env.net_params(w["design"])
        flips += (sor_area_new := __import__("agfeas_eval").area_upstream(env.A, Q)) >= 500 and w["feasible"]
    print("    reference designs whose feasibility the full area changes: %d" % flips)
if NEW:
    print("ALL OK" if not bad else "FAILED %d" % bad)
