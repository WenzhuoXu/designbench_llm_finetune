"""rows18.py BANK POOLDIR GENDIR: the deterministic row checks of the stage 18 order, on the files the trainer reads. No model, no solve.
 1 generated-start prompts have the form of the circuit's design-0 prompt   2 anchor prompts carry the operating-point table in every full reading and
 the present device names   3 the level function on stored readings"""
import collections
import json
import re
import sys

from dopt import context as CX
from dopt.env import Result
from dopt.episode import Episode
from dopt.families import make_env
from dopt_rl import gst_level as GL
from dopt_rl import tlc_level as TL

BANK, PD, GD = sys.argv[1:4]
NUM = re.compile(r"[-+]?\d+(?:\.\d+)?(?:e[-+]?\d+)?")


def shape(t):
    """A prompt with numbers, verdicts, regions and column padding taken out."""
    t = NUM.sub("#", t)
    t = re.sub(r"\b(ok|VIOLATED)\b", "V", t)
    t = re.sub(r"\b(sat|saturation|triode|linear|off|cutoff|cut-off|subth|subthreshold|weak|ohmic)\b", "R", t)
    return [re.sub(r"[ ]+", " ", l).strip() for l in t.split("\n")]


def load(path):
    return [json.loads(l) for l in open(path)]


rows = load(PD + "/pool.jsonl")
d0 = {}
for e in rows:
    if e["family_id"] == "T1pub" and e["source"] == "initial":
        ep, m = Episode.from_log(load(f"{PD}/{e['log']}"), make_env("T1pub"), upto=0)
        assert not m
        d0[e["problem_id"]] = CX.build_messages(ep, 3)
C, ex = collections.Counter(), {}
for e in load(GD + "/index.jsonl"):
    L = load(f"{GD}/{e['log']}")
    ep, m = Episode.from_log(L, make_env("T1pub"), upto=0)
    x, y = CX.build_messages(ep, 3), d0[e["problem_id"]]
    r = ep.nodes[0].result
    C["starts"] += 1
    C["restore mismatches"] += bool(m)
    C["two messages, system text identical to design 0's"] += int(len(x) == len(y) == 2 and x[0] == y[0])
    a, b = shape(x[1]["content"]), shape(y[1]["content"])
    dif = [(p, q) for p, q in zip(a, b) if p != q]
    C["same line count"] += len(a) == len(b)
    for p, q in dif:
        k = (p.split(" ")[0] + " | " + q.split(" ")[0])[:60]
        C["line differs: " + k] += 1
        ex.setdefault(k, (p[:160], q[:160]))
    C["infeasible, valid, call 0 of 40"] += int(not r.feasible and not r.failure and ep.calls == 0 and ep.B == 40)
    C["prompt names edits, k or a base"] += int(bool(re.search(r"\b(perturb|generated|edits? away|base design)\b", x[1]["content"])))
print("1", json.dumps(C, indent=1)); print(json.dumps(ex, indent=1))
A, bl = collections.Counter(), collections.defaultdict(list)
for e in rows:
    if e["family_id"] == "T1pub" and e["phase"] == "improve":
        bl[e["log"]].append(e)
for log, es in sorted(bl.items()):
    L = load(f"{PD}/{log}")
    for e in es:
        ep, m = Episode.from_log(L, make_env("T1pub"), upto=int(e["upto"]), resolve=False)
        x = CX.build_messages(ep, e["k_used"])
        t = "\n".join(z["content"] for z in x[1:])
        full, op = t.count("(AnalogGym benches)"), t.count("OPERATING POINT (unity-gain buffer copy, 27 C)")
        nofail = [n for n in ep.nodes if not n.result.failure]
        A["rows"] += 1
        A["mismatches"] += bool(m)
        A["full readings"] += full
        A["operating-point tables"] += op
        A["rows with a table"] += op > 0
        A["readings of a design without a table (no valid solve)"] += full - op
        A["old device name left"] += int(bool(re.search(r"(?<![A-Za-z0-9_])BIASCM_NMOS\b", t)) and e["problem_id"] in ("T1pub_HoiLee_AFFC", "T1pub_Leung_DFCFC1"))
        A["feasible design held"] += ep.incumbent() is not None
print("2", json.dumps(A, indent=1))
S, ts = collections.Counter(), []
P = {json.loads(l)["problem_id"][6:]: json.loads(l) for l in open("/project/community/wxu2/dopt_b1_9b/lab27/t1op/data/train_t1op.jsonl")}
for f in ("bases", "starts", "anchors"):
    for r in load(f"{BANK}/{f}.jsonl"):
        if "result" not in r:
            continue
        res, p = Result.from_json(r["result"]), P[r["c"]]
        L0, p0, f0, s0 = TL.level(p, res)
        L1, p1, f1, s1 = GL.level(p, res)
        S["designs"] += 1
        settled = TL.margins(p, res)["Ts"] > -1e5
        lim = next(c["limit"] for c in p["constraints"] if c["name"] == "Ts")
        if f0 or settled:
            S["feasible or settling: level unchanged"] += int((L0, p0, f0, s0) == (L1, p1, f1, s1))
            S["feasible or settling"] += 1
            if not f0:
                S["settling: line score above the non-settling ceiling"] += int(s1["Ts"] >= lim / GL.T_END_US)
        else:
            S["no settling value"] += 1
            late = ((res.diagnostics.get("native") or {}).get("metrics") or {}).get("late_err")
            S["no settling value, no transient result"] += late is None
            if late is not None:
                ts.append((s1["Ts"], late))
                S["0 < s_Ts <= limit / T_end, others unchanged, level up"] += int(0 < s1["Ts"] <= lim / GL.T_END_US and all(s0[k] == s1[k] for k in s0 if k != "Ts") and L1 > L0)
ts.sort()
print("3", json.dumps(S, indent=1)); print("s_Ts min / median / max", ts[0], ts[len(ts) // 2], ts[-1], "late_err below .01:", sum(b < .01 for _, b in ts))
