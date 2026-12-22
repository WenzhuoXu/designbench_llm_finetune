"""CBD1_S1_MOVES readout (coordinator 12-22): what kind of moves the finished cbd1 Stream 1 winners make. Stored files
only (stage_<r>.json, s<r>_b<k>.jsonl, DONE.json of every finished root); nothing is written next to them.
usage: python s1_moves.py ROOTS_DIR QTABLE OUT.json [extra root ids to include even without DONE.json]
Per root: outcome (no gain / improved / reached feasibility), stages, start oracle vs final oracle.
Moves: every design a branch created (nodes after the branch's n0), classified against
  (a) the root's start design (node 0 of the root's start log), and
  (b) the stage's start incumbent (else node 0): the form MFR1_CAUSE section 1 used (sig vs d_inc0),
  by T3 t3val.class_key's parts: I = installed set changed, M = material of a member installed in both changed,
  O = joint offset changed; '---' = same class (sizing only). Winner = nodes of each stage's winning branch; loser = nodes
  of the other branches at every stage, and of all three branches at a no-gain stop stage.
T3: end design (the final oracle's best node, else the final incumbent, else the final leader) member count and
  non-aluminium share against the start design; end oracle value against the frozen record level (q_table 'better').
T4: class change by t4val.class_key, plus sheet-configuration (t4val.config_of) and sheet-count changes; repair roots:
  crossing, the absolute call of the first raw-feasible design, refusal rate of winning vs losing branches' decisions."""
import json
import os
import sys
from collections import Counter, defaultdict

ROOTS, QT, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
EXTRA = set(sys.argv[4:])
qt = json.load(open(QT))
from dopt_rl import t3val  # noqa: E402
try:
    from dopt_rl import t4val  # noqa: E402
except Exception:  # noqa: BLE001
    t4val = None


def sig(d, d0):
    a = [int(v) for v in (d or {}).get("installed") or []]
    b = [int(v) for v in (d0 or {}).get("installed") or []]
    ma, mb = list((d or {}).get("mat") or []), list((d0 or {}).get("mat") or [])
    mat = any(x and y and i < len(ma) and i < len(mb) and ma[i] != mb[i] for i, (x, y) in enumerate(zip(a, b)))
    return "".join(c if f else "-" for c, f in zip("IMO", (a != b, mat, (d or {}).get("offset") != (d0 or {}).get("offset"))))


def read_nodes(path):
    nodes = {}
    for l in open(path):
        if not l.strip():
            continue
        r = json.loads(l)
        n = r.get("node")
        if isinstance(n, dict) and "id" in n:
            n = dict(n)
            oc = r.get("outcome") or {}
            n["_call"] = oc.get("call", n.get("call"))
            n["_supplied"] = r.get("type") == "supplied"
            nodes[int(n["id"])] = n
    return nodes


def feas(n):
    res = n.get("result") or {}
    return bool(res.get("feasible")) and res.get("objective") is not None


def t3_members(d):
    inst = [int(v) for v in d.get("installed") or []]
    mats = [m for m, i in zip(d.get("mat") or [], inst) if i]
    n = sum(inst)
    nonal = sum(1 for m in mats if not str(m).lower().startswith("al"))
    return {"members": n, "non_al": nonal, "non_al_share": nonal / n if n else None, "mats": dict(Counter(mats))}


def t4_parts(d, d0):
    out = {}
    try:
        out["cls"] = t4val.class_key(d) != t4val.class_key(d0)
        out["config"] = t4val.config_of(d) != t4val.config_of(d0)
        out["sheets"] = t4val.sheets_of(d) - t4val.sheets_of(d0)
    except Exception as e:  # noqa: BLE001
        out["err"] = str(e)[:200]
    return out


roots = []
mats_seen = Counter()
for rid in sorted(os.listdir(ROOTS)):
    rd = os.path.join(ROOTS, rid)
    dp = os.path.join(rd, "DONE.json")
    done = json.load(open(dp)) if os.path.exists(dp) else None
    if done is not None and done.get("stop") == "assigned_orchard":
        continue
    if done is None and rid not in EXTRA:
        continue
    stages = []
    r = 1
    while os.path.exists(os.path.join(rd, f"stage_{r}.json")):
        stages.append(json.load(open(os.path.join(rd, f"stage_{r}.json"))))
        r += 1
    if not stages:
        continue
    fam = rid.split("_")[0]
    pid = rid.split("__")[0]
    # root start design = node 0 of stage 1's state log (all branch logs carry it)
    b0 = stages[0]["branches"][0]
    nodes1 = read_nodes(b0["log"]) if b0.get("log") and os.path.exists(b0["log"]) else {}
    d0 = (nodes1.get(0) or {}).get("design") or {}
    rec = {"root": rid, "family": fam, "problem": pid, "done": done is not None,
           "stop": (done or {}).get("stop") or stages[-1].get("stop"), "stages": len(stages),
           "phase": ((done or {}).get("root") or {}).get("phase"),
           "mode1": stages[0].get("mode"), "start_value": (stages[0].get("start_value") or {}).get("value"),
           "stage_modes": [s.get("mode") for s in stages], "gains": [bool(s.get("any_gain")) for s in stages],
           "stage_start_values": [(s.get("start_value") or {}).get("value") for s in stages],
           "stage_values": [{str(x["branch"]): (x.get("oracle") or {}).get("value") for x in s["branches"]} for s in stages],
           "winners": [s.get("winner") for s in stages], "W": [], "L": [], "Wb": [], "Lb": [],
           "dec_W": Counter(), "dec_L": Counter(), "dec_W_cross": Counter(), "dec_L_cross": Counter()}
    if fam == "T1pub":
        o = (b0.get("oracle") or {})
        rec["start_value"] = o.get("O_start") if o.get("mode") == "basin" else None
    fin = (done or {}).get("oracle")
    if fin is None:                       # extra roots without DONE: last winner's oracle
        for s in reversed(stages):
            if s.get("winner") is not None:
                fin = next(x["oracle"] for x in s["branches"] if x["branch"] == s["winner"])
                break
    rec["final"] = {k: (fin or {}).get(k) for k in ("mode", "value", "crossed", "c_feas", "calls", "best_node",
                                                      "incumbent_raw", "s_P", "O_start", "raw_gain")}
    for s in stages:
        for x in s["branches"]:
            if not x.get("ok") or not x.get("log") or not os.path.exists(x["log"]):
                continue
            nd = read_nodes(x["log"])
            n0 = int(x["n0"])
            inc0 = x.get("inc0")
            dref = (nd.get(inc0) or {}).get("design") if inc0 is not None else None
            dref = dref or d0
            win = s.get("winner") is not None and x["branch"] == s["winner"]
            for i in sorted(k for k in nd if k >= n0):
                d = nd[i].get("design") or {}
                m = {"stage": s["stage"], "branch": x["branch"], "feas": feas(nd[i]), "call": nd[i]["_call"]}
                if fam == "T3":
                    m["vs_root"], m["vs_stage"] = sig(d, d0), sig(d, dref)
                    for mm in d.get("mat") or []:
                        mats_seen[mm] += 1
                elif fam == "T4" and t4val is not None:
                    m["vs_root"], m["vs_stage"] = t4_parts(d, d0), t4_parts(d, dref)
                (rec["W"] if win else rec["L"]).append(m)
            for dc in x.get("decisions") or []:
                (rec["dec_W"] if win else rec["dec_L"])[dc.get("kind")] += 1
                if s.get("mode") == "crossing":
                    (rec["dec_W_cross"] if win else rec["dec_L_cross"])[dc.get("kind")] += 1
    # end design of the final trajectory
    traj = (done or {}).get("trajectory")
    if not traj:
        for s in reversed(stages):
            if s.get("winner") is not None:
                traj = s["state_after"]
                break
    if traj and os.path.exists(traj):
        nd = read_nodes(traj)
        rec["traj_nodes"] = len(nd)
        fe = [n for n in nd.values() if feas(n)]
        rec["any_feasible_end"] = bool(fe)
        first = min((n for n in fe if not n["_supplied"]), key=lambda n: (n["_call"] or 0, n["id"]), default=None)
        rec["first_feas_call"] = first["_call"] if first else None
        bn = (fin or {}).get("best_node")
        if bn is None and fe:
            mx = False
            bn = min(fe, key=lambda n: float(n["result"]["objective"]))["id"]
        rec["end_node"] = bn
        if fam == "T3":
            de = (nd.get(bn) or {}).get("design") if bn is not None else None
            rec["start_members"] = t3_members(d0)
            if de:
                rec["end_members"] = t3_members(de)
                rec["end_vs_root"] = sig(de, d0)
                lin, k = [], bn
                while k is not None and k in nd and k != 0:
                    lin.append(sig(nd[k].get("design") or {}, d0))
                    k = nd[k].get("parent")
                rec["end_lineage_len"] = len(lin)
            rec["ref_better"] = (qt.get("better") or {}).get(pid)
            rec["ref_ordinary"] = (qt.get("ordinary") or {}).get(pid)
        if fam == "T4" and t4val is not None and bn is not None and nd.get(bn):
            rec["end_vs_root"] = t4_parts(nd[bn].get("design") or {}, d0)
    for k in ("dec_W", "dec_L", "dec_W_cross", "dec_L_cross"):
        rec[k] = dict(rec[k])
    roots.append(rec)

json.dump({"roots": roots, "mats_seen": dict(mats_seen), "roots_dir": ROOTS}, open(OUT, "w"), indent=1)
print("roots", len(roots), Counter(r["family"] for r in roots), "mats", dict(mats_seen))
