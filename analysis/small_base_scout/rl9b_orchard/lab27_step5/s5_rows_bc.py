"""lab27 step 5 rows, groups B and C (coordinator 12-13), from s5_rev2.py's rev2 replay. No solver; stored texts unchanged.

B  rounds 1-4 screened T4 rows = the step-4 screened rows (lines 1..N of step4 rows_s4.jsonl, build_rows_s2.py: both
   27B continuations above every 9B sibling, PARENT path, E1-E5, accept.py, hash). A row is kept only if, in this order:
     0  its problem has a v4.2 record (T4_board_0008 has none) and its continuation replayed without error;
     s  the rev2 replay of its continuation has no structural difference up to its decision (outcome kind / charged /
        call / node / parent / reason, design key, node presence);
     1  the state's screening rule holds on rev2: both 27B continuations' U_rev2 above every 9B sibling's U_rev2 (strict,
        1e-12; U = sum of call_reward over the window, lab27_score.py's own cut and cell);
     2  the row lies on the PARENT path to the rev2 end incumbent of its continuation;
     3  the PARENT design's feasibility and the incumbent id before the decision (the INCUMBENT of the stored prompt) are
        the same on rev2.
   Kept rows: text, prompt_ids, completion_ids, mask unchanged; r_raw, w_r (w(c_abs) r) and margin_U_state set to the rev2
   values, source "lab27_g27_both_path_rev2".
C  rows_r3.jsonl (13,578 teacher rows), line bytes unchanged:
     T3 every row; T2 none; T1 the rows whose circuit (group_id T1/<circuit>_Pin_3) is one of the nine T1pub train circuits;
     T4 a row is kept only if, in this order: 0 v4.2 record; e the episode keep rule of dopt/rows.py holds on the rev2
     results (reaches feasibility, or improves the call-0 incumbent objective); s no structural difference up to the
     decision; 3 parent feasibility and incumbent id before the decision the same on rev2.
Out: rows_B.jsonl, rows_C.jsonl, drops_B.jsonl, drops_C_T4.jsonl, report_bc.json, report_bc.md.

  python3 s5_rows_bc.py --rows-s4 F --n-screened 2182 --cont cont_rev2.jsonl --teacher teacher_rev2.jsonl \
      --rows-r3 rows_r3.jsonl --out DIR
"""
from __future__ import annotations

import argparse
import collections
import json
import os

T1_TRAIN = ("Alfio_RAFFC", "HoiLee_AFFC", "Leung_DFCFC1", "Leung_DFCFC2", "Leung_NMCF", "Leung_NMCNR", "Qu2017_AZC",
            "Ramos_PFC", "Yan_AZ")


def w_call(c):
    return 0.3 + 0.7 * (41 - int(c)) / 40.0


def tok(r):
    return len(r["prompt_ids"]) + len(r["completion_ids"]), len(r["completion_ids"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows-s4", required=True)
    ap.add_argument("--n-screened", type=int, required=True)
    ap.add_argument("--cont", required=True)
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--rows-r3", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rep = {}
    # ---------------- B
    C = {}
    for line in open(a.cont, encoding="utf-8"):
        c = json.loads(line)
        C[(c["round"], c["sid"], c["actor"], c["sample"])] = c
    states = collections.defaultdict(dict)
    for k, c in C.items():
        states[(k[0], k[1])][(k[2], k[3])] = c

    def state_rule(rn, sid, key):
        d = states.get((rn, sid), {})
        g = [d.get(("g27", j)) for j in (0, 1)]
        s = [d.get(("cs3", k)) for k in (0, 1, 2, 3)]
        if any(x is None or x.get("error") or x.get("no_v42") for x in g + s):
            return None, None
        bu = max(x[key] for x in s)
        wins = [x[key] for x in g if x[key] > bu + 1e-12]
        return len(wins) == 2, (max(wins) - bu) if wins else None

    STEPS_B = ["0_no_v42_or_replay_error", "s_structural", "1_screening_rule_rev2", "2_parent_path_rev2",
               "3_parent_feasibility_or_incumbent"]
    dropB = collections.Counter()
    alone = collections.Counter()
    cons = collections.Counter()
    byround = collections.Counter()
    keptB = collections.Counter()
    tokB = [0, 0]
    with open(a.rows_s4, encoding="utf-8") as f, open(os.path.join(a.out, "rows_B.jsonl"), "w", encoding="utf-8",
                                                       newline="\n") as fo, \
            open(os.path.join(a.out, "drops_B.jsonl"), "w", encoding="utf-8", newline="\n") as fd:
        for i, line in enumerate(f):
            if i >= a.n_screened:
                break
            r = json.loads(line)
            rn, sid, j, t = r["lab27_round"], r["sid"], r["sample"], r["j"]
            byround[rn] += 1
            ident = {"round": rn, "sid": sid, "sample": j, "j": t, "problem_id": r["problem_id"]}
            c = C.get((rn, sid, "g27", j))
            x = None if c is None else next((y for y in c.get("replies", []) if y["t"] == t), None)
            if c is None or c.get("error") or c.get("no_v42") or x is None:
                dropB[STEPS_B[0]] += 1
                fd.write(json.dumps({**ident, "removed_by": STEPS_B[0],
                                     "why": None if c is None else (c.get("error") or ("no_v42" if c.get("no_v42") else "decision not in window"))}) + "\n")
                continue
            # consistency of the old replay with the step-4 build (counts only)
            ok_old, _m = state_rule(rn, sid, "U_old")
            cons["old_rule_holds"] += bool(ok_old)
            cons["old_on_path"] += bool(x["on_path_old"])
            cons["old_U_replay_equal"] += abs(c["U_old"] - c["U_old_replay"]) <= 1e-9
            cons["rows"] += 1
            st = any(s["t"] <= t for s in c.get("struct", []))
            ok1, margin = state_rule(rn, sid, "U_rev2")
            ok2 = bool(x["on_path_rev2"])
            ok3 = x["pf_old"] == x["pf_new"] and x["inc_old"] == x["inc_new"]
            alone["1_screening_rule_rev2"] += not ok1
            alone["2_parent_path_rev2"] += not ok2
            alone["3_parent_feasibility_or_incumbent"] += not ok3
            alone["3a_parent_feasibility"] += x["pf_old"] != x["pf_new"]
            alone["3b_incumbent"] += x["inc_old"] != x["inc_new"]
            step = (STEPS_B[1] if st else STEPS_B[2] if not ok1 else STEPS_B[3] if not ok2 else STEPS_B[4] if not ok3
                    else None)
            if step:
                dropB[step] += 1
                fd.write(json.dumps({**ident, "removed_by": step, "pf_old": x["pf_old"], "pf_new": x["pf_new"],
                                     "inc_old": x["inc_old"], "inc_new": x["inc_new"]}) + "\n")
                continue
            r["r_raw"] = x["r_raw"]
            r["w_r"] = x["w_r"]
            r["margin_U_state"] = margin
            r["source"] = "lab27_g27_both_path_rev2"
            fd.write(json.dumps({**ident, "removed_by": "kept"}) + "\n")
            fo.write(json.dumps(r) + "\n")
            keptB[rn] += 1
            tt, ss = tok(r)
            tokB[0] += tt
            tokB[1] += ss
    nB = sum(keptB.values())
    rep["B"] = {"candidates": sum(byround.values()), "candidates_by_round": dict(byround),
                "removed_in_order": {s: dropB[s] for s in STEPS_B}, "failing_each_alone": dict(alone),
                "kept": nB, "kept_by_round": dict(keptB), "tokens": tokB[0], "supervised_tokens": tokB[1],
                "old_replay_consistency": dict(cons)}
    # ---------------- C
    T = {}
    for line in open(a.teacher, encoding="utf-8"):
        e = json.loads(line)
        if "episode_id" in e:
            T[e["episode_id"]] = e
    STEPS_C = ["0_no_v42_or_replay_error", "e_episode_keep_rule_rev2", "s_structural", "3_parent_feasibility_or_incumbent"]
    supply, kept, dropC = collections.Counter(), collections.Counter(), collections.Counter()
    aloneC = collections.Counter()
    t1c = collections.Counter()
    tokC = collections.defaultdict(lambda: [0, 0])
    with open(a.rows_r3, "rb") as f, open(os.path.join(a.out, "rows_C.jsonl"), "wb") as fo, \
            open(os.path.join(a.out, "drops_C_T4.jsonl"), "w", encoding="utf-8", newline="\n") as fd:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            fam = r.get("family_id") or r.get("domain")
            cell = "%s %s" % (fam, r.get("phase"))
            supply[cell] += 1
            keep = False
            if fam == "T3":
                keep = True
            elif fam == "T1":
                circ = r["group_id"].split("/", 1)[1].replace("_Pin_3", "")
                keep = circ in T1_TRAIN
                t1c[(circ, keep)] += 1
            elif fam == "T4":
                e = T.get(r["episode_id"])
                t = r["j"]
                ident = {"episode_id": r["episode_id"], "j": t, "phase": r.get("phase"), "problem_id": r["problem_id"]}
                per = None if e is None else next((y for y in e.get("per", []) if y["t"] == t), None)
                if e is None or e.get("error") or e.get("no_v42") or per is None:
                    step = STEPS_C[0]
                else:
                    oke = bool(e["keep_all_rev2"])
                    st = any(s["t"] <= t for s in e.get("struct", []))
                    ok3 = per["pf_old"] == per["pf_new"] and per["inc_old"] == per["inc_new"]
                    aloneC["e_episode_keep_rule_rev2"] += not oke
                    aloneC["3_parent_feasibility_or_incumbent"] += not ok3
                    aloneC["3a_parent_feasibility"] += per["pf_old"] != per["pf_new"]
                    aloneC["3b_incumbent"] += per["inc_old"] != per["inc_new"]
                    aloneC["old_keep_rule_holds"] += bool(e["keep_all_old"])
                    step = STEPS_C[1] if not oke else STEPS_C[2] if st else STEPS_C[3] if not ok3 else None
                if step:
                    dropC[(step, r.get("phase"))] += 1
                    fd.write(json.dumps({**ident, "removed_by": step}) + "\n")
                else:
                    keep = True
                    fd.write(json.dumps({**ident, "removed_by": "kept"}) + "\n")
            if keep:
                fo.write(line if line.endswith(b"\n") else line + b"\n")
                kept[cell] += 1
                tt, ss = tok(r)
                tokC[fam][0] += tt
                tokC[fam][1] += ss
    rep["C"] = {"supply": dict(supply), "kept": dict(kept),
                "T4_removed_in_order": {"%s|%s" % k: v for k, v in sorted(dropC.items())},
                "T4_failing_each_alone": dict(aloneC),
                "T1_circuits": {"%s %s" % (k[0], "kept" if k[1] else "left"): v for k, v in sorted(t1c.items())},
                "tokens": {k: v[0] for k, v in tokC.items()}, "supervised_tokens": {k: v[1] for k, v in tokC.items()}}
    nC = sum(kept.values())
    rep["BC"] = {"rows": nB + nC, "tokens": tokB[0] + sum(v[0] for v in tokC.values())}
    json.dump(rep, open(os.path.join(a.out, "report_bc.json"), "w"), indent=1)
    fams = lambda d, f: sum(v for k, v in d.items() if k.split()[0] == f)
    L = ["# lab27 step 5 rows, groups B and C (rev2)", "",
         "## B: rounds 1-4 screened T4 rows (step-4 build) on rev2", "",
         "candidates %d (%s)" % (rep["B"]["candidates"], ", ".join("%s %d" % kv for kv in sorted(byround.items()))), "",
         "| removed by (in order) | rows |", "|---|---|"]
    L += ["| %s | %d |" % (s, dropB[s]) for s in STEPS_B]
    L += ["| kept | %d (%s) |" % (nB, ", ".join("%s %d" % kv for kv in sorted(keptB.items()))), "",
          "Failing each condition alone (of the rows past step 0): " + ", ".join("%s %d" % kv for kv in sorted(alone.items())),
          "Old-replay consistency (of %d rows): old rule holds %d, old PARENT path %d, U replay equal %d." % (
              cons["rows"], cons["old_rule_holds"], cons["old_on_path"], cons["old_U_replay_equal"]),
          "B tokens %.2f M (supervised %.2f M)." % (tokB[0] / 1e6, tokB[1] / 1e6), "",
          "## C: rows_r3 mix-in", "", "| family | rows_r3 | kept | tokens |", "|---|---|---|---|"]
    for fam in ("T1", "T2", "T3", "T4"):
        L.append("| %s | %d | %d | %.2f M |" % (fam, fams(supply, fam), fams(kept, fam), tokC[fam][0] / 1e6 if fam in tokC else 0))
    L += ["", "T4 removed (step|phase): " + ", ".join("%s %d" % kv for kv in rep["C"]["T4_removed_in_order"].items()),
          "T4 failing each alone: " + ", ".join("%s %d" % kv for kv in sorted(aloneC.items())),
          "T1 circuits: " + ", ".join("%s %d" % kv for kv in rep["C"]["T1_circuits"].items()), "",
          "B + C: %d rows, %.2f M tokens." % (rep["BC"]["rows"], rep["BC"]["tokens"] / 1e6)]
    open(os.path.join(a.out, "report_bc.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
