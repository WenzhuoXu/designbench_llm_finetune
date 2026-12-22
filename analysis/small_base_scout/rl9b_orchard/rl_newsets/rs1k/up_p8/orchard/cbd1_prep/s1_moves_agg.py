"""Aggregate s1_moves.py outputs (drc + Orchard) for CBD1_S1_MOVES.md. usage: python s1_moves_agg.py OUT.json IN1.json [IN2.json ...]
Classes (vs the stage's start incumbent, MFR1_CAUSE section 1's form, and vs the root's start design):
  member-set = any I (installed set changed), material = -M-, offset = --O, material+offset = -MO, sizing only = ---.
Shares of new-class designs exclude sizing only (as MFR1_CAUSE's .56 / .28 / .12 / .05 did)."""
import json
import math
import sys
from collections import Counter, defaultdict

OUT, INS = sys.argv[1], sys.argv[2:]
roots = []
for p in INS:
    d = json.load(open(p))
    src = "drc" if d["roots_dir"].startswith("/storage") else "orchard"
    for r in d["roots"]:
        r["src"] = src
        roots.append(r)


def cat(s):
    if s is None:
        return None
    if s[0] == "I":
        return "member-set"
    return {"-M-": "material", "--O": "offset", "-MO": "material+offset", "---": "sizing only"}[s]


CATS = ["offset", "material", "material+offset", "member-set", "sizing only"]


def mean_se(v):
    v = [float(x) for x in v if x is not None and math.isfinite(float(x))]
    if not v:
        return None
    m = sum(v) / len(v)
    se = math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1) / len(v)) if len(v) > 1 else None
    return {"mean": round(m, 4), "se": None if se is None else round(se, 4), "n": len(v)}


def end_value(r):
    f = r["final"] or {}
    if f.get("mode") == "basin" and f.get("value") is not None:
        return f["value"]
    ssv = r.get("stage_start_values") or []
    if r["stages"] and ssv and ssv[-1] is not None and r["stage_modes"][-1] == "basin":
        return ssv[-1]
    return None


def outcome(r):
    basin_gain = any(g for g, m in zip(r["gains"], r["stage_modes"]) if m == "basin")
    if r["mode1"] == "crossing":
        if not r.get("any_feasible_end"):
            return "never feasible"
        return "reached feasibility, then improved" if basin_gain else "reached feasibility, no basin gain"
    return "improved" if basin_gain else "no gain"


res = {"n_roots": len(roots), "by_src": dict(Counter(r["src"] for r in roots)), "families": {}}
for fam in ("T3", "T4", "T1pub"):
    R = [r for r in roots if r["family"] == fam]
    F = {"n": len(R), "start_mode": dict(Counter(r["mode1"] for r in R)), "outcome": dict(Counter(outcome(r) for r in R)),
         "stop": dict(Counter(r["stop"] for r in R)), "stages": mean_se([r["stages"] for r in R]),
         "stages_hist": dict(sorted(Counter(r["stages"] for r in R).items()))}
    rows = []
    for r in R:
        ev = end_value(r)
        row = {"root": r["root"], "src": r["src"], "phase": r.get("phase"), "mode1": r["mode1"], "outcome": outcome(r),
               "stop": r["stop"], "stages": r["stages"], "gains": "".join("+" if g else "." for g in r["gains"]),
               "start_value": r.get("start_value"), "end_value": ev, "first_feas_call": r.get("first_feas_call")}
        if fam == "T3":
            row.update(start_members=(r.get("start_members") or {}).get("members"),
                       end_members=(r.get("end_members") or {}).get("members"),
                       start_nonal=(r.get("start_members") or {}).get("non_al_share"),
                       end_nonal=(r.get("end_members") or {}).get("non_al_share"),
                       end_mats=(r.get("end_members") or {}).get("mats"),
                       end_vs_root=r.get("end_vs_root"), ref_better=r.get("ref_better"),
                       ref_ordinary=r.get("ref_ordinary"),
                       end_over_ref=(ev / r["ref_better"]) if ev and r.get("ref_better") else None,
                       start_over_ref=(r["start_value"] / r["ref_better"]) if r.get("start_value") and r.get("ref_better") else None)
            row["W_cats_stage"] = dict(Counter(cat(m["vs_stage"]) for m in r["W"]))
            row["L_cats_stage"] = dict(Counter(cat(m["vs_stage"]) for m in r["L"]))
        if fam == "T4":
            row["end_vs_root"] = r.get("end_vs_root")
            row["refused_W"] = (r["dec_W"].get("refused", 0), sum(r["dec_W"].values()))
            row["refused_L"] = (r["dec_L"].get("refused", 0), sum(r["dec_L"].values()))
        rows.append(row)
    F["rows"] = rows
    if fam == "T3":
        for side in ("W", "L"):
            for ref in ("vs_stage", "vs_root"):
                for feas_only in (False, True):
                    c = Counter(cat(m[ref]) for r in R for m in r[side] if (m["feas"] or not feas_only))
                    tot_new = sum(v for k, v in c.items() if k != "sizing only")
                    F[f"{side}_{ref}{'_feas' if feas_only else ''}"] = {
                        "counts": {k: c.get(k, 0) for k in CATS}, "designs": sum(c.values()),
                        "new_class": tot_new,
                        "share_of_new_class": {k: round(c.get(k, 0) / tot_new, 3) if tot_new else None
                                               for k in CATS if k != "sizing only"},
                        "sizing_only_share": round(c.get("sizing only", 0) / sum(c.values()), 3) if c else None}
            # by stage mode
            for mode in ("crossing", "basin"):
                c = Counter(cat(m["vs_stage"]) for r in R for m in r[side]
                            if r["stage_modes"][m["stage"] - 1] == mode)
                F[f"{side}_vs_stage_{mode}"] = {k: c.get(k, 0) for k in CATS}
        F["roots_winner_any_member_set"] = sum(1 for r in R if any(cat(m["vs_stage"]) == "member-set" for m in r["W"]))
        F["roots_loser_any_member_set"] = sum(1 for r in R if any(cat(m["vs_stage"]) == "member-set" for m in r["L"]))
        F["roots_end_member_set_changed"] = sum(1 for r in R if (r.get("end_vs_root") or "-")[0] == "I")
        F["end_vs_root"] = dict(Counter(cat(r.get("end_vs_root")) for r in R))
        F["members_start"] = mean_se([x["start_members"] for x in rows])
        F["members_end"] = mean_se([x["end_members"] for x in rows])
        F["members_ratio"] = mean_se([x["end_members"] / x["start_members"] for x in rows
                                      if x["end_members"] and x["start_members"]])
        F["nonal_start"] = mean_se([x["start_nonal"] for x in rows])
        F["nonal_end"] = mean_se([x["end_nonal"] for x in rows])
        F["end_over_ref"] = mean_se([x["end_over_ref"] for x in rows])
        F["end_over_ref_sorted"] = sorted(round(x["end_over_ref"], 3) for x in rows if x["end_over_ref"])
        F["start_over_ref"] = mean_se([x["start_over_ref"] for x in rows])
        # winner-stage moves: how many stages each winner moved new-class vs sizing only
    if fam == "T4":
        rep = [r for r in R if r["mode1"] == "crossing"]
        F["repair"] = {"n": len(rep), "crossed": sum(1 for r in rep if r.get("any_feasible_end")),
                       "first_feas_call": sorted(r.get("first_feas_call") for r in rep if r.get("first_feas_call")),
                       "first_feas_call_mean": mean_se([r.get("first_feas_call") for r in rep])}
        for side in ("W", "L"):
            for key in ("dec_", "dec_"):
                pass
            cr = Counter()
            al = Counter()
            for r in rep:
                cr.update(r[f"dec_{side}_cross"])
                al.update(r[f"dec_{side}"])
            F["repair"][f"{side}_crossing_stage_decisions"] = dict(cr)
            F["repair"][f"{side}_crossing_refused_rate"] = round(cr.get("refused", 0) / sum(cr.values()), 3) if cr else None
            F["repair"][f"{side}_all_decisions"] = dict(al)
            F["repair"][f"{side}_all_refused_rate"] = round(al.get("refused", 0) / sum(al.values()), 3) if al else None
        imp = [r for r in R if r["mode1"] == "basin"]
        for side in ("W", "L"):
            c = Counter()
            for r in imp:
                c.update(r[f"dec_{side}"])
            F[f"improve_{side}_decisions"] = dict(c)
        for side in ("W", "L"):
            ms = [m for r in R for m in r[side] if isinstance(m.get("vs_stage"), dict) and "cls" in m["vs_stage"]]
            F[f"{side}_t4_vs_stage"] = {"designs": len(ms), "class_change": sum(m["vs_stage"]["cls"] for m in ms),
                                        "config_change": sum(m["vs_stage"]["config"] for m in ms),
                                        "sheets_change": sum(1 for m in ms if m["vs_stage"]["sheets"] != 0)}
        F["end_vs_root"] = {"class_change": sum(1 for r in R if (r.get("end_vs_root") or {}).get("cls")),
                            "config_change": sum(1 for r in R if (r.get("end_vs_root") or {}).get("config")),
                            "sheets_change": sum(1 for r in R if (r.get("end_vs_root") or {}).get("sheets"))}
        F["basin_gain_rel"] = mean_se([(r["start_value"] - end_value(r)) / r["start_value"] for r in imp
                                       if r.get("start_value") and end_value(r) is not None])
    if fam == "T1pub":
        F["O_end"] = [(x["root"], x["end_value"]) for x in rows]
        dec = Counter()
        for r in R:
            dec.update(r["dec_W"])
        F["W_decisions"] = dict(dec)
    res["families"][fam] = F
json.dump(res, open(OUT, "w"), indent=1, default=str)
for fam, F in res["families"].items():
    print("==", fam, F["n"], F["outcome"], F["stop"], F["stages"])
    for k, v in F.items():
        if k not in ("rows", "n", "outcome", "stop", "stages"):
            print("  ", k, json.dumps(v, default=str)[:700])
