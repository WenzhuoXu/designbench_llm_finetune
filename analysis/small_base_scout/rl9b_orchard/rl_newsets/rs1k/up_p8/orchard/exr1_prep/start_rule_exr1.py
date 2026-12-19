"""exr1: STAGE8_GEMINI.md section 3, the start checkpoint and variant read off stage 98m's stored tables.

Inputs (98m = txr1_eval/tables; arm 'txr1', T4 scorer arm SA, the run's start REF = pkb1g18):
  pair3_txr1_vs_<REF>_<F>.json, pair3_txr1_vs_cs3_<F>.json   F in T1pub T3 T2pub: cells.all.{d, a, b}.{mean, se_problems,
                                                              se_seeds} (d = total raw S_40, a / b = before / after
                                                              both feasible)
  pair_<SA>_<REF>.json, pair_<SA>_cs3.json                    T4 v4.2 finished scorer: {stage, raw}.{mean, se_problems}
                                                              [total, (a), (b)]
  score_<SA>.json, score_cs3.json                             per episode S_stage / S_raw: se over seeds of the T4 totals
                                                              (the standard error of the per-seed means over problems,
                                                              t4d1_prep/start_rule_t4d1.py's definition)
  think_<F>.txt                                               held-out think-budget share of txr1 ('== txr1' block, 'all')
sep_C1(f) = d(f vs cs3) > se_problems and d(f vs cs3) > se_seeds (total S_40).
Writes START_RULE.json (every quantity, condition and the decision), START.env and VARIANT.yaml into OUT_DIR.
The variant line and primary target are configuration the coordinator confirms (12-19 05:45 amendment 1): this script
only proposes them; the stage reads QUOTAS.json written after the confirmation.
usage: python start_rule_exr1.py TABLES OUT_DIR --sa txr1g19 --ref pkb1g18 [--complete 0|1]
"""
import argparse
import json
import math
import os
import re
import statistics

R9 = "/project/community/wxu2/dopt_b1_9b"
MODELS = {"txr1g19": (f"{R9}/merged_txr1g19", f"{R9}/merged_pkb1g18", f"{R9}/txr1_eval/adapter_step19"),
          "pkb1g18": (f"{R9}/merged_pkb1g18", f"{R9}/merged_imp1g17", f"{R9}/pkb1_eval/adapter_step18")}


def _p3(t, ref, fam, part="d"):
    c = json.load(open(os.path.join(t, f"pair3_txr1_vs_{ref}_{fam}.json")))["pairs"]["txr1"]["cells"]["all"][part]
    return {"d": float(c["mean"]), "se_prob": float(c["se_problems"]), "se_seed": float(c["se_seeds"])}


def _t4(t, sa, ref, kind):
    p = json.load(open(os.path.join(t, f"pair_{sa}_{ref}.json")))[kind]
    arm = json.load(open(os.path.join(t, f"score_{sa}.json")))
    rf = json.load(open(os.path.join(t, f"score_{ref}.json")))
    key = "S_stage" if kind == "stage" else "S_raw"
    ra = {(e["problem_id"], int(e["seed"])): float(e[key]) for e in rf}
    by_s = {}
    for e in arm:
        k = (e["problem_id"], int(e["seed"]))
        if k in ra:
            by_s.setdefault(k[1], []).append(float(e[key]) - ra[k])
    ms = [statistics.mean(v) for v in by_s.values()]
    se_s = statistics.stdev(ms) / math.sqrt(len(ms)) if len(ms) >= 2 else float("nan")
    return {"d": float(p["mean"][0]), "se_prob": float(p["se_problems"][0]), "se_seed": se_s,
            "d_b": float(p["mean"][2]), "se_prob_b": float(p["se_problems"][2])}


def _think(t, fam):
    txt = open(os.path.join(t, f"think_{fam}.txt")).read()
    blk = txt.split("== txr1:", 1)[1].split("\n==", 1)[0]
    m = re.search(r"^\s*all\s+decisions\s+\d+\s+\|\s+budget\s+([0-9.]+)", blk, re.M)
    return float(m.group(1))


def sep(x):
    return x["d"] > x["se_prob"] and x["d"] > x["se_seed"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tables")
    ap.add_argument("out")
    ap.add_argument("--sa", default="txr1g19")
    ap.add_argument("--ref", default="pkb1g18")
    ap.add_argument("--complete", type=int, default=1)
    a = ap.parse_args()
    t, q, cond, err = a.tables, {}, {}, []
    try:
        q["T1b_s7"] = _p3(t, a.ref, "T1pub", "b")
        q["T1a_s7"] = _p3(t, a.ref, "T1pub", "a")
        q["T3_s7"] = _p3(t, a.ref, "T3")
        q["T2_s7"] = _p3(t, a.ref, "T2pub")
        q["T4_s7"] = _t4(t, a.sa, a.ref, "stage")
        q["T4stage_cs3"] = _t4(t, a.sa, "cs3", "stage")
        q["T4raw_cs3"] = _t4(t, a.sa, "cs3", "raw")
        q["T3_cs3"] = _p3(t, "cs3", "T3")
        q["T1pub_cs3"] = _p3(t, "cs3", "T1pub")
        q["T2pub_cs3"] = _p3(t, "cs3", "T2pub")
        q["think"] = {f: _think(t, f) for f in ("T1pub", "T2pub", "T3", "T4")}
    except Exception as e:                                  # noqa: BLE001  a missing table = 98m incomplete
        err.append(repr(e)[-300:])
    cond["a_incomplete"] = bool(err) or not a.complete
    if not cond["a_incomplete"]:
        cond["b_T1b_negative"] = q["T1b_s7"]["d"] < 0.0
        cond["c_think_over_15"] = max(q["think"].values()) > 0.15
        cond["d_T4_C1_lost"] = (not sep(q["T4stage_cs3"])) or (not sep(q["T4raw_cs3"]))
    fallback = any(cond.values())
    shifts = []
    if fallback:
        start, var, primary = "pkb1g18", "B", "T1pub (b) raw S_40 vs pkb1g18"
    else:
        start = "txr1g19"
        c1 = {"T1pub": sep(q["T1pub_cs3"]), "T3": sep(q["T3_cs3"])}
        t1_adv = c1["T1pub"] or q["T1b_s7"]["d"] > q["T1b_s7"]["se_prob"]
        if not t1_adv:
            var, primary = "B", "T1pub (b) raw S_40 vs txr1g19"
        elif not c1["T3"]:
            var, primary = "A", "T3 (b) raw S_40 vs txr1g19"
        else:
            var, primary = "C", "T2pub (b) raw S_40 vs txr1g19"
        lead = {"A": "T3|improve", "B": "T1pub|improve", "C": "T2pub|improve"}[var]
        if q["T4_s7"]["d"] < -q["T4_s7"]["se_prob"]:
            shifts += [["T4|improve", 4], [lead, -4]]
        if q["T1a_s7"]["d"] < -q["T1a_s7"]["se_prob"]:
            shifts += [["T1pub|repair", 4], ["T1pub|improve", -4]]
        if var != "C" and q["T2_s7"]["d"] < -q["T2_s7"]["se_prob"]:
            shifts += [["T2pub|improve", 4], ["T3|improve", -4]]
        if var == "C" and q["T3_s7"]["d"] < -q["T3_s7"]["se_prob"]:
            shifts += [["T3|improve", 4], ["T2pub|improve", -4]]
        cond["sep_C1"] = c1
    model, parent, adapter = MODELS[start]
    doc = {"rule": "STAGE8_GEMINI.md section 3", "tables": os.path.abspath(t), "errors": err, "quantities": q,
           "conditions": cond, "start": start, "start_model": model, "variant": var, "shifts": shifts,
           "primary_target": primary, "confirmed": False}
    os.makedirs(a.out, exist_ok=True)
    for name, body in (("START_RULE.json", json.dumps(doc, indent=1, sort_keys=True)),
                       ("START.env", f"START_NAME={start}\nSTART_MODEL={model}\nSTART_PARENT={parent}\n"
                                     f"START_ADAPTER={adapter}\nSTART_REASON=STAGE8_GEMINI.md section 3 on 98m "
                                     f"({'fallback' if fallback else 'accept'})\n"),
                       ("VARIANT.yaml", f"variant: {var}\nprimary_target: \"{primary}\"\nshifts: {json.dumps(shifts)}\n"
                                        f"start: {start}\nconfirmed: false\n")):
        p = os.path.join(a.out, name)
        with open(p + ".tmp", "w") as f:
            f.write(body + ("" if body.endswith("\n") else "\n"))
        os.replace(p + ".tmp", p)
    print(json.dumps({k: doc[k] for k in ("start", "variant", "shifts", "primary_target", "conditions", "errors")}))


if __name__ == "__main__":
    main()
