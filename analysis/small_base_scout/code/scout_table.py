"""Small-base scout: per-episode metrics and paired tables from harness episode logs.

python scout_table.py --arm flash=DIR1[,DIR2..] --arm qwen35_9b=DIR --arm ... --ids IDS_FILE|- --out OUT_PREFIX

Per episode (from the log itself):
  S_20, S_B, q_B, feasible_B, objective_B, first_feasible_call (footer score);
  format errors = decisions whose outcome is 'malformed' or 'unfinished' (no valid ACTION/PARENT);
  refused = outcome 'refused' (a parsed action the env refused: out of range, unknown verb, bad parent);
  thinking tokens per decision and forced-close rate (student actor: reply.think_tokens / think_end;
  teacher: executed draw's think_qwen_tokens, forced close not applicable), im_end rate (the student
  ended the turn inside thinking), max prompt tokens.
Paired: Flash - arm on the problems both finished, mean and se, wins/ties/losses.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
from collections import defaultdict


def load(path):
    recs = [json.loads(l) for l in open(path) if l.strip()]
    h, foot = recs[0], recs[-1]
    if foot.get("type") != "footer" or foot.get("failed") or not foot.get("score"):
        return None
    sc = foot["score"]
    ds = [r for r in recs if r.get("type") == "decision"]
    kinds = defaultdict(int)
    think, forced, imend, plen = [], 0, 0, 0
    for d in ds:
        kinds[d["outcome"]["kind"]] += 1
        rep = d.get("reply") or {}
        plen = max(plen, (d.get("context") or {}).get("prompt_len") or 0)
        if "think_tokens" in rep:
            think.append(rep["think_tokens"])
            forced += bool(rep.get("forced_close"))
            imend += rep.get("think_end") == "im_end"
        elif rep.get("draws") is not None and d.get("executed_draw") is not None:
            dr = rep["draws"][d["executed_draw"]]
            if dr.get("think_qwen_tokens") is not None:
                think.append(dr["think_qwen_tokens"])
    n = max(1, len(ds))
    return {
        "problem_id": h["problem_id"], "family": h["family"], "method": h["method"],
        "start": h["problem"].get("start"), "direction": h["problem"]["objective"]["direction"],
        "S_20": sc["S_20"], "S_B": sc["S_B"], "q_B": sc["q_B"], "feasible_B": sc["feasible_B"],
        "objective_B": sc.get("objective_B"), "units": sc.get("objective_units"),
        "first_feasible_call": sc.get("first_feasible_call"),
        "decisions": len(ds), "format_errors": kinds["malformed"] + kinds["unfinished"],
        "refused": kinds["refused"], "kinds": dict(kinds),
        "think_mean": sum(think) / len(think) if think else None,
        "forced_close_rate": forced / n if think and "think_tokens" in (ds[0].get("reply") or {}) else None,
        "im_end_rate": imend / n, "max_prompt_tokens": plen,
    }


def arm_rows(dirs):
    out = {}
    for d in dirs.split(","):
        for p in sorted(glob.glob(os.path.join(d, "*__s0.jsonl"))):
            r = load(p)
            if r:
                out[r["problem_id"]] = r
    return out


def mse(xs):
    n = len(xs)
    if n == 0:
        return None, None
    m = sum(xs) / n
    se = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1) / n) if n > 1 else None
    return m, se


def wtl(xs, eps=1e-9):
    return sum(x > eps for x in xs), sum(abs(x) <= eps for x in xs), sum(x < -eps for x in xs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", action="append", required=True, help="name=dir[,dir]")
    ap.add_argument("--ref", default="flash")
    ap.add_argument("--ids", default=None, help="file of problem ids (one per line); default: all")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    arms = {}
    for s in a.arm:
        k, v = s.split("=", 1)
        arms[k] = arm_rows(v)
    ids = [l.strip() for l in open(a.ids)] if a.ids else sorted(set().union(*[set(r) for r in arms.values()]))
    ids = [i for i in ids if i]
    per = {k: {i: rows[i] for i in ids if i in rows} for k, rows in arms.items()}
    summary = {}
    for k, rows in per.items():
        by_f = defaultdict(list)
        for r in rows.values():
            by_f[r["family"]].append(r)
        fam = {}
        for f, rs in sorted(by_f.items()):
            th = [r["think_mean"] for r in rs if r["think_mean"] is not None]
            fc = [r["forced_close_rate"] for r in rs if r["forced_close_rate"] is not None]
            dec = sum(r["decisions"] for r in rs)
            fam[f] = {"episodes": len(rs), "S_20": mse([r["S_20"] for r in rs])[0], "S_B": mse([r["S_B"] for r in rs])[0],
                      "feasible_B": sum(r["feasible_B"] for r in rs) / len(rs),
                      "format_error_rate": sum(r["format_errors"] for r in rs) / max(1, dec),
                      "refused_rate": sum(r["refused"] for r in rs) / max(1, dec),
                      "think_mean": sum(th) / len(th) if th else None,
                      "forced_close_rate": sum(fc) / len(fc) if fc else None,
                      "im_end_rate": sum(r["im_end_rate"] for r in rs) / len(rs),
                      "max_prompt_tokens": max(r["max_prompt_tokens"] for r in rs)}
        summary[k] = fam
    paired = {}
    ref = per.get(a.ref, {})
    for k, rows in per.items():
        if k == a.ref:
            continue
        by_f = defaultdict(lambda: defaultdict(list))
        for i, r in rows.items():
            if i not in ref:
                continue
            f, t = r["family"], ref[i]
            by_f[f]["dS_B"].append(t["S_B"] - r["S_B"])
            by_f[f]["dS_20"].append(t["S_20"] - r["S_20"])
            if t["objective_B"] and r["objective_B"] and t["feasible_B"] and r["feasible_B"] and t["objective_B"] > 0 and r["objective_B"] > 0:
                lr = math.log(r["objective_B"] / t["objective_B"])      # > 0 = the arm is worse than the reference
                by_f[f]["log_obj_ratio_arm_worse"].append(lr if r["direction"] == "min" else -lr)
        paired[k] = {f: {m: {"mean": mse(v)[0], "se": mse(v)[1], "w/t/l": wtl(v), "n": len(v)} for m, v in d.items()}
                     for f, d in sorted(by_f.items())}
    json.dump({"episodes": per, "summary": summary, "paired_vs_" + a.ref: paired}, open(a.out + ".json", "w"), indent=1)
    # markdown: per-problem table
    names = list(per)
    L = ["| problem | family | start | " + " | ".join(f"{n} S_20 / S_B / obj_B" for n in names) + " |",
         "|---|---|---|" + "---|" * len(names)]
    for i in ids:
        r0 = next((per[n][i] for n in names if i in per[n]), None)
        if r0 is None:
            continue
        cells = []
        for n in names:
            r = per[n].get(i)
            cells.append("-" if r is None else f"{r['S_20']:.3f} / {r['S_B']:.3f} / {r['objective_B']:.4g}{'' if r['feasible_B'] else ' (infeas)'}"
                         if r["objective_B"] is not None else f"{r['S_20']:.3f} / {r['S_B']:.3f} / -")
        L.append(f"| {i} | {r0['family']} | {r0['start'] or '-'} | " + " | ".join(cells) + " |")
    open(a.out + ".md", "w").write("\n".join(L) + "\n")
    print(json.dumps({"summary": summary, "paired": paired}, indent=1, default=str))


if __name__ == "__main__":
    main()
