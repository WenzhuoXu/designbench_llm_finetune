"""Teacher selection report (coordinator order 12-03 09:50): candidate teachers on the same v4 T2 train
problems (seed 0) as the Flash bulk run and the base model, one table per model.

  python -m dopt.teacher_select report --runs RUNS_DIR --flash FLASH_DIR --base-scores BASE.json
                                       --ids T2_naca_0002,... --out RUNS_DIR/report

RUNS_DIR/<slug>/teacher_<slug>/<pid>__s0.jsonl are the candidates' episodes (cost ledger at
RUNS_DIR/<slug>/cost_ledger.tsv; NO_REASONING when the gate decision had no reasoning text).
FLASH_DIR holds the Flash episodes (teacher_dsv41f/<pid>__s0.jsonl); BASE.json maps problem id to the
base model's {"S_B", "S_20"} (drc j2878 footers).

Per model: finished episodes; S_20 (finished episodes, plus episodes stopped at a cap after at least 20
calls) and S_B (finished episodes); paired differences against base and against Flash on the problems
both have (mean, se = sd / sqrt(n), wins / ties / losses); spend; mean thinking tokens (Qwen tokenizer)
of the executed draw over accepted decisions; over-budget redraws per decision and the share of decisions
with at least one; episodes whose final incumbent (objective at B, or at the stop for a capped episode) is
strictly better than the problem's `better` witness (k / n episodes with a score).

Evaluation-only actors (teacher.py eval_only, 12-03 gpt-6.2-sol) count thinking as the endpoint usage's
reasoning_tokens (their own tokenizer); the report says which count each model uses. --base-eps (optional)
is a flat directory of base episodes (<pid>__*__s0.jsonl) for the base witness count.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
from typing import Dict, List, Optional

from .accept import over_budget_only
from .pilot import ledger_total
from .replay import read_log
from .score import _wit, episode_score


def _episode(path: str) -> Optional[dict]:
    recs = read_log(path)[0]
    h, foot = recs[0], recs[-1]
    if foot.get("type") != "footer":
        return None
    dec = [r for r in recs if r.get("type") == "decision"]
    sc = foot.get("score")
    calls = (foot.get("ledger") or {}).get("calls_used")
    s20 = sc["S_20"] if sc else None
    full = sc
    if sc is None and dec:
        try:
            full = episode_score(recs)
            if full["calls_used"] >= 20:
                s20 = full["S_20"]
            calls = full["calls_used"]
        except Exception:
            full = None
    beat = None
    try:
        p = h["problem"]
        wb, obj = _wit(p["witnesses_private"]["better"]), (full or {}).get("objective_B")
        if obj is not None:
            beat = obj < wb if p["objective"]["direction"] == "min" else obj > wb
    except Exception:
        pass
    think, ob, ob_any, provs, noreason, kinds = [], 0, 0, set(), 0, set()
    for r in dec:
        ds = (r.get("reply") or {}).get("draws") or []
        vs = r.get("verdicts") or []
        k = sum(1 for v in vs[:-1] if over_budget_only(v.get("failures") or []))
        ob += k
        ob_any += k > 0
        provs |= {str(d.get("provider")) for d in ds}
        noreason += not any((d.get("reasoning") or "").strip() for d in ds)
        x = r.get("executed_draw")
        acc = (r.get("reply") or {}).get("acceptance") or {}
        key = "think_usage_tokens" if acc.get("think_count") == "usage.reasoning_tokens" else "think_qwen_tokens"
        kinds.add("usage reasoning_tokens" if key == "think_usage_tokens" else "Qwen")
        if r.get("accepted") and x is not None and x < len(ds) and ds[x].get(key) is not None:
            think.append(ds[x][key])
    return {"problem_id": h["problem_id"], "failed": foot.get("failed"), "calls": calls, "beat_better": beat,
            "think_kinds": kinds,
            "S_B": sc["S_B"] if sc else None, "S_20": s20, "decisions": len(dec), "think": think,
            "ob_redraws": ob, "ob_decisions": ob_any, "providers": provs, "no_reasoning_decisions": noreason}


def _scores(d: str, flat: bool = False) -> Dict[str, dict]:
    out = {}
    for p in sorted(glob.glob(os.path.join(d, "*__s0.jsonl") if flat else os.path.join(d, "*", "*__s0.jsonl"))):
        e = _episode(p)
        if e:
            out[e["problem_id"]] = e
    return out


def _paired(a: Dict[str, Optional[float]], b: Dict[str, Optional[float]]) -> dict:
    ks = sorted(k for k in a if a[k] is not None and b.get(k) is not None)
    d = [a[k] - b[k] for k in ks]
    n = len(d)
    if not n:
        return {"n": 0}
    m = sum(d) / n
    se = math.sqrt(sum((x - m) ** 2 for x in d) / (n - 1)) / math.sqrt(n) if n > 1 else None
    return {"n": n, "mean": m, "se": se, "wins": sum(x > 1e-9 for x in d), "ties": sum(abs(x) <= 1e-9 for x in d),
            "losses": sum(x < -1e-9 for x in d)}


def _beats(eps: Dict[str, dict]) -> dict:
    v = [e["beat_better"] for e in eps.values() if e.get("beat_better") is not None]
    return {"k": sum(bool(x) for x in v), "n": len(v)}


def report(runs: str, flash: str, base_scores: str, ids: List[str], out: str, base_eps: Optional[str] = None):
    base = json.load(open(base_scores, encoding="utf-8"))
    fl = {k: v for k, v in _scores(flash).items() if k in ids}
    be = {k: v for k, v in _scores(base_eps, flat=True).items() if k in ids} if base_eps else {}
    rows = []
    for md in sorted(glob.glob(os.path.join(runs, "*", ""))):
        slug = os.path.basename(md.rstrip("/\\"))
        if slug in ("logs", "report"):
            continue
        eps = {k: v for k, v in _scores(md).items() if k in ids}
        nr = os.path.join(md, "NO_REASONING")
        fin = {k: v for k, v in eps.items() if not v["failed"]}
        dec = sum(v["decisions"] for v in eps.values())
        think = [t for v in eps.values() for t in v["think"]]
        mean = lambda xs: sum(xs) / len(xs) if xs else None
        row = {"model": slug, "episodes": len(eps), "finished": len(fin),
               "stopped": {k: v["failed"] for k, v in eps.items() if v["failed"]},
               "no_reasoning": open(nr, encoding="utf-8").read().strip() if os.path.exists(nr) else None,
               "S_20": mean([v["S_20"] for v in eps.values() if v["S_20"] is not None]),
               "n_S_20": sum(v["S_20"] is not None for v in eps.values()),
               "S_B": mean([v["S_B"] for v in fin.values()]), "n_S_B": len(fin),
               "spend": round(ledger_total(os.path.join(md, "cost_ledger.tsv")), 4),
               "decisions": dec, "think_mean_accepted": mean(think), "n_think": len(think),
               "ob_redraws_per_decision": (sum(v["ob_redraws"] for v in eps.values()) / dec) if dec else None,
               "ob_decision_share": (sum(v["ob_decisions"] for v in eps.values()) / dec) if dec else None,
               "no_reasoning_decisions": sum(v["no_reasoning_decisions"] for v in eps.values()),
               "providers": sorted(set().union(*[v["providers"] for v in eps.values()])) if eps else [],
               "think_count": sorted(set().union(*[v["think_kinds"] for v in eps.values()])) if eps else [],
               "beat_better": _beats(eps)}
        for tag, ref in (("base", {k: base.get(k, {}) for k in ids}), ("flash", {k: fl.get(k, {}) for k in ids})):
            for m in ("S_B", "S_20"):
                row[f"d_{m}_vs_{tag}"] = _paired({k: v[m] for k, v in eps.items()},
                                                 {k: (ref.get(k) or {}).get(m) for k in ids})
        rows.append(row)
    ref = {"flash": {"finished": sum(1 for v in fl.values() if not v["failed"]), "beat_better": _beats(fl),
                     "S_B": _paired({k: v["S_B"] for k, v in fl.items()}, {k: 0.0 for k in fl}).get("mean"),
                     "S_20": _paired({k: v["S_20"] for k, v in fl.items()}, {k: 0.0 for k in fl}).get("mean"),
                     "d_S_B_vs_base": _paired({k: v["S_B"] for k, v in fl.items()},
                                              {k: (base.get(k) or {}).get("S_B") for k in ids}),
                     "d_S_20_vs_base": _paired({k: v["S_20"] for k, v in fl.items()},
                                               {k: (base.get(k) or {}).get("S_20") for k in ids})},
           "base": {"n": sum(1 for k in ids if k in base), "beat_better": _beats(be) if be else None,
                    "S_B": _paired({k: (base.get(k) or {}).get("S_B") for k in ids}, {k: 0.0 for k in ids}).get("mean"),
                    "S_20": _paired({k: (base.get(k) or {}).get("S_20") for k in ids}, {k: 0.0 for k in ids}).get("mean")}}
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "teacher_select.json"), "w", encoding="utf-8") as f:
        json.dump({"ids": ids, "models": rows, "reference": ref}, f, indent=1, default=list)
    f3 = lambda x: "-" if x is None else "%.3f" % x
    bw = lambda b: "-" if not b else "%d / %d" % (b["k"], b["n"])
    pr = lambda p: "-" if not p.get("n") else "%+.3f (se %s, %d/%d/%d, n %d)" % (
        p["mean"], f3(p.get("se")), p["wins"], p["ties"], p["losses"], p["n"])
    L = ["# Teacher selection on %d v4 T2 train problems (seed 0)" % len(ids), "",
         "Reference: base Qwen3.8-27B S_B %s S_20 %s (n %d); Flash S_B %s S_20 %s, Flash - base S_B %s, S_20 %s" % (
             f3(ref["base"]["S_B"]), f3(ref["base"]["S_20"]), ref["base"]["n"], f3(ref["flash"]["S_B"]),
             f3(ref["flash"]["S_20"]), pr(ref["flash"]["d_S_B_vs_base"]), pr(ref["flash"]["d_S_20_vs_base"])), "",
         "Beat the better witness (final incumbent strictly better, k / n episodes): base %s, Flash %s." % (
             bw(ref["base"]["beat_better"]), bw(ref["flash"]["beat_better"])), "",
         "Paired differences: mean (se, wins/ties/losses, n).", "",
         "| model | finished | S_20 (n) | S_B (n) | ΔS_B vs base | ΔS_20 vs base | ΔS_B vs Flash | ΔS_20 vs Flash | "
         "spend $ | think tokens / accepted decision | over-budget redraws / decision (share with ≥1) | providers | "
         "beat better witness |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append("| %s | %d / %d | %s (%d) | %s (%d) | %s | %s | %s | %s | %.2f | %s | %s (%s) | %s | %s |" % (
            r["model"], r["finished"], len(ids), f3(r["S_20"]), r["n_S_20"], f3(r["S_B"]), r["n_S_B"],
            pr(r["d_S_B_vs_base"]), pr(r["d_S_20_vs_base"]), pr(r["d_S_B_vs_flash"]), pr(r["d_S_20_vs_flash"]),
            r["spend"], "-" if r["think_mean_accepted"] is None else "%.0f" % r["think_mean_accepted"],
            f3(r["ob_redraws_per_decision"]), f3(r["ob_decision_share"]), ", ".join(r["providers"]),
            bw(r["beat_better"])))
    for r in rows:
        if r["think_count"] and r["think_count"] != ["Qwen"]:
            L.append("")
            L.append("- %s: think tokens are the endpoint usage's reasoning_tokens (its own tokenizer); "
                     "the budget check uses the same count." % r["model"])
    for r in rows:
        if r["no_reasoning"] or r["stopped"]:
            L.append("")
            if r["no_reasoning"]:
                L.append("- %s: NO REASONING TEXT: %s" % (r["model"], r["no_reasoning"]))
            for k, why in sorted(r["stopped"].items()):
                L.append("- %s %s stopped: %s" % (r["model"], k, str(why)[:160]))
    with open(os.path.join(out, "teacher_select.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


def main(argv=None):
    p = argparse.ArgumentParser(prog="dopt.teacher_select")
    sp = p.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("report")
    r.add_argument("--runs", required=True)
    r.add_argument("--flash", required=True)
    r.add_argument("--base-scores", required=True)
    r.add_argument("--ids", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--base-eps", default=None, help="flat directory of base episodes (witness count)")
    a = p.parse_args(argv)
    report(a.runs, a.flash, a.base_scores, a.ids.split(","), a.out, a.base_eps)


if __name__ == "__main__":
    main()
