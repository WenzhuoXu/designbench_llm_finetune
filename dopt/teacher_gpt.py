"""GPT teacher (coordinator order A3, owner 12-03 ~12:15: OpenAI terms risk accepted, GPT outputs may become
training data, small batch first): relabel the A2 evaluation episodes as teacher episodes, and the per-family
report of the GPT teacher episodes.

  python -m dopt.teacher_gpt relabel --src DIR --dst DIR
      copies DIR/*.jsonl with every actor record's kind 'teacher_eval' -> 'teacher' and its 'use' note
      replaced; nothing else in the records changes (replay re-derives the executed draws from the stored
      `acceptance`, which stays).
  python -m dopt.teacher_gpt report --runs RUNS --base-eps BASE_DIR --out OUT
      RUNS/<subset>/teacher_*/*.jsonl are the GPT episodes; BASE_DIR is the flat directory of base-model
      episodes (<pid>__*__s0.jsonl, finished ones count). Per family: episodes, finished, S_20 (finished plus
      cap-stopped with >= 20 calls) and S_B (finished); paired differences against base on the problems where
      base has finished (mean, se, wins/ties/losses, n); visible words per decision (the rationale before the
      ACTION line of the executed draw); BUNDLE share among executed actions; decisions accepted at their first
      draw; spend (sum of the replies' list-price cost).
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
from collections import defaultdict
from typing import Dict, List, Optional

from .families import family_of
from .parse import parse_answer
from .replay import read_log
from .score import episode_score

USE_NOTE = "teacher data (owner 2026-12-03 ~12:15, coordinator order A3; first run as evaluation A2)"


def relabel(src: str, dst: str) -> dict:
    os.makedirs(dst, exist_ok=True)
    n, changed = 0, 0
    for p in sorted(glob.glob(os.path.join(src, "*.jsonl"))):
        out = []
        for line in open(p, encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            a = r.get("actor")
            if isinstance(a, dict) and a.get("kind") == "teacher_eval":
                a["kind"] = "teacher"
                if "use" in a:
                    a["use"] = USE_NOTE
                changed += 1
            out.append(json.dumps(r, ensure_ascii=False))
        tmp = os.path.join(dst, os.path.basename(p) + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            f.write("\n".join(out) + "\n")
        os.replace(tmp, os.path.join(dst, os.path.basename(p)))
        n += 1
    res = {"episodes": n, "actor_records_relabelled": changed, "dst": dst}
    print(json.dumps(res))
    return res


def _episode(path: str) -> Optional[dict]:
    recs = read_log(path)[0]
    h, foot = recs[0], recs[-1]
    if foot.get("type") != "footer":
        return None
    dec = [r for r in recs if r.get("type") == "decision"]
    sc = foot.get("score")
    s20, sb = (sc["S_20"], sc["S_B"]) if sc else (None, None)
    if sc is None and dec:
        try:
            full = episode_score(recs)
            if full["calls_used"] >= 20:
                s20 = full["S_20"]
        except Exception:
            pass
    words, bundles, actions, first_ok, cost = [], 0, 0, 0, 0.0
    for r in dec:
        rep = r.get("reply") or {}
        ds = rep.get("draws") or []
        x = r.get("executed_draw")
        cost += float(rep.get("cost") or 0.0)
        first_ok += bool(r.get("accepted")) and x == 0
        if x is None or x >= len(ds):
            continue
        pa = parse_answer(ds[x].get("content") or "")
        if pa["rationale"]:
            words.append(len(pa["rationale"].split()))
        if pa["action_text"]:
            actions += 1
            bundles += pa["action_text"].strip().upper().startswith("BUNDLE")
    return {"problem_id": h["problem_id"], "family": family_of(h["problem"]["family"]),
            "start": h["problem"].get("start"), "failed": foot.get("failed"), "S_20": s20, "S_B": sb,
            "decisions": len(dec), "words": words, "bundles": bundles, "actions": actions,
            "first_draw_accepted": first_ok, "cost": cost}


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


def report(runs: str, base_eps: str, out: str) -> dict:
    eps = [e for p in sorted(glob.glob(os.path.join(runs, "*", "teacher_*", "*__s0.jsonl"))) for e in [_episode(p)] if e]
    base = {}
    for p in sorted(glob.glob(os.path.join(base_eps, "*__s0.jsonl"))):
        recs = read_log(p)[0]
        foot = recs[-1]
        if foot.get("type") == "footer" and not foot.get("failed") and foot.get("score"):
            base[recs[0]["problem_id"]] = foot["score"]
    by = defaultdict(list)
    for e in eps:
        by[e["family"]].append(e)
    mean = lambda xs: sum(xs) / len(xs) if xs else None
    rows = []
    for f in sorted(by):
        es = by[f]
        fin = [e for e in es if not e["failed"]]
        dec = sum(e["decisions"] for e in es)
        words = [w for e in es for w in e["words"]]
        acts = sum(e["actions"] for e in es)
        row = {"family": f, "episodes": len(es), "finished": len(fin),
               "starts": {k: sum(1 for e in es if e["start"] == k) for k in ("repair", "headroom")},
               "S_20": mean([e["S_20"] for e in es if e["S_20"] is not None]),
               "n_S_20": sum(e["S_20"] is not None for e in es),
               "S_B": mean([e["S_B"] for e in fin]), "n_S_B": len(fin),
               "decisions": dec, "words_mean": mean(words),
               "words_median": sorted(words)[len(words) // 2] if words else None,
               "bundle_share": (sum(e["bundles"] for e in es) / acts) if acts else None,
               "first_draw_accepted": (sum(e["first_draw_accepted"] for e in es) / dec) if dec else None,
               "spend": round(sum(e["cost"] for e in es), 4),
               "stopped": {e["problem_id"]: e["failed"] for e in es if e["failed"]}}
        for m in ("S_B", "S_20"):
            row[f"d_{m}_vs_base"] = _paired({e["problem_id"]: e[m] for e in es},
                                            {e["problem_id"]: (base.get(e["problem_id"]) or {}).get(m) for e in es})
        row["base_finished_on_same"] = sum(1 for e in es if e["problem_id"] in base)
        rows.append(row)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "teacher_gpt.json"), "w", encoding="utf-8") as fh:
        json.dump({"families": rows, "episodes": eps}, fh, indent=1, default=list)
    f3 = lambda x: "-" if x is None else "%.3f" % x
    pr = lambda p: "-" if not p.get("n") else "%+.3f (se %s, %d/%d/%d, n %d)" % (
        p["mean"], f3(p.get("se")), p["wins"], p["ties"], p["losses"], p["n"])
    L = ["# GPT teacher (gpt-6.2-sol) episodes per family", "",
         "Paired differences against base on problems where base has finished: mean (se, wins/ties/losses, n).", "",
         "| family | episodes (repair/headroom) | finished | S_20 (n) | S_B (n) | ΔS_B vs base | ΔS_20 vs base | "
         "visible words / decision (mean, median) | BUNDLE share | accepted at first draw | spend $ |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append("| %s | %d (%d/%d) | %d | %s (%d) | %s (%d) | %s | %s | %s, %s | %s | %s | %.2f |" % (
            r["family"], r["episodes"], r["starts"]["repair"], r["starts"]["headroom"], r["finished"],
            f3(r["S_20"]), r["n_S_20"], f3(r["S_B"]), r["n_S_B"], pr(r["d_S_B_vs_base"]), pr(r["d_S_20_vs_base"]),
            "-" if r["words_mean"] is None else "%.0f" % r["words_mean"],
            "-" if r["words_median"] is None else "%d" % r["words_median"],
            f3(r["bundle_share"]), f3(r["first_draw_accepted"]), r["spend"]))
    for r in rows:
        for k, why in sorted(r["stopped"].items()):
            L.append("")
            L.append("- %s %s stopped: %s" % (r["family"], k, str(why)[:160]))
    with open(os.path.join(out, "teacher_gpt.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))
    return {"families": rows}


def main(argv=None):
    p = argparse.ArgumentParser(prog="dopt.teacher_gpt")
    sp = p.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("relabel")
    r.add_argument("--src", required=True)
    r.add_argument("--dst", required=True)
    q = sp.add_parser("report")
    q.add_argument("--runs", required=True)
    q.add_argument("--base-eps", required=True)
    q.add_argument("--out", required=True)
    a = p.parse_args(argv)
    if a.cmd == "relabel":
        relabel(a.src, a.dst)
    else:
        report(a.runs, a.base_eps, a.out)


if __name__ == "__main__":
    main()
