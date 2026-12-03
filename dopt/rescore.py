"""Re-score existing episodes under another problem revision or q scale (coordinator 12-03, T4 log scale;
no new runs).

  python -m dopt.rescore rev --src v4.1/T4/heldout.jsonl --out v4.1/T4/heldout_rev2.jsonl --q-scale log
      every problem with objective.q_scale set (ids, designs, witnesses unchanged).
  python -m dopt.rescore score --episodes DIR [--episodes DIR ...] [--problems FILE ...] [--scale T4=log]
                               [--pair METHOD_A:METHOD_B] --out OUT_PREFIX
      Each episode's header problem takes the problems file's witnesses_private and objective (same problem
      id) when the id is there; --scale sets objective.q_scale for a family's other problems (train). Every
      episode is scored under both scales (linear, log) from the same trajectory. Writes OUT_PREFIX.json and
      OUT_PREFIX.md: per problem and method the q_B (seed mean) under linear and log, S_B and S_20; per
      method and family S_B and S_20 under both (seeds within a problem, then problems, as score.aggregate);
      --pair: paired per-problem differences of method A minus B under both scales (mean, se, W/T/L, n).
"""

from __future__ import annotations

import argparse
import copy
import glob
import json
import math
import os
from collections import defaultdict
from typing import Dict, List, Optional

from .families import family_of
from .replay import read_log
from .score import aggregate, episode_score

SCALES = ("linear", "log")


def make_rev(src: str, out: str, q_scale: str) -> dict:
    rows = [json.loads(l) for l in open(src, encoding="utf-8") if l.strip()]
    for p in rows:
        p["objective"] = dict(p["objective"], q_scale=q_scale)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out + ".tmp", "w", encoding="utf-8") as f:
        for p in rows:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    os.replace(out + ".tmp", out)
    res = {"problems": len(rows), "q_scale": q_scale, "src": src, "out": out,
           "ids": [p["problem_id"] for p in rows]}
    print(json.dumps(res))
    return res


def _files(dirs: List[str]) -> List[str]:
    out = []
    for d in dirs:
        out += sorted(glob.glob(os.path.join(d, "**", "*.jsonl"), recursive=True)) if os.path.isdir(d) else [d]
    return out


def _paired(a: Dict[str, float], b: Dict[str, float]) -> dict:
    ks = sorted(k for k in a if k in b)
    d = [a[k] - b[k] for k in ks]
    n = len(d)
    if not n:
        return {"n": 0}
    m = sum(d) / n
    se = math.sqrt(sum((x - m) ** 2 for x in d) / (n - 1)) / math.sqrt(n) if n > 1 else None
    return {"n": n, "mean": m, "se": se, "wins": sum(x > 1e-9 for x in d), "ties": sum(abs(x) <= 1e-9 for x in d),
            "losses": sum(x < -1e-9 for x in d), "problems": ks}


def score(episodes: List[str], problems: List[str], scale_fam: Dict[str, str], pairs: List[str], out: str) -> dict:
    prob = {}
    for f in problems:
        for l in open(f, encoding="utf-8"):
            if l.strip():
                p = json.loads(l)
                prob[p["problem_id"]] = p
    rows = {s: [] for s in SCALES}
    per = defaultdict(lambda: {s: {"q_B": [], "S_B": [], "S_20": []} for s in SCALES})
    seen = set()
    for path in _files(episodes):
        if not path.endswith(".jsonl") or path.endswith(".partial"):
            continue
        for recs in read_log(path):
            h, foot = recs[0], recs[-1]
            if foot.get("type") != "footer":
                continue
            key = (h["method"], h["problem_id"], h.get("seed"))
            if key in seen:
                continue
            seen.add(key)
            pid = h["problem_id"]
            fam = family_of(h["problem"]["family"])
            base_p = copy.deepcopy(h["problem"])
            src = "header"
            if pid in prob:
                base_p["witnesses_private"] = prob[pid]["witnesses_private"]
                base_p["objective"] = dict(prob[pid]["objective"])
                src = "file"
            for s in SCALES:
                p = copy.deepcopy(base_p)
                p["objective"]["q_scale"] = s
                r2 = [dict(recs[0], problem=p)] + recs[1:]
                sc = None if foot.get("failed") else episode_score(r2)
                rows[s].append({"method": h["method"], "family": h["family"], "problem_id": pid, "score": sc,
                                "witnesses": p["witnesses_private"]})
                if sc is not None:
                    d = per[(h["method"], fam, pid)][s]
                    d["q_B"].append(sc["q_B"])
                    d["S_B"].append(sc["S_B"])
                    d["S_20"].append(sc["S_20"])
            per[(h["method"], fam, pid)]["witness_source"] = src
            per[(h["method"], fam, pid)]["file_scale"] = base_p["objective"].get("q_scale", "linear") \
                if src == "file" else scale_fam.get(fam, "linear")
    mean = lambda xs: sum(xs) / len(xs) if xs else None
    table = []
    for (m, fam, pid), d in sorted(per.items()):
        r = {"method": m, "family": fam, "problem_id": pid, "seeds": len(d["linear"]["q_B"]),
             "witness_source": d["witness_source"], "scale_of_record": d["file_scale"]}
        for s in SCALES:
            for k in ("q_B", "S_B", "S_20"):
                r[f"{k}_{s}"] = mean(d[s][k])
        table.append(r)
    agg = {s: aggregate(rows[s]) for s in SCALES}
    fam_tab = []
    for s in SCALES:
        for m, v in agg[s].items():
            fam_tab.append({"scale": s, "method": m, "S_B": v.get("S_B"), "S_20": v.get("S_20"),
                            "families": {f: {"S_B": x.get("S_B"), "S_20": x.get("S_20")}
                                         for f, x in (v.get("families") or {}).items()},
                            "n_failed": v.get("n_failed_episodes")})
    paired = []
    for pr in pairs:
        A, B = pr.split(":")
        for s in SCALES:
            for k in ("S_B", "S_20"):
                a = {r["problem_id"]: r[f"{k}_{s}"] for r in table if r["method"] == A and r[f"{k}_{s}"] is not None}
                b = {r["problem_id"]: r[f"{k}_{s}"] for r in table if r["method"] == B and r[f"{k}_{s}"] is not None}
                paired.append({"a": A, "b": B, "scale": s, "metric": k, **_paired(a, b)})
    res = {"problems_files": problems, "scale_by_family": scale_fam, "per_problem": table, "aggregate": fam_tab,
           "paired": paired}
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out + ".json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    f3 = lambda x: "-" if x is None else "%.3f" % x
    L = ["# Re-score: linear vs log q", "",
         "Problems files: %s; q scale of record for other problems: %s" % (", ".join(problems) or "-",
                                                                       json.dumps(scale_fam) or "-"), "",
         "## Per method (S_B / S_20)", "", "| method | S_B linear | S_B log | S_20 linear | S_20 log |", "|---|---|---|---|---|"]
    by_m = defaultdict(dict)
    for r in fam_tab:
        by_m[r["method"]][r["scale"]] = r
    for m in sorted(by_m):
        L.append("| %s | %s | %s | %s | %s |" % (m, f3(by_m[m]["linear"]["S_B"]), f3(by_m[m]["log"]["S_B"]),
                                                 f3(by_m[m]["linear"]["S_20"]), f3(by_m[m]["log"]["S_20"])))
    L += ["", "## Per problem (seed means)", "",
          "| method | problem | seeds | q_B linear | q_B log | S_B linear | S_B log | S_20 linear | S_20 log |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in table:
        L.append("| %s | %s | %d | %s | %s | %s | %s | %s | %s |" % (
            r["method"], r["problem_id"], r["seeds"], f3(r["q_B_linear"]), f3(r["q_B_log"]), f3(r["S_B_linear"]),
            f3(r["S_B_log"]), f3(r["S_20_linear"]), f3(r["S_20_log"])))
    if paired:
        L += ["", "## Paired (A - B, per problem): mean (se, W/T/L, n)", "", "| A - B | scale | metric | difference |",
              "|---|---|---|---|"]
        for p in paired:
            L.append("| %s - %s | %s | %s | %s |" % (
                p["a"], p["b"], p["scale"], p["metric"], "-" if not p["n"] else "%+.3f (se %s, %d/%d/%d, n %d)" % (
                    p["mean"], f3(p.get("se")), p["wins"], p["ties"], p["losses"], p["n"])))
    with open(out + ".md", "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L[:12 + len(by_m)]))
    return res


def main(argv=None):
    p = argparse.ArgumentParser(prog="dopt.rescore")
    sp = p.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("rev")
    r.add_argument("--src", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--q-scale", required=True, choices=SCALES)
    s = sp.add_parser("score")
    s.add_argument("--episodes", action="append", required=True)
    s.add_argument("--problems", action="append", default=[])
    s.add_argument("--scale", action="append", default=[], help="FAMILY=log for problems not in --problems")
    s.add_argument("--pair", action="append", default=[], help="METHOD_A:METHOD_B")
    s.add_argument("--out", required=True)
    a = p.parse_args(argv)
    if a.cmd == "rev":
        make_rev(a.src, a.out, a.q_scale)
    else:
        score(a.episodes, a.problems, dict(x.split("=", 1) for x in a.scale), a.pair, a.out)


if __name__ == "__main__":
    main()
