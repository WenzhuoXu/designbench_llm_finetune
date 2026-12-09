"""cap3 item (4), second half: the reset bank of cap3_anchor.py -> the T3|anchor bank file of impl_cap3's pool.py.

Per qualified T3 train problem (anchor/search/<pid>.json):
  partial resets   every kept reset of bands b0 / b1 / b2 becomes a fresh episode: the native problem record (header of the
                   problem's pool_r3h_9b initial-state log) with design0 := the reset design, design0_key := its key,
                   reading0 := its genuine reading (re-solved here under the bundle python = the harness workers' numerics;
                   it must reproduce the search's feasibility and mass), prior_evals := [] (no history). Nothing else of
                   the record changes, so the prompt is the standard environment prompt with that design at call zero.
  native design0   the problem's own initial state (the record as it is), listed when the search found design0 feasible
                   and heavier than the anchor (and reading0 says feasible).
  resize resets    (--resize, coordinator 12-09 08:45) the kept resets of cap3_resize.py (reverted members re-sized
                   from R_MAX by env.improve's bisection instead of taking design0's radius), built the same way. Every
                   entry carries reset_rule: "revert" (the search's resets, kept as they are), "resize" or "native".
  path designs     (--path-select, coordinator 12-09 after the bank2 report) cap3_path.py's selected retained-best
                   designs of the re-run stage-i paths, reset_rule "path", built the same way; with --only-path only these
                   are built (bank3 = bank2's lines verbatim + these, assembled by run_path.sh).
Each episode is turned into a pool entry by dopt_rl.pool._add_prefixes (the pool build's own code: restore check, the
ContextOverflow fit with k_recent 3 / think 8,000 / answer cap 1,024, k_used, prompt_len) with k = 5 remaining calls; the
entry then gets source "anchor", phase "anchor", stratum T3|anchor|<b0|b1|b2|nat>, native s_P (the pool's), and the reset's
provenance (band, rho, members reverted, anchor and reset mass). Anchors and resets supply no text and no gradient target.

  PYTHONPATH=<harness 55159df>:<impl_cap3> $DOPT_PYTHON build_anchor_bank.py --search anchor/search \
      --pool <pool_r3h_9b>/pool.jsonl --tokenizer <merged_run3> [--resize resize_out] --out bank
  -> bank/anchor_bank.jsonl, bank/episodes/*.jsonl, bank/BANK_REPORT.json
"""

from __future__ import annotations

import argparse
import copy
import glob
import json
import math
import os
import sys
from collections import Counter, defaultdict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--search", required=True)
    ap.add_argument("--pool", required=True)
    ap.add_argument("--episodes", required=True, help="dir of the cs3 train episodes the search read (problem identity check)")
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--resize", default=None, help="cap3_resize.py output dir (rule resize)")
    ap.add_argument("--path-select", default=None, help="cap3_path.py selected.json (rule path)")
    ap.add_argument("--only-path", action="store_true", help="build only the path entries")
    a = ap.parse_args()

    from transformers import AutoTokenizer
    from dopt.context import CLOSE_TEXT, MAX_MODEL_LEN
    from dopt.episode import Episode
    from dopt.families import make_env
    from dopt.families.common import reading
    from dopt.fmt import require_format_v2
    try:                                       # the bundle python (harness workers' numerics) has no torch; the pool
        import torch  # noqa: F401              # build code used here (_add_prefixes) never touches it
    except ImportError:
        import types
        t, u, d = types.ModuleType("torch"), types.ModuleType("torch.utils"), types.ModuleType("torch.utils.data")
        d.Dataset, u.data, t.utils = object, d, u
        sys.modules.update({"torch": t, "torch.utils": u, "torch.utils.data": d})
    import dopt_rl.pool as P
    require_format_v2()

    pool_dir = os.path.dirname(os.path.abspath(a.pool))
    init = {}
    sP = {}
    with open(a.pool, encoding="utf-8") as f:
        for line in f:
            e = json.loads(line)
            if e["family_id"] == "T3":
                sP.setdefault(e["problem_id"], float(e["s_P"]))
                if e["source"] == "initial":
                    init[e["problem_id"]] = e
    os.makedirs(os.path.join(a.out, "episodes"), exist_ok=True)
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    P._W.update(tok=tok, out_dir=a.out, k=a.k, max_len=MAX_MODEL_LEN, cap=1024, think_budget=8000, k_recent=3,
                n_close=len(tok.encode(CLOSE_TEXT, add_special_tokens=False)), s_P=sP)

    entries, rep = [], {"problems": {}, "dropped": Counter()}
    PSEL = json.load(open(a.path_select)) if a.path_select else {}
    for path in sorted(glob.glob(os.path.join(a.search, "*.json"))):
        r = json.load(open(path))
        pid = r["problem_id"]
        if not r.get("qualified"):
            rep["dropped"]["not_qualified"] += 1
            continue
        if pid not in init:
            rep["dropped"]["no_initial_entry_in_pool"] += 1
            continue
        with open(os.path.join(pool_dir, init[pid]["log"]), encoding="utf-8") as f:
            prob = json.loads(f.readline())["problem"]
        with open(os.path.join(a.episodes, r["episode"]), encoding="utf-8") as f:
            prob_s = json.loads(f.readline())["problem"]
        from dopt.env import canonical_json
        if canonical_json(prob) != canonical_json(prob_s):
            rep["dropped"]["problem_record_differs_from_search"] += 1
            continue
        env = make_env("T3")
        env.load(prob)
        A_mass = float(r["anchor_mass"])
        pr = rep["problems"][pid] = Counter()

        def add(problem, band, eid, prov):
            ep = Episode(problem, make_env("T3"), method="cap3_anchor", think_budget=8000,
                         context_cfg={"k_recent": 3}, episode_id=eid)
            out = P._add_prefixes(ep.log_records()[:-1], "anchor", 0, 0)
            if not out:
                pr[f"{band}_no_fit"] += 1
                return
            e = out[0]
            if e["phase"] != "improve" or e["calls"] != 0:
                pr[f"{band}_not_feasible_start"] += 1     # the reset must hold a feasible incumbent at call zero
                return
            e.update({"source": "anchor", "phase": "anchor", "stratum": f"T3|anchor|{band}", "band": band,
                      "anchor_mass": A_mass, **prov})
            entries.append(e)
            pr[f"{band}_entries"] += 1

        for band in ("b0", "b1", "b2"):
            seen = set()
            if a.path_select:
                for c in PSEL.get(pid, {}).get(band, []):
                    d = c["design"]
                    key = env.key(d)
                    if key in seen:
                        continue
                    seen.add(key)
                    res = env.solve(d)
                    ok = bool(res.feasible and res.objective is not None and res.objective > A_mass + 1e-12
                              and math.isclose(float(res.objective), float(c["solve_mass"]), rel_tol=1e-9, abs_tol=1e-9))
                    if not ok:
                        pr[f"{band}_path_resolve_differs"] += 1
                        continue
                    p2 = copy.deepcopy(prob)
                    p2["design0"] = d
                    p2["design0_key"] = key
                    p2["reading0"] = reading(env, res)
                    p2["prior_evals"] = []
                    add(p2, band, f"{pid}__cap3_anchor_{band}_pa_{key[:12]}",
                        {"rho": c["rho"], "k_reverted": c["n_comp"], "members_reverted": c["members"],
                         "reset_mass": float(res.objective), "n_diff": r["n_diff"], "reset_rule": "path",
                         "path": c["path"], "inner_eval": c["at"], "path_src": c["src"],
                         "n_cand_in_band": c["n_cand_in_band"]})
            if a.only_path:
                continue
            for c in r["bank"].get(band, []):
                if not c.get("kept"):
                    continue
                d = c["design"]
                key = env.key(d)
                if key in seen:
                    continue
                seen.add(key)
                res = env.solve(d)
                ok = bool(res.feasible and res.objective is not None and res.objective > A_mass + 1e-12
                          and math.isclose(float(res.objective), float(c["mass"]), rel_tol=1e-9, abs_tol=1e-9))
                if not ok:
                    pr[f"{band}_resolve_differs"] += 1
                    continue
                p2 = copy.deepcopy(prob)
                p2["design0"] = d
                p2["design0_key"] = key
                p2["reading0"] = reading(env, res)
                p2["prior_evals"] = []
                add(p2, band, f"{pid}__cap3_anchor_{band}_{key[:12]}",
                    {"rho": c["rho"], "k_reverted": c["k"], "members_reverted": c["members"],
                     "reset_mass": float(res.objective), "n_diff": r["n_diff"], "reset_rule": "revert"})
            if a.resize:
                import gzip
                for f in sorted(glob.glob(os.path.join(a.resize, "resize", "%s.%s.*.json.gz" % (pid, band)))):
                    with gzip.open(f, "rt") as fh:
                        o = json.load(fh)
                    for c in o["draws"]:
                        if not c.get("kept"):
                            continue
                        d = c["design"]
                        key = env.key(d)
                        if key in seen:
                            pr[f"{band}_resize_same_design"] += 1
                            continue
                        seen.add(key)
                        res = env.solve(d)
                        ok = bool(res.feasible and res.objective is not None and res.objective > A_mass + 1e-12
                                  and math.isclose(float(res.objective), float(c["mass"]), rel_tol=1e-9, abs_tol=1e-9))
                        if not ok:
                            pr[f"{band}_resize_resolve_differs"] += 1
                            continue
                        p2 = copy.deepcopy(prob)
                        p2["design0"] = d
                        p2["design0_key"] = key
                        p2["reading0"] = reading(env, res)
                        p2["prior_evals"] = []
                        add(p2, band, f"{pid}__cap3_anchor_{band}_rs_{key[:12]}",
                            {"rho": c["rho"], "k_reverted": c["k"], "members_reverted": c["members"],
                             "reset_mass": float(res.objective), "n_diff": r["n_diff"], "reset_rule": "resize",
                             "members_removed": c["removed"], "sizing_order": c["order"],
                             "radii_sized": {str(s_["m"]): s_["r"] for s_ in c["sizing"]}, "draw": c["i"] + 1})
        if r.get("native_start") and not a.only_path:
            rd = ((prob.get("reading0") or {}).get("result") or {})
            if rd.get("feasible") and rd.get("objective") is not None and float(rd["objective"]) > A_mass + 1e-12:
                add(prob, "nat", f"{pid}__cap3_anchor_nat",
                    {"rho": None, "k_reverted": r["n_diff"], "members_reverted": None,
                     "reset_mass": float(rd["objective"]), "n_diff": r["n_diff"], "reset_rule": "native"})
            else:
                pr["nat_reading0_not_feasible_heavier"] += 1

    for e in entries:
        e["log"] = os.path.relpath(os.path.join(a.out, e["log"]), a.out) if not os.path.isabs(e["log"]) else e["log"]
    tmp = os.path.join(a.out, "anchor_bank.jsonl.tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        for e in sorted(entries, key=lambda x: (x["stratum"], x["problem_id"], x["prefix_id"])):
            f.write(json.dumps(e) + "\n")
    os.replace(tmp, os.path.join(a.out, "anchor_bank.jsonl"))
    by_band = defaultdict(lambda: {"entries": 0, "problems": set(), "rules": Counter(), "rule_problems": defaultdict(set)})
    for e in entries:
        by_band[e["band"]]["entries"] += 1
        by_band[e["band"]]["problems"].add(e["problem_id"])
        by_band[e["band"]]["rules"][e["reset_rule"]] += 1
        by_band[e["band"]]["rule_problems"][e["reset_rule"]].add(e["problem_id"])
    report = {"by_band": {b: {"entries": v["entries"], "problems": len(v["problems"]), "entries_by_rule": dict(v["rules"]),
                              "problems_by_rule": {k: len(x) for k, x in v["rule_problems"].items()}}
                          for b, v in sorted(by_band.items())},
              "dropped": dict(rep["dropped"]), "problems": {k: dict(v) for k, v in sorted(rep["problems"].items())},
              "prompt_len_max": max((e["prompt_len"] for e in entries), default=None),
              "settings": {"k": a.k, "max_model_len": MAX_MODEL_LEN, "answer_cap": 1024, "think_budget": 8000,
                           "k_recent": 3, "tokenizer": a.tokenizer, "pool": a.pool, "resize": a.resize,
                           "path_select": a.path_select, "only_path": a.only_path}}
    json.dump(report, open(os.path.join(a.out, "BANK_REPORT.json"), "w"), indent=1)
    print(json.dumps(report["by_band"]), "dropped", dict(rep["dropped"]))


if __name__ == "__main__":
    main()
