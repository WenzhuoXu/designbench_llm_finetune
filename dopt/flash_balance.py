"""Balance of the Flash teacher episodes (owner order 12-04 10:05, 9B teacher data).

Reads the v4 Flash episodes (teacher_dsv41f, one per train problem) and counts, per family, the cells a new
teacher set could fill: start kind, phase (repair before any feasible design is held, else improve), call depth,
action verb, refusals, rows per train problem, rows over 65,536 tokens (9B tokenizer), and cost and wall time per
episode and per decision. Row eligibility is the rows.py rule (episode keep rule + eligible decision), uncapped,
without replay (all 200 episodes replay-verified 12-03).

  python -m dopt.flash_balance analyze --runs R --families V4 --tokenizer TOK --out PREFIX [--workers 8]
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import statistics
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List

from .families import family_of
from .replay import read_log
from .rows import episode_rows

FAMS = ("T1", "T2", "T3", "T4")
_TOK = {}


def _tok(path):
    if path not in _TOK:
        from transformers import AutoTokenizer
        _TOK[path] = AutoTokenizer.from_pretrained(path)
    return _TOK[path]


def verbs_of(outcome: dict) -> List[str]:
    a = outcome.get("action")
    if isinstance(a, dict) and "bundle" in a:
        return ["BUNDLE"] + [str(x[0]) for x in a["bundle"]]
    if isinstance(a, (list, tuple)) and a:
        return [str(a[0])]
    if isinstance(a, dict) and a.get("verb"):
        return [str(a["verb"])]
    m = re.match(r"\s*([A-Z_][A-Z0-9_]*)", outcome.get("action_text") or "")
    return [m.group(1)] if m else ["?"]


def one_episode(job) -> dict:
    path, tokp = job
    recs = read_log(path)[0]
    h, foot = recs[0], recs[-1]
    p = h["problem"]
    decs = [r for r in recs if r["type"] == "decision"]
    tok = _tok(tokp)
    er = episode_rows(recs, tok, None, None, replay=False)
    rows = [{"j": r["j"], "phase": r["phase"], "n": len(r["prompt_ids"]) + len(r["completion_ids"]),
             "kept_by": r["kept_by"]} for r in er["rows"]]
    rowset = {r["j"] for r in rows}
    phase = {r["j"]: r["phase"] for r in er["rows"]}
    # phase for every decision (rows.py walk)
    d = p["objective"]["direction"]
    inc, best = None, None
    for r in recs:
        if r["type"] == "supplied":
            res = r["node"]["result"]
            if res["feasible"] and res["objective"] is not None and (inc is None or (res["objective"] < inc if d == "min" else res["objective"] > inc)):
                inc = res["objective"]
    held = inc is not None
    out_decs, first_feas = [], None
    for r in decs:
        ph = "improve" if held else "repair"
        o = r["outcome"]
        cost = float((r.get("reply") or {}).get("cost") or 0.0)
        node = r.get("node")
        if node is not None:
            res = node["result"]
            if res["feasible"] and res["objective"] is not None and (inc is None or (res["objective"] < inc if d == "min" else res["objective"] > inc)):
                inc = res["objective"]
                if not held:
                    first_feas = o["call"]
                held = True
        out_decs.append({"t": r["t"], "call": o["call"], "kind": o["kind"], "verbs": verbs_of(o),
                         "reason": (o.get("reason") or "")[:160] if o["kind"] == "refused" else None,
                         "eligible": bool(r.get("eligible")), "row": r["t"] in rowset, "phase": ph,
                         "cost": cost, "wall_s": r.get("wall_s"),
                         "prompt_n": (r.get("context") or {}).get("n_tokens")})
    return {"path": path, "episode_id": h["episode_id"], "problem_id": p["problem_id"], "family": p["family"],
            "start": p.get("start"), "group_id": p.get("group_id"), "failed": foot.get("failed"),
            "S_B": (foot.get("score") or {}).get("S_B"), "decisions": out_decs, "rows": rows,
            "skipped": er["skipped"], "first_feasible_call": first_feas, "start_feasible": h is not None and
            any(r["type"] == "supplied" and r["node"]["result"]["feasible"] for r in recs),
            "wall_total_s": decs[-1].get("wall_s") if decs else None}


def supply(a):
    """Row supply (rows.py rule, uncapped, 9B tokenizer lengths) of every episode under --episodes/<method>/,
    per family: by phase, by start, rows over 65,536 tokens; optionally beside a base set's balance json."""
    jobs = [(p, a.tokenizer) for p in sorted(glob.glob(os.path.join(a.episodes, "*", "*.jsonl")))]
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(one_episode, jobs, chunksize=2))
    out = {}
    for f in FAMS:
        rows = [r | {"start": e["start"]} for e in res if family_of(e["family"]) == f for r in e["rows"]]
        out[f] = {"episodes": sum(1 for e in res if family_of(e["family"]) == f),
                  "rows": len(rows), "rows_by_phase": dict(Counter(r["phase"] for r in rows)),
                  "rows_by_start": dict(Counter(r["start"] for r in rows)),
                  "rows_over_65536": sum(r["n"] > 65536 for r in rows),
                  "skipped": sum(1 for e in res if family_of(e["family"]) == f and e["skipped"])}
    if a.base and os.path.exists(a.base):
        b = json.load(open(a.base))
        for f in FAMS:
            out[f]["base_200"] = {"rows": b[f]["rows_supply"], "rows_by_phase": b[f]["rows_by_phase"],
                                  "rows_by_start": b[f]["rows_by_start"], "rows_over_65536": b[f]["rows_over_65536"]}
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps(out))


def _q(xs, p):
    xs = sorted(x for x in xs if x is not None)
    return None if not xs else xs[min(len(xs) - 1, int(round(p * (len(xs) - 1))))]


def analyze(a):
    eps_by_f: Dict[str, List[dict]] = {}
    held_groups, train_ok = {}, {}
    for f in FAMS:
        tr = [json.loads(l) for l in open(os.path.join(a.families, f, "train.jsonl")) if l.strip()]
        he = [json.loads(l) for l in open(os.path.join(a.families, f, "heldout.jsonl")) if l.strip()]
        hg = {p.get("group_id") for p in he if p.get("group_id") is not None}
        held_groups[f] = hg
        train_ok[f] = {p["problem_id"]: {"start": p.get("start"), "group_id": p.get("group_id"),
                                         "row_source": p.get("group_id") not in hg} for p in tr}
    jobs = []
    for f in FAMS:
        d = os.path.join(a.runs, f"teacher_{f}", "teacher_dsv41f")
        jobs += [(os.path.join(d, x), a.tokenizer) for x in sorted(os.listdir(d)) if x.endswith(".jsonl")]
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(one_episode, jobs, chunksize=2))
    for e in res:
        eps_by_f.setdefault(family_of(e["family"]), []).append(e)
    rep = {}
    for f in FAMS:
        es = eps_by_f.get(f, [])
        tok_ok = train_ok[f]
        dec = [d | {"start": e["start"], "pid": e["problem_id"]} for e in es for d in e["decisions"]]
        rows = [r | {"start": e["start"], "pid": e["problem_id"]} for e in es for r in e["rows"]
                if tok_ok.get(e["problem_id"], {}).get("row_source", True)]
        cell = {}
        cell["train_problems"] = len(tok_ok)
        cell["train_problems_row_source"] = sum(v["row_source"] for v in tok_ok.values())
        cell["train_problems_by_start"] = dict(Counter(v["start"] for v in tok_ok.values()))
        cell["row_source_by_start"] = dict(Counter(v["start"] for v in tok_ok.values() if v["row_source"]))
        cell["groups_train"] = len({v["group_id"] for v in tok_ok.values()})
        cell["groups_row_source"] = len({v["group_id"] for v in tok_ok.values() if v["row_source"]})
        cell["episodes"] = len(es)
        cell["episodes_failed"] = sum(1 for e in es if e["failed"])
        cell["decisions"] = len(dec)
        cell["decision_kinds"] = dict(Counter(d["kind"] for d in dec))
        cell["refused_share"] = round(sum(d["kind"] == "refused" for d in dec) / max(1, len(dec)), 4)
        cell["refused_reasons_top"] = Counter(re.sub(r"[-+]?\d[\d.e-]*", "#", d["reason"] or "")[:90]
                                              for d in dec if d["kind"] == "refused").most_common(8)
        cell["rows_supply"] = len(rows)
        cell["rows_by_phase"] = dict(Counter(r["phase"] for r in rows))
        cell["rows_by_start"] = dict(Counter(r["start"] for r in rows))
        cell["rows_by_start_phase"] = dict(Counter(f"{r['start']}/{r['phase']}" for r in rows))
        cell["rows_by_j5"] = dict(sorted(Counter(r["j"] // 5 * 5 for r in rows).items()))
        cell["rows_repair_by_j5"] = dict(sorted(Counter(r["j"] // 5 * 5 for r in rows if r["phase"] == "repair").items()))
        cell["rows_over_65536"] = sum(r["n"] > 65536 for r in rows)
        cell["rows_over_65536_by_j5"] = dict(sorted(Counter(r["j"] // 5 * 5 for r in rows if r["n"] > 65536).items()))
        cell["row_tokens"] = {"p50": _q([r["n"] for r in rows], .5), "p90": _q([r["n"] for r in rows], .9),
                              "max": max((r["n"] for r in rows), default=None)}
        per_p = Counter(r["pid"] for r in rows)
        src = [pid for pid, v in tok_ok.items() if v["row_source"]]
        cnt = sorted(per_p.get(pid, 0) for pid in src)
        cell["rows_per_problem"] = {"min": cnt[0] if cnt else None, "p50": _q(cnt, .5), "max": cnt[-1] if cnt else None,
                                    "zero": sum(c == 0 for c in cnt), "under10": sum(c < 10 for c in cnt)}
        rp = sorted(sum(1 for r in rows if r["pid"] == pid and r["phase"] == "repair") for pid in src
                    if tok_ok[pid]["start"] == "repair")
        cell["repair_rows_per_repair_problem"] = {"n": len(rp), "p50": _q(rp, .5), "max": rp[-1] if rp else None,
                                                  "zero": sum(c == 0 for c in rp)}
        rs = [e for e in es if e["start"] == "repair"]
        cell["repair_episodes"] = len(rs)
        cell["repair_reached_feasible"] = sum(1 for e in rs if e["first_feasible_call"] is not None)
        cell["repair_first_feasible_call"] = {"p50": _q([e["first_feasible_call"] for e in rs], .5),
                                              "max": max((e["first_feasible_call"] or 0 for e in rs), default=None)}
        vb = Counter(v for d in dec for v in d["verbs"][:1])
        vb_row = Counter(v for d in dec if d["row"] for v in d["verbs"][:1])
        inner = Counter(v for d in dec for v in d["verbs"][1:])
        vref = Counter(v for d in dec if d["kind"] == "refused" for v in d["verbs"][:1])
        cell["verbs"] = {v: {"decisions": n, "rows": vb_row.get(v, 0), "refused": vref.get(v, 0)}
                         for v, n in vb.most_common()}
        cell["bundle_inner_verbs"] = dict(inner.most_common())
        ce = [sum(d["cost"] for d in e["decisions"]) for e in es]
        cell["cost_episode"] = {"sum": round(sum(ce), 4), "mean": round(statistics.mean(ce), 4) if ce else None,
                                "p50": _q(ce, .5), "max": max(ce, default=None)}
        for s in ("repair", "headroom"):
            cs = [sum(d["cost"] for d in e["decisions"]) for e in es if e["start"] == s]
            cell[f"cost_episode_{s}"] = round(statistics.mean(cs), 4) if cs else None
        cj = defaultdict(list)
        for d in dec:
            cj[d["t"] // 10 * 10].append(d["cost"])
        cell["cost_per_decision_by_j10"] = {k: round(statistics.mean(v), 5) for k, v in sorted(cj.items())}
        cell["cost_per_row"] = round(sum(ce) / max(1, len(rows)), 5)
        w = [e["wall_total_s"] for e in es if e["wall_total_s"]]
        cell["wall_episode_h"] = {"p50": round(_q(w, .5) / 3600, 2) if w else None,
                                  "max": round(max(w) / 3600, 2) if w else None}
        rep[f] = cell
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(rep, open(a.out + ".json", "w"), indent=1, default=str)
    # per problem table (for the generation mix)
    with open(a.out + "_problems.tsv", "w") as fh:
        fh.write("family\tproblem_id\tstart\tgroup_id\trow_source\trows\trows_repair\tdecisions\trefused\tcost\t"
                 "first_feasible_call\tS_B\n")
        for f in FAMS:
            for e in sorted(eps_by_f.get(f, []), key=lambda e: e["problem_id"]):
                rs = e["rows"]
                fh.write("\t".join(str(x) for x in (
                    f, e["problem_id"], e["start"], e["group_id"], train_ok[f].get(e["problem_id"], {}).get("row_source"),
                    len(rs), sum(r["phase"] == "repair" for r in rs), len(e["decisions"]),
                    sum(d["kind"] == "refused" for d in e["decisions"]),
                    round(sum(d["cost"] for d in e["decisions"]), 4), e["first_feasible_call"],
                    None if e["S_B"] is None else round(e["S_B"], 4))) + "\n")
    print(json.dumps({f: {k: rep[f][k] for k in ("episodes", "rows_supply", "rows_by_phase", "rows_over_65536",
                                                 "cost_episode", "refused_share")} for f in rep}, default=str))


# ── the 12-04 generation mix ────────────────────────────────────────────
# A  repair phase (thinnest cell: 63-256 rows per family, 3-14%): new seeds on every repair-start train problem,
#    each episode ending 3 decisions after the first feasible design is held (B 40 if never); seeds 101+.
# B  headroom starts (12 of 50 train problems in T2-T4, ~24% of rows): 3 new full episodes each; seeds 1-3.
# C  one new full episode on every other train problem (T1 all 50; T2-T4 the repair starts); seed 1.
# D  filler while the credit lasts: seed 2 full episodes on the C problems, families in turn.
SEEDS_A = {"T1": 4, "T2": 10, "T3": 8, "T4": 10}
STOP_A = 3


def _rr(lists):
    out, lists = [], [list(x) for x in lists if x]
    while lists:
        nxt = []
        for x in lists:
            out.append(x.pop(0))
            if x:
                nxt.append(x)
        lists = nxt
    return out


def make_plan(a):
    fam_jobs, fam_fill = {}, {}
    for f in FAMS:
        tr = [json.loads(l) for l in open(os.path.join(a.families, f, "train.jsonl")) if l.strip()]
        tr = [p for p in tr if p.get("split", "train") == "train"]
        rep = [p["problem_id"] for p in tr if p.get("start") == "repair"]
        hd = [p["problem_id"] for p in tr if p.get("start") != "repair"]
        A = [(pid, 100 + k, STOP_A, "A") for k in range(1, SEEDS_A[f] + 1) for pid in rep]
        B = [] if f == "T1" else [(pid, k, None, "B") for k in (1, 2, 3) for pid in hd]
        C = [(pid, 1, None, "C") for pid in (rep + hd if f == "T1" else rep)]
        D = [(pid, 2, None, "D") for pid in (rep + hd if f == "T1" else rep)]
        fam_jobs[f] = _rr([A, B, C])
        fam_fill[f] = D
    jobs = _rr([fam_jobs[f] for f in FAMS]) + _rr([fam_fill[f] for f in FAMS])
    with open(a.out, "w") as fh:
        fh.write("# problem_id\tseed\tstop_after_feasible\ttier (12-04 Flash 9B set)\n")
        for pid, sd, saf, tier in jobs:
            fh.write(f"{pid}\t{sd}\t{'' if saf is None else saf}\t{tier}\n")
    print(json.dumps({"jobs": len(jobs), "by_family_tier": dict(Counter(f"{pid[:2]}/{t}" for pid, _s, _x, t in jobs))}))


def extend_plan(a):
    """E (owner: spend the credit): after the plan, full episodes in rounds, one per train problem per round,
    families in turn; seeds 3.. (headroom problems of T2-T4, which hold seeds 1-3 from B, from seed 4)."""
    lines = [l for l in open(a.plan) if l.strip()]
    have = {tuple(l.split("\t")[:2]) for l in lines if not l.startswith("#")}
    fam_e = {}
    for f in FAMS:
        tr = [json.loads(l) for l in open(os.path.join(a.families, f, "train.jsonl")) if l.strip()]
        rounds = []
        for k in range(a.rounds):
            r = []
            for p in tr:
                sd = 3 + k + (1 if (f != "T1" and p.get("start") != "repair") else 0)
                if (p["problem_id"], str(sd)) not in have:
                    r.append((p["problem_id"], sd))
            rounds.append(r)
        fam_e[f] = rounds
    E = []
    for k in range(a.rounds):
        E += _rr([fam_e[f][k] for f in FAMS])
    with open(a.out, "w") as fh:
        fh.writelines(lines)
        for pid, sd in E:
            fh.write(f"{pid}\t{sd}\t\tE\n")
    print(json.dumps({"plan": len(have), "E": len(E)}))


def manifest(a):
    """Per episode and per (family, start, tier) cell: decisions, refused share, cost, replay check."""
    plan = {}
    for line in open(a.plan):
        if line.startswith("#") or not line.strip():
            continue
        c = line.rstrip("\n").split("\t")
        plan[(c[0], int(c[1]))] = c[3] if len(c) > 3 else ""
    ver = {}
    for vp in (a.verify or "").split(","):
        if vp and os.path.exists(vp):
            v = json.load(open(vp))
            for r in v.get("failures", []):
                ver[r.get("episode_id")] = r
    eps = []
    for root, _d, files in os.walk(a.episodes):
        if os.path.abspath(root) == os.path.abspath(a.episodes):
            continue                      # episode logs live in <episodes>/<method>/; the root holds manifests
        for fn in sorted(files):
            if not fn.endswith(".jsonl"):
                continue
            recs = read_log(os.path.join(root, fn))[0]
            h, foot = recs[0], recs[-1]
            p = h["problem"]
            decs = [r for r in recs if r["type"] == "decision"]
            kinds = Counter(r["outcome"]["kind"] for r in decs)
            first_feas = next((r["outcome"]["call"] for r in decs if r.get("incumbent") is not None), None)
            led = foot.get("ledger") or {}
            saf = (h.get("actor") or {}).get("stop_after_feasible")
            if foot["type"] != "footer" or foot.get("failed"):
                ended = "failed"
            elif foot.get("stopped"):
                ended = "actor stop"
            elif (led.get("calls_used") or 0) >= (led.get("budget_B") or 40):
                ended = "budget B"
            elif len(decs) >= (h.get("max_decisions") or 10 ** 9):
                ended = "decision cap"
            elif saf is not None and first_feas is not None:
                ended = "after feasible"
            else:
                ended = "context (prompt over max_model_len at k=0)"
            eps.append({"episode_id": h["episode_id"], "file": os.path.relpath(os.path.join(root, fn), a.episodes),
                        "family": family_of(p["family"]), "problem_id": p["problem_id"], "start": p.get("start"),
                        "group_id": p.get("group_id"), "seed": h.get("seed"),
                        "tier": plan.get((p["problem_id"], h.get("seed")), "?"),
                        "stop_after_feasible": saf, "ended_by": ended,
                        "decisions": len(decs), "calls": (foot.get("ledger") or {}).get("calls_used"),
                        "refused": kinds.get("refused", 0), "malformed": kinds.get("malformed", 0),
                        "eligible": sum(bool(r.get("eligible")) for r in decs),
                        "first_feasible_call": first_feas,
                        "cost_usd": round(sum(float((r.get("reply") or {}).get("cost") or 0) for r in decs), 6),
                        "failed": foot.get("failed") if foot["type"] == "footer" else "unfinished",
                        "replay_ok": h["episode_id"] not in ver,
                        "S_B": (foot.get("score") or {}).get("S_B") if foot["type"] == "footer" else None})
    cells = defaultdict(lambda: Counter())
    for e in eps:
        for key in (f"{e['family']}", f"{e['family']}/{e['start']}", f"{e['family']}/tier{e['tier']}"):
            c = cells[key]
            c["episodes"] += 1
            c["failed"] += bool(e["failed"])
            c["replay_mismatch"] += not e["replay_ok"]
            c["decisions"] += e["decisions"]
            c["eligible"] += e["eligible"]
            c["refused"] += e["refused"]
            c["cost_usd"] += e["cost_usd"]
            c["ended: " + e["ended_by"]] += 1
    summ = {k: {**v, "cost_usd": round(v["cost_usd"], 4),
                "refused_share": round(v["refused"] / max(1, v["decisions"]), 4)} for k, v in sorted(cells.items())}
    with open(a.out + ".jsonl", "w") as fh:
        for e in eps:
            fh.write(json.dumps(e) + "\n")
    tot = {"episodes": len(eps), "decisions": sum(e["decisions"] for e in eps),
           "cost_usd": round(sum(e["cost_usd"] for e in eps), 4),
           "failed": sum(bool(e["failed"]) for e in eps), "replay_mismatch": sum(not e["replay_ok"] for e in eps)}
    json.dump({"total": tot, "cells": summ}, open(a.out + ".json", "w"), indent=1)
    with open(a.out + ".md", "w") as fh:
        fh.write(f"# Flash 9B teacher set, manifest\n\nTotal: {json.dumps(tot)}\n\n")
        fh.write("| cell | episodes | failed | replay mismatch | decisions | eligible | refused share | cost USD | "
                 "ended by |\n|---|---|---|---|---|---|---|---|---|\n")
        for k, v in summ.items():
            ends = ", ".join(f"{x[7:]} {n}" for x, n in sorted(v.items()) if x.startswith("ended: "))
            fh.write(f"| {k} | {v['episodes']} | {v['failed']} | {v['replay_mismatch']} | {v['decisions']} | "
                     f"{v['eligible']} | {v['refused_share']} | {v['cost_usd']} | {ends} |\n")
    print(json.dumps(tot))


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("analyze")
    s.add_argument("--runs", required=True)
    s.add_argument("--families", required=True)
    s.add_argument("--tokenizer", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--workers", type=int, default=8)
    pl = sub.add_parser("plan")
    pl.add_argument("--families", required=True)
    pl.add_argument("--out", required=True)
    sp = sub.add_parser("supply")
    sp.add_argument("--episodes", required=True)
    sp.add_argument("--tokenizer", required=True)
    sp.add_argument("--base", default=None, help="balance json of the 200 v4 Flash episodes")
    sp.add_argument("--out", required=True)
    sp.add_argument("--workers", type=int, default=16)
    x = sub.add_parser("extend")
    x.add_argument("--plan", required=True)
    x.add_argument("--families", required=True)
    x.add_argument("--rounds", type=int, default=4)
    x.add_argument("--out", required=True)
    m = sub.add_parser("manifest")
    m.add_argument("--episodes", required=True)
    m.add_argument("--plan", required=True)
    m.add_argument("--verify", default=None, help="comma list of verify json files")
    m.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "analyze":
        analyze(a)
    elif a.cmd == "plan":
        make_plan(a)
    elif a.cmd == "extend":
        extend_plan(a)
    elif a.cmd == "supply":
        supply(a)
    else:
        manifest(a)


if __name__ == "__main__":
    main()
