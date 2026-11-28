"""api1: budgeted design through the simulator API (spec analysis/plan_20261128/api1_method.md; harness v3ra).

    python -m llm_finetune.rl_dataxp.api1 split --problems train_p2_datav4.jsonl --families F,... --dev-per-family 15
        --out DIR
        DIR/dev.jsonl (15 problems per family, chosen by a stable hash of the problem id), DIR/pool.jsonl (the rest,
        in a stable hashed order per family), DIR/split.json (ids and sha1s). Never a benchmark problem: the training
        pool excludes them (train_p2_datav4.jsonl.summary.json: eval_id), and --exclude files are checked.
    python -m llm_finetune.rl_dataxp.api1 eval --script V3RA --problems F... [--variants v ...] [--per-family N]
        [--skip-per-family K] --runs R --label L --servers URL... --model M [--temperature .8 --top-p .95 --top-k 20]
        (--budget 20 | --budgets 8,16,24) [--think-cap 3000] [--workers W] --out OUT.jsonl -- HARNESS FLAGS
        episodes through rollout.cmd_run (one child process per episode, resumable by key "L/rR/pid"); with --budgets
        each problem gets one of the budgets by a stable hash of its id (spec api1_budget). Then a summary.

Runs in the simulator env; no torch.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import zlib

from . import rollout
from .diskio import write_text


def stable(*parts) -> int:
    return zlib.crc32(json.dumps(parts, default=str).encode()) & 0x7FFFFFFF


def read_problems(paths, variants=None) -> dict:
    by = {}
    for p in paths:
        for line in open(p):
            if line.strip():
                r = json.loads(line)
                if not variants or r["variant"] in variants:
                    by.setdefault(r["variant"], []).append(r)
    return by


def cmd_split(a) -> int:
    fams = a.families.split(",")
    by = read_problems([a.problems], fams)
    excl = set()
    for p in a.exclude or []:
        for line in open(p):
            if line.strip():
                excl.add(json.loads(line)["spec"]["problem_id"])
    os.makedirs(a.out, exist_ok=True)
    dev, pool, info = [], [], {"problems": a.problems, "sha1": hashlib.sha1(open(a.problems, "rb").read()).hexdigest(),
                               "dev_per_family": a.dev_per_family, "families": {}}
    for v in fams:
        rs = [r for r in by.get(v, []) if r["spec"]["problem_id"] not in excl]
        bad = [r["spec"]["problem_id"] for r in by.get(v, []) if r["spec"]["problem_id"] in excl]
        if bad:
            raise SystemExit("%s: %d training-pool problems are in an excluded file, e.g. %s" % (v, len(bad), bad[:3]))
        rs.sort(key=lambda r: (stable("api1-split", r["spec"]["problem_id"]), r["spec"]["problem_id"]))
        dev += rs[:a.dev_per_family]
        pool += rs[a.dev_per_family:]
        info["families"][v] = {"dev": [r["spec"]["problem_id"] for r in rs[:a.dev_per_family]],
                               "pool": len(rs) - a.dev_per_family}
    for name, rows in (("dev", dev), ("pool", pool)):
        write_text(os.path.join(a.out, name + ".jsonl"), "".join(json.dumps(r) + "\n" for r in rows))
    write_text(os.path.join(a.out, "split.json"), json.dumps(info, indent=1))
    print("split: dev %d, pool %d over %s" % (len(dev), len(pool), fams))
    return 0


def build_request(a) -> dict:
    by = read_problems(a.problems, a.variants)
    budgets = [int(x) for x in a.budgets.split(",")] if a.budgets else None
    eps = []
    for run in range(1, a.runs + 1):
        j = 0
        for v in sorted(by):
            rows = by[v][a.skip_per_family:]
            if a.per_family:
                rows = rows[:a.per_family]
            for r in rows:
                spec = dict(r["spec"])
                pid = spec["problem_id"]
                if budgets:
                    spec["api1_budget"] = budgets[stable("api1-budget", pid) % len(budgets)]
                eps.append({"key": "%s/r%d/%s" % (a.label, run, pid), "group": "%s/r%d" % (a.label, run),
                            "member": run, "variant": v, "spec": spec, "seed": None, "server": j % len(a.servers)})
                j += 1
    argv = list(a.harness_argv) + ["--budget", str(a.budget or (budgets[0] if budgets else 20)),
                                   "--think-cap", str(a.think_cap), "--top-p", str(a.top_p), "--top-k", str(a.top_k)]
    return {"script": a.script, "harness_argv": argv, "servers": a.servers, "model": a.model, "policy_label": a.label,
            "temperature": a.temperature, "turns": 20, "inject": {}, "require_token_ids": False,
            "workers": a.workers, "env": {}, "episodes": eps, "disk_full_wait_min": a.disk_full_wait_min}


def cmd_eval(a) -> int:
    req = build_request(a)
    req_path = a.out + ".request.json"
    write_text(req_path, json.dumps(req))
    print("api1 eval: %d episodes, label %s, model %s, T %s, budget %s, %d servers, %d workers"
          % (len(req["episodes"]), a.label, a.model, a.temperature, a.budgets or a.budget, len(a.servers), a.workers),
          flush=True)
    rc = rollout.cmd_run(argparse.Namespace(request=req_path, out=a.out))
    summary(a.out)
    return rc


def summary(path: str) -> dict:
    import collections
    by = collections.defaultdict(collections.Counter)
    for line in open(path):
        if not line.strip():
            continue
        r = json.loads(line)
        ep = r["episode"]
        if ep.get("feasible_start"):
            continue
        c = by[r["variant"]]
        c["n"] += 1
        c["crashed"] += int(bool(ep.get("crashed")))
        hit = ep.get("calls_to_feasible")
        for n in (5, 10, 20):
            c["f%d" % n] += int(hit is not None and hit <= n)
        c["feasible"] += int(ep.get("first_feasible_turn") is not None)
        for t in ep.get("turns") or []:
            c["turns"] += 1
            c["called_turns"] += int(any(not x.get("parse") for x in t.get("calls") or []))
            c["calls"] += sum(1 for x in t.get("calls") or [] if not x.get("parse"))
            c["forced"] += sum(1 for x in t.get("replies") or [] if x.get("think_forced"))
            c["replies"] += len(t.get("replies") or [])
            c["refused_commit"] += int(str(t.get("fail") or "").startswith("illegal"))
            c["no_commit"] += int(t.get("fail") in ("no_action", "unparsed", "think_unclosed", "error", "reply_cap"))
    out = {v: dict(c) for v, c in sorted(by.items())}
    print("%-10s %4s %6s %6s %6s %6s %7s %6s %6s %6s %6s" % ("variant", "n", "f@5", "f@10", "f@20", "feas", "callrt",
                                                              "calls", "forced", "refuse", "nocom"))
    tot = collections.Counter()
    for v, c in list(out.items()) + [("all", None)]:
        if c is None:
            c = tot
        else:
            tot.update(c)
        n, t = max(1, c["n"]), max(1, c["turns"])
        print("%-10s %4d %6.3f %6.3f %6.3f %6.3f %7.3f %6d %6.3f %6.3f %6.3f" % (
            v, c["n"], c["f5"] / n, c["f10"] / n, c["f20"] / n, c["feasible"] / n, c["called_turns"] / t, c["calls"],
            c["forced"] / max(1, c["replies"]), c["refused_commit"] / t, c["no_commit"] / t))
    write_text(path + ".summary.json", json.dumps(out, indent=1))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("split")
    s.add_argument("--problems", required=True)
    s.add_argument("--families", required=True)
    s.add_argument("--dev-per-family", type=int, default=15)
    s.add_argument("--exclude", nargs="*", default=None, help="benchmark problem files: none may be in the pool")
    s.add_argument("--out", required=True)
    e = sub.add_parser("eval")
    e.add_argument("--script", required=True)
    e.add_argument("--problems", nargs="+", required=True)
    e.add_argument("--variants", nargs="*", default=None)
    e.add_argument("--per-family", type=int, default=0)
    e.add_argument("--skip-per-family", type=int, default=0)
    e.add_argument("--runs", type=int, default=1)
    e.add_argument("--label", required=True)
    e.add_argument("--servers", nargs="+", required=True)
    e.add_argument("--model", required=True)
    e.add_argument("--temperature", type=float, default=0.8)
    e.add_argument("--top-p", type=float, default=0.95)
    e.add_argument("--top-k", type=int, default=20)
    e.add_argument("--budget", type=int, default=0)
    e.add_argument("--budgets", default=None, help="e.g. 8,16,24: one per problem by a stable hash")
    e.add_argument("--think-cap", type=int, default=3000)
    e.add_argument("--workers", type=int, default=32)
    e.add_argument("--disk-full-wait-min", type=float, default=120.0)
    e.add_argument("--out", required=True)
    e.add_argument("harness_argv", nargs=argparse.REMAINDER)
    a = ap.parse_args(argv)
    if a.cmd == "split":
        return cmd_split(a)
    a.harness_argv = [x for x in a.harness_argv if x != "--"]
    if not (a.budget or a.budgets):
        raise SystemExit("give --budget B or --budgets B1,B2,...")
    return cmd_eval(a)


if __name__ == "__main__":
    sys.exit(main())
