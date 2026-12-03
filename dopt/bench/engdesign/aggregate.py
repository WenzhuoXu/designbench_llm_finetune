#!/usr/bin/env python3
"""Paper metrics (arXiv 2509.16204, App. D.3) from the official per-trial logs
<task_dir>/<task>/logs/<task>_log_<model>_<i>.jsonl written by evaluation/evaluate_llm.py.

Per task over its N trials: pass rate = passed trials / N, score = mean trial score.
Overall: Average Pass Rate (APR, %) = mean of per-task pass rates over tasks;
Average Score (AS) = mean of per-task scores; Reasoning Robustness RR = N_all / N_any
(tasks where all N trials pass / tasks where at least one passes).
A missing trial log, an API failure, or a score of None counts as failed with score 0;
their counts are reported next to the metrics.
"""
import argparse
import csv
import json
import os
import statistics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task_dir", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--tasks", nargs="*")
    ap.add_argument("--reasoning_effort", default=None, help="'high' if the run used it (log name)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    tasks = a.tasks or sorted(d for d in os.listdir(a.task_dir)
                              if os.path.isdir(os.path.join(a.task_dir, d)) and not d.startswith("__"))
    tag = f"{a.model}_high" if a.reasoning_effort == "high" else a.model
    rows, n_missing, n_api_fail, n_score_none = [], 0, 0, 0
    for t in tasks:
        passes, scores, toks = [], [], []
        for i in range(a.k):
            p = os.path.join(a.task_dir, t, "logs", f"{t}_log_{tag}_{i}.jsonl")
            if not os.path.exists(p):
                n_missing += 1
                passes.append(False); scores.append(0.0)
                continue
            e = json.loads(open(p).readline())
            if str(e.get("response", "")).startswith("LLM API call failed"):
                n_api_fail += 1
            if e.get("score") is None:
                n_score_none += 1
            p = e.get("passed")   # True/False; the octave tasks return 1/0
            passes.append(p is True or (isinstance(p, (int, float)) and not isinstance(p, bool) and p != 0))
            scores.append(float(e["score"]) if isinstance(e.get("score"), (int, float)) else 0.0)
            if isinstance(e.get("completion_tokens"), int):
                toks.append(e["completion_tokens"])
        rows.append({"task": t, "pass_rate": sum(passes) / a.k, "score": sum(scores) / a.k,
                     "all_pass": all(passes), "any_pass": any(passes),
                     "mean_completion_tokens": statistics.mean(toks) if toks else None})
    n_any = sum(r["any_pass"] for r in rows)
    n_all = sum(r["all_pass"] for r in rows)
    res = {
        "model": a.model, "k": a.k, "n_tasks": len(rows),
        "average_pass_rate_pct": 100 * statistics.mean(r["pass_rate"] for r in rows),
        "pass_rate_sd_across_tasks_pct": 100 * statistics.pstdev(r["pass_rate"] for r in rows),
        "average_score": statistics.mean(r["score"] for r in rows),
        "score_sd_across_tasks": statistics.pstdev(r["score"] for r in rows),
        "reasoning_robustness": (n_all / n_any) if n_any else None,
        "n_tasks_any_pass": n_any, "n_tasks_all_pass": n_all,
        "n_trials_missing": n_missing, "n_trials_api_failed": n_api_fail,
        "n_trials_score_none": n_score_none,
    }
    with open(os.path.join(a.out, f"metrics_{tag}.json"), "w") as f:
        json.dump(res, f, indent=1)
    with open(os.path.join(a.out, f"per_task_{tag}.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
