#!/usr/bin/env python3
"""Scoring-only pass for EngDesign / EngDesign-Open: re-score saved responses, no model calls.

The repo has no scoring-only mode: evaluation/evaluate_llm.py always queries a model, then
calls the task's evaluate.py on the parsed pydantic object. This script does the second half
the way run_task_k_times does it: cwd = task folder, the evaluator loaded by the official
load_evaluator (imported from evaluate_llm.py), output_structure.py loaded with the same
importlib code as the official load_output_structure:

  1. read each saved log <task>/<logs_subdir>/*.jsonl (two formats exist in the repo:
     a Python repr of the result dict, and JSON with response = str(pydantic object));
  2. rebuild the Response_structure object from the saved text (restricted eval: no
     builtins, only the task's output_structure names, numpy, nan/inf);
  3. passed, details, score, _ = evaluate_llm_response(obj).

Each task runs in its own subprocess (the evaluators import task-local modules with clashing
names such as output_structure / solution / controller), and the subprocesses run in parallel.

Usage (inside the image, repo copy mounted at /app):
  xvfb-run -a python3 score_saved.py --repo /app --task_dir /app/EngDesign-Open \
      --out /runs/scoring --workers 8 [--logs_subdir logs] [--task_list AB_01 ...]
Outputs: <out>/results.jsonl (one row per saved log), <out>/summary.json (per task),
         <out>/by_model.json (paper-style APR/AS per saved model: saved vs re-scored verdicts),
         <out>/answers.json (best re-scored answer per task, for the replay endpoint),
         <out>/task_logs/<task>.{out,err}.
"""
import argparse
import glob
import io
import json
import math
import os
import re
import signal
import subprocess
import sys
import time
import tokenize
import traceback
import hashlib
from concurrent.futures import ThreadPoolExecutor


# --------------------------------------------------------------------------- parsing
def _tokens(src):
    return list(tokenize.generate_tokens(io.StringIO(src).readline))


def _offsets(src):
    starts = [0]
    for line in src.splitlines(keepends=True):
        starts.append(starts[-1] + len(line))
    return lambda pos: starts[pos[0] - 1] + pos[1]


def top_level_items(src):
    """Split the source of a dict display '{k: v, ...}' into {key: value_source}."""
    toks = _tokens(src)
    off = _offsets(src)
    depth, key, vstart, items = 0, None, None, {}
    for i, t in enumerate(toks):
        if t.type == tokenize.OP and t.string in "([{":
            depth += 1
        elif t.type == tokenize.OP and t.string in ")]}":
            if depth == 1 and key is not None:
                items[key] = src[vstart:off(t.start)].strip()
                key = None
            depth -= 1
        elif depth == 1:
            if key is None and t.type == tokenize.STRING and i + 1 < len(toks) \
                    and toks[i + 1].string == ":":
                key = eval(t.string, {"__builtins__": {}})  # a plain string literal
                vstart = off(toks[i + 1].end)
            elif key is not None and t.type == tokenize.OP and t.string == ",":
                items[key] = src[vstart:off(t.start)].strip()
                key = None
    return items


def str_form_to_call(s, name="__R__"):
    """pydantic str(): "a='x' b=C(y=1)" -> "__R__(a='x', b=C(y=1))"."""
    toks = _tokens(s)
    off = _offsets(s)
    depth, cuts, seen = 0, [], False
    for i, t in enumerate(toks):
        if t.type == tokenize.OP and t.string in "([{":
            depth += 1
        elif t.type == tokenize.OP and t.string in ")]}":
            depth -= 1
        elif depth == 0 and t.type == tokenize.NAME and i + 1 < len(toks) \
                and toks[i + 1].type == tokenize.OP and toks[i + 1].string == "=":
            if seen:
                cuts.append(off(t.start))
            seen = True
    out, prev = [], 0
    for c in cuts:
        out.append(s[prev:c].rstrip())
        out.append(", ")
        prev = c
    out.append(s[prev:])
    return f"{name}({''.join(out)})"


class LenientNS(dict):
    """Unknown constructor names (renamed classes) become dicts for pydantic to validate."""
    def __missing__(self, name):
        def ctor(*args, **kw):
            if args and not kw:
                return args[0] if len(args) == 1 else list(args)
            return dict(kw)
        return ctor


def _namespaces(module_ns):
    import numpy as np
    ns = LenientNS(module_ns)
    ns.update({"nan": float("nan"), "inf": float("inf"), "np": np, "numpy": np,
               "array": np.array, "__R__": LenientNS.__missing__(ns, "__R__")})
    return {"__builtins__": {}}, ns


def read_saved(text, module_ns):
    """Split a saved log into (fmt, response_source, saved_passed, saved_score)."""
    import numpy as np
    text = text.strip()
    if not text:
        return "empty", None, None, None
    g, ns = _namespaces(module_ns)
    try:
        entry = json.loads(text.splitlines()[0])
        resp = entry.get("response")
        src = resp if isinstance(resp, str) else None
        if src is not None and not src.startswith(("LLM API call failed", "Unsupported model")) \
                and not (re.match(r"^\s*\w+\(", src) and not re.match(r"^\s*\w+=", src)):
            src = str_form_to_call(src)
        return "json", src, entry.get("passed"), entry.get("score")
    except json.JSONDecodeError:
        items = top_level_items(text)

        def _lit(k):
            v = items.get(k)
            if v is None:
                return None
            try:
                v = eval(v, g, ns)
            except Exception:
                return v
            return v.item() if isinstance(v, np.generic) else v
        return "repr", items.get("response"), _lit("passed"), _lit("score")


def rebuild_response(src, module_ns, Response_structure):
    """Saved response source -> Response_structure instance (or raise)."""
    from pydantic import BaseModel
    if src is None:
        raise ValueError("no response in the log")
    if src.lstrip("'\"").startswith(("LLM API call failed", "OpenAI API call failed", "Unsupported model")):
        raise ValueError("saved response is an API error: " + src[:200])
    g, ns = _namespaces(module_ns)
    obj = eval(src, g, ns)
    if isinstance(obj, str):
        raise ValueError("saved response is a plain string: " + obj[:200])
    if isinstance(obj, Response_structure):
        return obj
    if isinstance(obj, BaseModel):
        obj = obj.model_dump()
    return Response_structure.model_validate(obj)


# --------------------------------------------------------------------------- one task
class EvalTimeout(BaseException):   # not Exception: evaluators' own `except Exception` must not eat it
    pass


def _alarm(signum, frame):
    raise EvalTimeout("evaluate_llm_response exceeded the per-log timeout")


def _jsonable(x, depth=0):
    if depth > 6:
        return str(x)[:500]
    if isinstance(x, (bool, int, str, type(None))):
        return x
    if isinstance(x, float):
        return x if math.isfinite(x) else str(x)
    if hasattr(x, "item") and callable(getattr(x, "item")):
        try:
            return _jsonable(x.item(), depth + 1)
        except Exception:
            pass
    if isinstance(x, dict):
        return {str(k): _jsonable(v, depth + 1) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v, depth + 1) for v in x]
    return str(x)[:2000]


def _kill_children():
    """Kill simulators an evaluator left behind (a timed-out Popen keeps running)."""
    try:
        import psutil
        for c in psutil.Process().children(recursive=True):
            try:
                c.kill()
            except Exception:
                pass
    except Exception:
        pass


class RowWriter(list):
    """Rows are flushed to disk as they are produced, so a killed task keeps its rows."""
    def __init__(self, path):
        super().__init__()
        self.f = open(path, "w", buffering=1)

    def append(self, r):
        super().append(r)
        self.f.write(json.dumps(r) + "\n")


def run_one_task(args, rows):
    sys.path.insert(0, os.path.join(args.repo, "evaluation"))
    import importlib.util
    import evaluate_llm as E   # the official driver: reuse its loaders verbatim

    task_path = os.path.abspath(os.path.join(args.task_dir, args.only_task))
    logs = sorted(glob.glob(os.path.join(task_path, args.logs_subdir, "*.jsonl")))
    if args.max_logs:
        logs = logs[: args.max_logs]
    os.chdir(task_path)
    base = {"task": args.only_task}
    try:
        # Same three lines as E.load_output_structure, kept here because the nested classes
        # (ConfigFile, ...) must come from the same module object as Response_structure.
        spec = importlib.util.spec_from_file_location(
            "output_structure", os.path.join(task_path, "output_structure.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        Response_structure = mod.Response_structure
        evaluate_fn = E.load_evaluator(os.path.join(task_path, "evaluate.py"))
        module_ns = dict(vars(mod))
    except Exception as e:
        rows.append(dict(base, log=None, stage="load", ok=False,
                         error=f"{type(e).__name__}: {e}", tb=traceback.format_exc()[-3000:]))
        return rows

    signal.signal(signal.SIGALRM, _alarm)
    for lp in logs:
        r = dict(base, log=os.path.basename(lp))
        try:
            fmt, src, sp, ss = read_saved(open(lp, encoding="utf-8").read(), module_ns)
            r.update(fmt=fmt, saved_passed=_jsonable(sp), saved_score=_jsonable(ss))
            obj = rebuild_response(src, module_ns, Response_structure)
            r["parse_ok"] = True
        except Exception as e:
            r.update(stage="parse", parse_ok=False, ok=None, error=f"{type(e).__name__}: {e}"[:600])
            rows.append(r)
            continue
        t0 = time.time()
        if args.pristine_task_dir:
            # Some evaluators rewrite files in their own folder (XZ_03/XZ_04 rewrite the Webots
            # controller with the response's path); start every response from the shipped state.
            import shutil
            shutil.copytree(os.path.join(args.pristine_task_dir, args.only_task), task_path,
                            dirs_exist_ok=True, ignore=shutil.ignore_patterns("logs", "__pycache__"))
        os.chdir(task_path)
        try:
            signal.alarm(args.timeout)
            passed, detailed, score, _ = evaluate_fn(obj)
            signal.alarm(0)
            r.update(stage="evaluate", ok=True, passed=_jsonable(passed), score=_jsonable(score),
                     details=str(detailed)[:1500])
            if r["ok"] and args.dump_answer:
                r["answer_json"] = obj.model_dump_json()
        except BaseException as e:   # evaluator raised (or timed out)
            signal.alarm(0)
            r.update(stage="evaluate", ok=False, error=f"{type(e).__name__}: {e}"[:600],
                     tb=traceback.format_exc()[-3000:])
            if isinstance(e, EvalTimeout):
                _kill_children()
        r["seconds"] = round(time.time() - t0, 2)
        rows.append(r)
    return rows


# --------------------------------------------------------------------------- driver
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="EngDesign checkout (has evaluation/)")
    ap.add_argument("--task_dir", required=True, help="e.g. <repo>/EngDesign-Open")
    ap.add_argument("--out", help="output directory (driver mode)")
    ap.add_argument("--task_list", nargs="*")
    ap.add_argument("--logs_subdir", default="logs")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--timeout", type=int, default=300, help="seconds per saved log")
    ap.add_argument("--task_timeout", type=int, default=7200, help="seconds per task process")
    ap.add_argument("--max_logs", type=int, default=0)
    ap.add_argument("--pristine_task_dir", default=None,
                    help="untouched copy of --task_dir; each task folder is restored from it before every response")
    ap.add_argument("--summarize_only", action="store_true",
                    help="rebuild summary/by_model/answers from <out>/rows of an earlier run")
    ap.add_argument("--only_task", help=argparse.SUPPRESS)
    ap.add_argument("--rows_out", help=argparse.SUPPRESS)
    ap.add_argument("--dump_answer", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.only_task:                       # worker mode
        run_one_task(args, RowWriter(args.rows_out))
        return

    tasks = args.task_list or sorted(d for d in os.listdir(args.task_dir)
                                     if os.path.isdir(os.path.join(args.task_dir, d))
                                     and not d.startswith((".", "__")))
    os.makedirs(os.path.join(args.out, "task_logs"), exist_ok=True)
    os.makedirs(os.path.join(args.out, "rows"), exist_ok=True)

    def launch(task):
        rows_out = os.path.join(args.out, "rows", f"{task}.jsonl")
        cmd = [sys.executable, os.path.abspath(__file__), "--repo", args.repo,
               "--task_dir", args.task_dir, "--only_task", task, "--rows_out", rows_out,
               "--logs_subdir", args.logs_subdir, "--timeout", str(args.timeout),
               "--max_logs", str(args.max_logs), "--dump_answer"]
        if args.pristine_task_dir:
            cmd += ["--pristine_task_dir", args.pristine_task_dir]
        t0 = time.time()
        with open(os.path.join(args.out, "task_logs", f"{task}.out"), "w") as fo, \
             open(os.path.join(args.out, "task_logs", f"{task}.err"), "w") as fe:
            p = subprocess.Popen(cmd, stdout=fo, stderr=fe, start_new_session=True)
            try:
                rc = p.wait(timeout=args.task_timeout)
            except subprocess.TimeoutExpired:
                rc = "task_timeout"
            finally:
                try:
                    os.killpg(p.pid, signal.SIGKILL)   # leftover simulators (webots, octave)
                except ProcessLookupError:
                    pass
        open(os.path.join(args.out, "task_logs", f"{task}.rc"), "w").write(str(rc))
        rows = []
        if os.path.exists(rows_out):
            rows = [json.loads(l) for l in open(rows_out) if l.strip()]
        print(f"{task}: rc={rc} rows={len(rows)} {time.time() - t0:.0f}s", flush=True)
        return task, rc, rows

    def reload(task):     # --summarize_only: rebuild the summaries from rows/ of an earlier run
        rcf = os.path.join(args.out, "task_logs", f"{task}.rc")
        rc = open(rcf).read().strip() if os.path.exists(rcf) else "not recorded"
        rows_out = os.path.join(args.out, "rows", f"{task}.jsonl")
        rows = [json.loads(l) for l in open(rows_out) if l.strip()] if os.path.exists(rows_out) else []
        return task, rc, rows

    if args.summarize_only:
        results = [reload(t) for t in tasks]
    else:
        with ThreadPoolExecutor(args.workers) as ex:
            results = list(ex.map(launch, tasks))

    def num(x):
        return float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) else None

    def truthy(p):        # evaluators return True/False, and some (octave tasks) 1/0
        return p is True or (num(p) is not None and num(p) != 0)

    def same(r):          # re-scored verdict equals the saved one (None == None counts)
        a, b = num(r.get("score")), num(r.get("saved_score"))
        same_score = (a is None and b is None) or (a is not None and b is not None and abs(a - b) < 1e-6)
        return same_score and truthy(r.get("passed")) == truthy(r.get("saved_passed"))

    summary, answers, by_model = {}, {}, {}
    with open(os.path.join(args.out, "results.jsonl"), "w") as f:
        for task, rc, rows in results:
            best = None
            for r in rows:
                ans = r.pop("answer_json", None)
                f.write(json.dumps(r) + "\n")
                if r.get("ok") and ans is not None:
                    key = (truthy(r.get("passed")), num(r.get("score")) or -1.0)
                    if best is None or key > best[0]:
                        best = (key, ans, r["log"], num(r.get("score")))
                lg = r.get("log") or ""
                m = re.match(rf"^{re.escape(task)}_log_(.+)_(\d+)\.jsonl$", lg)
                if m:   # paper-style tallies per saved model: saved verdict vs re-scored verdict
                    d = by_model.setdefault(m.group(1), {}).setdefault(task, [])
                    d.append((truthy(r.get("saved_passed")), num(r.get("saved_score")) or 0.0,
                              r.get("ok") is True and truthy(r.get("passed")),
                              (num(r.get("score")) or 0.0) if r.get("ok") else 0.0))
            ev = [r for r in rows if r.get("stage") == "evaluate"]
            summary[task] = {
                "process_rc": rc,
                "n_logs": sum(1 for r in rows if r.get("log")),
                "load_error": next((r["error"] for r in rows if r.get("stage") == "load"), None),
                "n_parse_fail": sum(1 for r in rows if r.get("stage") == "parse"),
                "n_evaluated": len(ev),
                "n_eval_ok": sum(1 for r in ev if r.get("ok")),
                "n_eval_raised": sum(1 for r in ev if r.get("ok") is False),
                "n_same_verdict_as_saved": sum(1 for r in ev if r.get("ok") and same(r)),
                "n_passed": sum(1 for r in ev if r.get("ok") and truthy(r.get("passed"))),
                "mean_seconds": round(sum(r.get("seconds", 0) for r in ev) / max(1, len(ev)), 2),
                "parse_errors": sorted({(r.get("error") or "")[:160] for r in rows if r.get("stage") == "parse"}),
                "eval_errors": sorted({(r.get("error") or "")[:160] for r in ev if r.get("ok") is False}),
            }
            if best is not None:
                prompt = open(os.path.join(args.task_dir, task, "LLM_prompt.txt"), encoding="utf-8").read().strip()
                answers[task] = {"prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                                 "source_log": best[2], "passed": best[0][0], "score": best[3],
                                 "answer_json": best[1]}

    models = {}
    for label, per_task in sorted(by_model.items()):
        pr = lambda i: [sum(t[i] for t in v) / len(v) for v in per_task.values()]
        models[label] = {
            "n_tasks": len(per_task), "n_trials": sum(len(v) for v in per_task.values()),
            "APR_saved_pct": round(100 * sum(pr(0)) / len(per_task), 2),
            "AS_saved": round(sum(pr(1)) / len(per_task), 2),
            "APR_rescored_pct": round(100 * sum(pr(2)) / len(per_task), 2),
            "AS_rescored": round(sum(pr(3)) / len(per_task), 2),
        }
    json.dump(summary, open(os.path.join(args.out, "summary.json"), "w"), indent=1)
    json.dump(answers, open(os.path.join(args.out, "answers.json"), "w"), indent=1)
    json.dump(models, open(os.path.join(args.out, "by_model.json"), "w"), indent=1)
    n_ok = sum(1 for s in summary.values() if s["n_eval_ok"] > 0)
    print(f"tasks={len(summary)} with>=1 evaluator run ok={n_ok}")
    for label, m in models.items():
        print(label, m)


if __name__ == "__main__":
    main()
