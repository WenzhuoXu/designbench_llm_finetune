"""Replay stored episodes on this machine (12-04, T2 machine independence).

  check DIR PROBLEMS [--workers N]   replay.verify of every episode under DIR (*/*.jsonl or *.jsonl): episodes ok,
                                     and the first mismatch (decision, field, logged and replayed values) of the rest
  diff  DIR PROBLEMS [--workers N]   re-solve every decision on this machine, carrying on past design-key
                                     differences, and measure how far the readings moved: per field, the number of
                                     decisions that differ and the largest relative difference (objective, constraint
                                     values, CL/CD/CM), feasibility and failure flips, rendered reading text
"""
import argparse, glob, json, math, os, sys
from concurrent.futures import ProcessPoolExecutor

from dopt.replay import read_log, verify, _archive_for
from dopt.families import make_env
from dopt.episode import Episode
from dopt.env import action_from_json


def _files(d):
    fs = sorted(glob.glob(os.path.join(d, "*", "*.jsonl"))) or sorted(glob.glob(os.path.join(d, "*.jsonl")))
    return [f for f in fs if not f.endswith(".partial")]


def _probs(path):
    out = {}
    for pf in path.split(","):
        for l in open(pf):
            if l.strip():
                p = json.loads(l)
                out[p["problem_id"]] = p
    return out


def check_one(job):
    path, probs = job
    res = []
    for recs in read_log(path):
        r = verify(recs, make_env, probs)
        first = None
        if r["errors"]:
            ep_level = [e for e in r["errors"] if e["t"] is None]
            ts = [e for e in r["errors"] if e["t"] is not None]
            first = min(ts, key=lambda e: e["t"]) if ts else ep_level[0]
        res.append({"episode_id": r["episode_id"], "ok": r["ok"], "n_errors": r["n_errors"], "first": first})
    return res


def _rel(a, b):
    if a is None or b is None:
        return 0.0 if a is b else math.inf
    return abs(a - b) / max(1e-300, abs(a), abs(b))


def diff_one(job):
    path, probs = job
    recs = read_log(path)[0]
    h = recs[0]
    env = make_env(h["family"])
    ep, _ = Episode.from_log(recs, env, upto=0, resolve=True, archive=_archive_for(h, []))
    st = {"decisions": 0, "compared": 0, "key_differs": 0, "text_differs": 0, "feasible_flips": 0,
          "failure_flips": 0, "fields": {}}

    def put(name, a, b):
        d = _rel(a, b)
        f = st["fields"].setdefault(name, {"n_differ": 0, "max_rel": 0.0})
        if d > 0:
            f["n_differ"] += 1
            f["max_rel"] = max(f["max_rel"], d)

    for r in (x for x in recs if x["type"] == "decision"):
        o = r["outcome"]
        st["decisions"] += 1
        try:
            if r.get("reply") is not None:
                new = ep.step_reply(r["reply"], context=r.get("context"), actor=r.get("actor"), _oracle=None)
            elif o["kind"] == "stop":
                new = ep.stop(o.get("reason") or "stop", actor=r.get("actor"))
            else:
                act = action_from_json(o["action"]) if o.get("action") is not None else (o.get("action_text") or "")
                new = ep.step_action(o.get("parent", -1), act, rationale=(r["node"] or {}).get("rationale"),
                                     actor=r.get("actor"), _oracle=None)
        except Exception as e:
            st["stopped"] = f"t={r['t']}: {type(e).__name__}: {e}"[:300]
            break
        on, nn = r.get("node"), new.get("node")
        if on is None or nn is None:
            if (on is None) != (nn is None):
                st.setdefault("node_presence_differs", []).append(r["t"])
            continue
        st["compared"] += 1
        st["key_differs"] += on["key"] != nn["key"]
        st["text_differs"] += (on.get("reading") or "") != (nn.get("reading") or "")
        a, b = on["result"], nn["result"]
        st["feasible_flips"] += a["feasible"] != b["feasible"]
        st["failure_flips"] += a.get("failure") != b.get("failure")
        put("objective", a["objective"], b["objective"])
        ca = {c["name"]: c for c in a["constraints"]}
        cb = {c["name"]: c for c in b["constraints"]}
        for k in set(ca) & set(cb):
            put("constraint " + k, ca[k]["value"], cb[k]["value"])
        na = (a.get("diagnostics") or {}).get("native") or {}
        nb = (b.get("diagnostics") or {}).get("native") or {}
        for k in ("cl", "cd", "cdp", "cm", "xtr_top", "xtr_bot"):
            if k in na or k in nb:
                put("xfoil " + k, na.get(k), nb.get(k))
    st["episode_id"] = h["episode_id"]
    return st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("check", "diff"))
    ap.add_argument("dir")
    ap.add_argument("problems")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    probs = _probs(a.problems)
    jobs = [(f, probs) for f in _files(a.dir)]
    fn = check_one if a.mode == "check" else diff_one
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(fn, jobs))
    env = {k: os.environ.get(k) for k in ("DOPT_NUMERICS", "NPY_DISABLE_CPU_FEATURES", "OPENBLAS_CORETYPE")}
    if a.mode == "check":
        res = [x for r in res for x in r]
        bad = [r for r in res if not r["ok"]]
        summ = {"mode": "check", "env": env, "episodes": len(res), "ok": len(res) - len(bad), "not_ok": len(bad),
                "first_mismatches": [{"episode_id": r["episode_id"], **(r["first"] or {})} for r in bad[:60]]}
    else:
        tot = {"decisions": 0, "compared": 0, "key_differs": 0, "text_differs": 0, "feasible_flips": 0, "failure_flips": 0}
        fields = {}
        for r in res:
            for k in tot:
                tot[k] += r.get(k, 0)
            for k, v in r["fields"].items():
                f = fields.setdefault(k, {"n_differ": 0, "max_rel": 0.0})
                f["n_differ"] += v["n_differ"]
                f["max_rel"] = max(f["max_rel"], v["max_rel"])
        summ = {"mode": "diff", "env": env, "episodes": len(res), **tot, "fields": fields,
                "episodes_with_text_or_reading_change": sum(1 for r in res if r["text_differs"] or any(
                    v["n_differ"] for k, v in r["fields"].items() if not k.startswith("constraint t_max"))),
                "stopped": [r.get("stopped") for r in res if r.get("stopped")][:10]}
    txt = json.dumps(summ, indent=1, default=str)
    if a.out:
        open(a.out, "w").write(txt)
    print(txt[:6000])


if __name__ == "__main__":
    main()
