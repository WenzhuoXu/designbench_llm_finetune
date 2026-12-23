"""t4look.py: read helpers over stored T4 session logs and finish caches (class key and finish rule of dopt_rl/t4val.py)."""
import hashlib
import importlib.util
import json

KIT = "/project/community/wxu2/dopt_b1_9b/t4d1_prep/kit"
_s = importlib.util.spec_from_file_location("t4d1_score_kit", f"{KIT}/t4d1_score.py")
SC = importlib.util.module_from_spec(_s)
_s.loader.exec_module(SC)
CACHES = ("gpk1g/fin_cache", "gpk1_build/x1/cache/fin_t4", "pool_sgo1/cache/fin_t4", "cbd1_s1/s1/cache/fin_t4",
          "cbd1_s2/s2/cache/fin_t4", "sgo1_coll/s13/cache/fin_t4")


def cls(d):
    return SC.cls_of(SC.disc(d))


def sig(d):
    """Sheet materials and rotations (t4val.config_of's content)."""
    x = SC.disc(d)
    return hashlib.sha1(json.dumps([sorted(x["mats"].items()), sorted(x["rots"].items())]).encode()).hexdigest()[:12]


def fin(R9, pid, key):
    h = hashlib.sha1(str(key).encode()).hexdigest()[:24] + ".json"
    for c in CACHES:
        try:
            with open(f"{R9}/{c}/{pid}/{h}") as f:
                return json.load(f)
        except (OSError, ValueError):
            continue
    return None


def feas(n):
    return bool(n["result"].get("feasible")) and n["result"].get("objective") is not None


def load(path):
    """problem id, nodes in id order ("win": made in the window, i.e. at or after the branch decision), window decisions,
    incumbent before the window."""
    pid, at, nodes, decs, inc0 = None, 0, [], [], None
    for l in open(path, encoding="utf-8"):
        r = json.loads(l)
        ty = r.get("type")
        if ty == "header":
            pid, at = r["problem_id"], int((r.get("branch") or {}).get("at_decision") or 0)
        elif ty == "decision":
            w = int(r["t"]) >= at
            if r.get("node"):
                nodes.append(dict(r["node"], win=w))
            if w:
                decs.append(r)
            else:
                inc0 = r.get("incumbent")
        elif r.get("node"):
            nodes.append(dict(r["node"], win=False))
    return pid, nodes, decs, inc0
