"""Episode-header solver check for T4 v4.2 (t4_thermal_r2.is_rev2_header).
  pre PROBLEMS          : the header the client writes (cli.one: make_env + Episode(...) + log_records()[0]) for the
                          file's first problem, built without a model; exit 0 only if its solver field carries REVISION
  file EPISODE_LOG      : the header record of a real episode log (checkpoint or final); same rule"""
import json
import sys

from dopt.families.t4_thermal_r2 import REVISION, is_rev2_header

mode, path = sys.argv[1], sys.argv[2]
if mode == "pre":
    from dopt.episode import Episode
    from dopt.families import make_env
    p = json.loads(open(path).readline())
    ep = Episode(p, make_env(p["family"]), method="cs3_qwen35_9b", actor={"kind": "llm"}, seed=0, archive=None,
                 context_cfg={"k_recent": 3}, think_budget=8000, episode_id=f"{p['problem_id']}__cs3_qwen35_9b__s0")
    h = ep.log_records()[0]
else:
    h = json.loads(open(path).readline())
ok = h.get("type") == "header" and is_rev2_header(h)
print(json.dumps({"mode": mode, "episode_id": h.get("episode_id"), "family": h.get("family"),
                  "solver_name": (h.get("solver") or {}).get("name"), "solver_revision": (h.get("solver") or {}).get("revision"),
                  "rev2": ok}))
sys.exit(0 if ok else 1)
