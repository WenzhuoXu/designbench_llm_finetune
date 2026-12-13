"""Where a stored T1pub request differs from the prompt rebuilt from the episode state (replay.verify's check):
restores the state before decision T from the log with stored results (resolve=False) and with re-solved results
(resolve=True), rebuilds the request as replay.verify does, and prints the differing lines.
  python prompt_diff.py EPISODE_LOG T"""
import ast, difflib, json, sys
from dopt.families import make_env
from dopt.episode import Episode
from dopt.context import build_messages
path, T = sys.argv[1], int(sys.argv[2])
R = [json.loads(l) for l in open(path)]
D = [r for r in R if r.get("type") == "decision"]
k = next(i for i, r in enumerate(D) if r["t"] == T)
stored = D[k]["context"]["messages"]
stored = ast.literal_eval(stored) if isinstance(stored, str) else stored
for resolve in (False, True):
    ep, mism = Episode.from_log(R, make_env(R[0]["family"]), upto=k, resolve=resolve)
    rebuilt = build_messages(ep, D[k]["context"].get("k_used"))
    a = "\n".join(m["content"] for m in stored).splitlines(); b = "\n".join(m["content"] for m in rebuilt).splitlines()
    diff = [l for l in difflib.unified_diff(a, b, lineterm="", n=0) if not l.startswith(("---", "+++"))]
    print(f"resolve={resolve}: mismatches {len(mism)} {mism[:2]}; {len(diff)} diff lines")
    for l in diff[:24]:
        print("   ", l[:220])
