"""prompts.py OUT.json EPISODE.jsonl...: every decision's prompt rebuilt from stored episodes with the harness on PYTHONPATH; no solver runs (the
stored results are handed back). The renamed device of two circuits is renamed in the stored replies."""
import json
import re
import sys

from dopt.context import build_messages
from dopt.episode import Episode
from dopt.families import make_env
from dopt.replay import read_log

LAST = {"T1pub_Peng_ACBC": "MOSFET_18_7_BIASCM_NMOS", "T1pub_Peng_IAC": "MOSFET_70_3_BIASCM_NMOS"}   # the group the plain name reached
out = {}
for path in sys.argv[2:]:
    recs = read_log(path)[0]
    pid = recs[0]["problem_id"]
    ep, mism = Episode.from_log(recs, make_env("T1pub"), upto=0, resolve=False)
    rows, off = [], 0
    for r in (x for x in recs if x["type"] == "decision"):
        rows.append([[m["role"], m["content"]] for m in build_messages(ep)])
        rep = dict(r["reply"])
        if pid in LAST and rep.get("answer"):
            rep["answer"] = re.sub(r"\bBIASCM_NMOS\b", LAST[pid], rep["answer"])
        new = ep.step_reply(rep, _oracle={"kind": r["outcome"]["kind"], "node": r["node"]})
        off += new["outcome"]["kind"] != r["outcome"]["kind"]
    out[path] = {"pid": pid, "prompts": rows, "kinds_off": off,
                 "vos": [((n.result.diagnostics.get("native") or {}).get("metrics") or {}).get("vos_mV") for n in ep.nodes]}
json.dump(out, open(sys.argv[1], "w"))
