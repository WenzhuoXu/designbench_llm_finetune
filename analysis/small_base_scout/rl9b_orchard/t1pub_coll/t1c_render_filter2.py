"""T1pub collection (coordinator 12-13 10:3x), v2: lab27_collect_t1c.py's render check (27B render of shown_view(msgs) against the 9B render of msgs) applied to every entry of a
state or pool file before the draw, so no drawn state stops a 27B client. For each entry the state is restored as the
collection does (Episode.from_log(upto, resolve=False, branch=True)), fitted (fit_messages, think budget, cap 1024) and
rendered twice: the 27B's tokenizer with the harness kwargs plus the g27 role's template_extra (preserve_thinking False,
reasoning_effort medium) and the 9B student's tokenizer with preserve_thinking False. Entries whose two texts differ are
written to OUT_EXCL (log, calls, upto, prefix_id, sid, first differing char), the draw's exclusion format.
The one known cause (12-13): a stored answer holding a literal </think> (1 of j3543's 1,097 replies, HoiLee_AFFC s1
decision 0, forced close at 8,000 think tokens): the 9B template keeps only the text after </think> in a past assistant
turn, the 27B template keeps the whole content.
  PYTHONPATH=<t1pub/repo> $DOPT_PY t1c_render_filter.py POOL_DIR ENTRIES.jsonl M27 M9 OUT_EXCL.jsonl"""
import json
import os
import sys

import dopt.context as dctx
from dopt.context import fit_messages, render_ids
from dopt.episode import Episode
from dopt.families import make_env
from dopt.llm import load_tokenizer
from dopt.replay import read_log
from lab27_collect_t1c import shown_view

pool, entries, m27, m9, out = sys.argv[1:6]
t27, t9 = load_tokenizer(m27), load_tokenizer(m9)
K27 = {"preserve_thinking": False, "reasoning_effort": "medium"}
K9 = {"preserve_thinking": False}
logs, bad, n = {}, [], 0
for line in open(entries, encoding="utf-8"):
    if not line.strip():
        continue
    e = json.loads(line)
    if e.get("source", "base") != "base" and "sid" not in e:
        continue
    n += 1
    if e["log"] not in logs:
        logs[e["log"]] = read_log(os.path.join(pool, e["log"]))[0]
    ep, _ = Episode.from_log([dict(r) for r in logs[e["log"]]], make_env(e["family"]), upto=int(e["upto"]),
                             resolve=False, branch=True, actor={"kind": "check"}, method="lab27")
    msgs, _k, _n = fit_messages(ep, None, None, ep.think_budget, 1024)
    dctx.TEMPLATE_KWARGS.clear(); dctx.TEMPLATE_KWARGS.update(K27)
    a = t27.decode(render_ids(t27, shown_view(msgs)))
    dctx.TEMPLATE_KWARGS.clear(); dctx.TEMPLATE_KWARGS.update(K9)
    b = t9.decode(render_ids(t9, msgs))
    if a != b:
        i = next((j for j, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
        bad.append({"log": e["log"], "calls": e["calls"], "upto": e["upto"], "prefix_id": e.get("prefix_id"),
                    "sid": e.get("sid"), "first_diff_char": i})
with open(out, "w", encoding="utf-8", newline="\n") as f:
    for r in bad:
        f.write(json.dumps(r, sort_keys=True) + "\n")
print(json.dumps({"checked": n, "render_differs": len(bad), "entries": [(r["log"].split("/")[-1], r["upto"]) for r in bad]}))
