"""gpk1 bridge build v3, phase C (bundle python, CPU): filters and pools of STAGE14_GEMINI.md "Coordinator's change to the
guided replies" item 4 on the candidates of bridge_gen3.py:
  closed   the thinking ended with '</think>' within the family's median unguided length
  parse    the answer parses as a valid answer (dopt.parse.parse_answer, the harness's own parse: rationale, ACTION, PARENT)
  leak     no mention of the hint or of a given move, in the thinking and in the rationale: LEAK (phase B of the first build),
           LEAK2 (bridge_select2.py), LEAK3 (the wording of the new hint) and LEAK4 (two further wordings, bridge_select3b)
Every candidate that passes is stored whole (thinking, answer text as generated); the pool draws 2 at random per visit.
Reported: states / problems per cell with at least one reply, pass rate per filter (closed over all candidates, parse over the
closed ones, leak over the parsed ones), and how often the reply's own verb set equals the 27B's (BUNDLE counts its verbs).
Outputs (OUT/): bridges.jsonl (pool entry + "guided": the passing replies), fixed_27b.jsonl (the held-aside 20 %),
bridge_report.json.
usage: python bridge_select3b.py TURNS_JSONL RENDER_JSONL GEN_DIR OUT_DIR
"""
from __future__ import annotations

import glob
import json
import os
import re
import sys
from collections import Counter, defaultdict

from dopt.parse import parse_answer

CALL = re.compile(r"\b([A-Z][A-Z0-9_]{2,})\(")
LEAK = re.compile(r"given action|target action|\bhint\b|instructed|\bspecified\b|verified move|as requested|I commit to|"
                  r"training note|the note|already decided|decided call|told to|was asked", re.I)
LEAK2 = re.compile(
    r"\b(suggest|propos|plann|given|decid|pre-?decid|provid|prescrib|recommend|intend|target)\w*\s+(next\s+)?"
    r"(action|call|move|step|bundle)\b"
    r"|\b(action|call|move)\s+(is|was)?\s*(already\s+)?(suggested|proposed|given|decided|provided|planned)\b"
    r"|\b(call|action|move)\s+suggested\b|pre-?decided|already provided|predetermined"
    r"|go with (the|this) (suggested|proposed|given|planned|decided)", re.I)
LEAK3 = re.compile(r"worth looking|\bhint|pointer|\bpointed (me|us|to)\b|\bsuggestion|\bsuggested\b|\brecommend|"
                   r"\bthe (prompt|user|message|instruction|guidance) (says|said|suggests|mentions|asks|wants|points)|"
                   r"as (indicated|mentioned|noted|suggested) (above|earlier|in the (prompt|message))|guidance|\btold\b|"
                   r"\binstruct", re.I)


def verbs(action_text: str) -> frozenset:
    return frozenset(v for v in CALL.findall(action_text or "") if v != "BUNDLE")


# LEAK4 (bridge_select3b, 12-23): two wordings of the hint found in replies that passed LEAK-LEAK3 ("looking at SET_W on
# LOAD2_NMOS", "the user now suggests looking at PLACE on U3/U4")
LEAK4 = re.compile(r"looking at:? ?[A-Z][A-Z_]+ on\b|\b[Tt]he user( now| also)? suggests")


def leak(text: str) -> bool:
    return bool(LEAK.search(text) or LEAK2.search(text) or LEAK3.search(text) or LEAK4.search(text))


def main():
    turns_f, render_f, gen_dir, out = sys.argv[1:5]
    os.makedirs(out, exist_ok=True)
    turns = {e["prefix_id"]: e for e in (json.loads(l) for l in open(turns_f, encoding="utf-8"))}
    render = [json.loads(l) for l in open(render_f, encoding="utf-8")]
    gen_all = [json.loads(l) for f in sorted(glob.glob(os.path.join(gen_dir, "gen_*.jsonl"))) for l in open(f, encoding="utf-8")]
    skipped = Counter((g["cell"], g["skip"]) for g in gen_all if g.get("skip"))
    gen = [g for g in gen_all if not g.get("skip")]
    stat = defaultdict(Counter)
    bridges = []
    for g in gen:
        S = stat[g["cell"]]
        S["states"] += 1
        v27 = verbs(g["a_action"])
        keep = []
        for c in g["cands"]:
            S["candidates"] += 1
            if not c.get("closed"):
                continue
            S["closed"] += 1
            ans = c.get("answer") or ""
            pa = parse_answer(ans)
            if pa.get("error") is not None or pa.get("parent") is None or not (pa.get("action_text") or "").strip():
                continue
            S["parse"] += 1
            if leak(c["z"]) or leak(pa.get("rationale") or ""):
                continue
            S["leak_free"] += 1
            vs = verbs(pa["action_text"])
            same_v = vs == v27
            same_p = int(pa["parent"]) == int(g["a_parent"])
            S["verb_set_equal"] += same_v
            S["parent_equal"] += same_p
            keep.append({"z": c["z"], "answer": ans, "think_tokens": c["think_tokens"], "answer_tokens": c.get("answer_tokens"),
                         "verbs": sorted(vs), "parent": int(pa["parent"]), "verb_set_equal": same_v, "parent_equal": same_p})
        if keep:
            S["states_with_reply"] += 1
            S["replies"] += len(keep)
            e = dict(turns[g["prefix_id"]])
            e["guided"] = keep
            e["hint"] = g["hint"]
            bridges.append(e)
    rendered = {r["prefix_id"]: r for r in render if "error" not in r}
    fixed = [dict(turns[p], held_aside=True) for p, r in rendered.items() if r.get("held_aside")]
    for name, rows in (("bridges.jsonl", bridges), ("fixed_27b.jsonl", fixed)):
        with open(os.path.join(out, name + ".tmp"), "w", encoding="utf-8") as f:
            for e in rows:
                f.write(json.dumps(e) + "\n")
        os.replace(os.path.join(out, name + ".tmp"), os.path.join(out, name))
    cells = sorted({e["cell"] for e in turns.values()})
    r4 = lambda a, b: round(a / b, 4) if b else None             # noqa: E731
    rep = {"turns": dict(Counter(e["cell"] for e in turns.values())),
           "render_errors": dict(Counter(r["error"][:40] for r in render if "error" in r)),
           "held_aside": dict(Counter(e["cell"] for e in fixed)),
           "skipped": {f"{c}|{w}": n for (c, w), n in skipped.items()},
           "filters": {c: dict(stat[c]) for c in cells},
           "pass_rate": {c: {"closed": r4(stat[c]["closed"], stat[c]["candidates"]),
                             "parse": r4(stat[c]["parse"], stat[c]["closed"]),
                             "leak": r4(stat[c]["leak_free"], stat[c]["parse"]),
                             "all": r4(stat[c]["leak_free"], stat[c]["candidates"])} for c in cells},
           "verb_set_equal_share": {c: r4(stat[c]["verb_set_equal"], stat[c]["leak_free"]) for c in cells},
           "parent_equal_share": {c: r4(stat[c]["parent_equal"], stat[c]["leak_free"]) for c in cells},
           "states_with_reply": {c: stat[c]["states_with_reply"] for c in cells},
           "problems_with_reply": {c: len({e["problem_id"] for e in bridges if e["cell"] == c}) for c in cells},
           "replies_per_state": {c: r4(stat[c]["replies"], stat[c]["states_with_reply"]) for c in cells}}
    json.dump(rep, open(os.path.join(out, "bridge_report.json"), "w"), indent=1)
    print(json.dumps({k: rep[k] for k in ("states_with_reply", "problems_with_reply", "pass_rate", "verb_set_equal_share")}),
          flush=True)


if __name__ == "__main__":
    main()
