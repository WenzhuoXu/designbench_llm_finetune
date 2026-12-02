"""Fake teacher replies for the stage-A example rows (coordinator's build order 12-02: '5 rendered example rows from a
fake teacher reply'). Not a teacher: each reply is the simulator's truth written in a loose layout a real reply may use
(markdown bold, bulleted 'metric: word' lines), with a placeholder reasoning text, so the verifier and the row builder
can be shown end to end.

    python coldstart_fake_replies.py --pool DIR/pool.jsonl.gz --out fake_replies.jsonl [--n 5]

Picks n questions from the pool's draw order, one family after another, preferring questions with a minority line and
with a flagged line; minority questions get two draws.
"""
import argparse
import gzip
import json


def reply(q, j):
    lines = ["**VERDICT:** applied", "**FEASIBLE AFTER:** " + ("yes" if q["feasible"] else "no"),
             "**VIOLATED AFTER:** " + (", ".join(q["violated"]) if q["violated"] else "none"), "", "**CHANGES:**"]
    lines += ["- %s: %s" % (k, q["truth"][k]) for k in sorted(q["metrics0"]) if k in q["truth"]]
    reasoning = ("(fake reasoning, draw %d) The move %s changes the design; this placeholder stands where the teacher's "
                 "derivation of each listed metric would be." % (j, q["move"]))
    return {"qid": q["qid"], "text": "\n".join(lines), "reasoning": reasoning, "model": "fake", "draw": j}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=5)
    a = ap.parse_args()
    by = {}
    for l in gzip.open(a.pool, "rt", encoding="utf-8"):
        if l.strip():
            q = json.loads(l)
            by.setdefault(q["variant"], []).append(q)
    pick = []
    for f in sorted(by):
        qs = sorted(by[f], key=lambda q: (not q["minority"], not any(v.startswith("flag:") for v in q["kind"].values()),
                                          q["draw_rank"]))
        pick.append(qs[0])
        if len(pick) >= a.n:
            break
    with open(a.out, "w", encoding="utf-8") as fo:
        for q in pick:
            for j in range(2 if q["minority"] else 1):
                fo.write(json.dumps(reply(q, j), ensure_ascii=False) + "\n")
    print("fake replies for %d questions: %s" % (len(pick), [q["qid"] for q in pick]))


if __name__ == "__main__":
    main()
