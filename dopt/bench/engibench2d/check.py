"""One-sample run of the EngiBench evaluation path (trace, CPU).

For one problem record: brief, grammar, a counted solve of design #0, one bundle
edit and its solve, one refused action, and the record's witnesses. Prints the
exact text an actor would see. Run:
  python -m dopt.bench.engibench2d.check --records FILE.jsonl [--workdir D --sif S]
"""

from __future__ import annotations

import argparse
import json

from dopt.bench.engibench2d.env import decode_design, get_env

EDITS = {
    "engibench_beams2d": "BUNDLE[ADD_MEMBER(0, 50, 100, 0, 4); MATCH_VOLUME()]",
    "engibench_heatconduction2d": "BUNDLE[ADD_CHANNEL(0.5, 0.0, 0.5, 0.6, 0.06); MATCH_VOLUME()]",
}
BAD = "BUNDLE[SET_RECT(0, 0, 10, 10, 1); SET_DISK(500, 5, 3, 1)]"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", required=True)
    ap.add_argument("--index", type=int, default=0)
    ap.add_argument("--workdir", default=None)
    ap.add_argument("--sif", default=None)
    a = ap.parse_args()
    with open(a.records) as fh:
        rec = [json.loads(line) for line in fh][a.index]
    fam = rec["family"]
    env = get_env(fam, workdir=a.workdir, **({"sif_path": a.sif} if a.sif else {}))
    env.load(rec)
    print("=== problem", rec["problem_id"])
    print(rec["brief_text"])
    print("\n=== grammar", env.grammar_id)
    for v in env.grammar():
        print(f"  {v.signature()}  -- {v.doc}")
    d0 = decode_design(rec["design0"])
    r0 = env.solve(d0)
    print("\n=== call 1: solve #0  (key", r0.design_key, ")")
    print(env.render(r0))
    print("  stored reading0:", rec["reading0"]["objective"]["value"], "feasible", rec["reading0"]["feasible"])
    d1, why = env.apply(d0, EDITS[fam])
    print("\n=== apply", EDITS[fam], "->", "ok" if d1 is not None else why)
    r1 = env.solve(d1)
    print("=== call 2: solve #1  (key", r1.design_key, ")")
    print(env.render(r1))
    d2, why = env.apply(d1, BAD)
    print("\n=== apply", BAD, "->", why)
    w = rec["witnesses_private"]
    print("\n=== witnesses (private):", json.dumps({k: {kk: w[k][kk] for kk in ("value", "feasible", "source")} for k in w}, indent=1))


if __name__ == "__main__":
    main()
