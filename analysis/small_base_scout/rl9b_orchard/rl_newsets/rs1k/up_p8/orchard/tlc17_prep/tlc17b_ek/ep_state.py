"""ep_state.py DIR PROBLEMS.jsonl A-B: the episodes of problems x seeds A..B that are not finished in DIR (<problem>__s<k>.jsonl),
one per line: "<problem>__s<k> missing" or "<problem>__s<k> failed: <last line of the footer's reason>". Finished as in dopt.cli
_finished: the last record is a footer without `failed`. Exit 0 all finished, 3 some are not (any other code: not read)."""
import json
import os
import sys


def state(path):
    if not os.path.exists(path):
        return "missing"
    try:
        foot = json.loads(open(path, encoding="utf-8").read().strip().splitlines()[-1])
    except (ValueError, IndexError):
        foot = {}
    if foot.get("type") != "footer":
        return "failed: no footer"
    if foot.get("failed"):
        return "failed: " + (str(foot["failed"]).strip().splitlines() or ["-"])[-1][:160]
    return None


def main():
    d, probs, seeds = sys.argv[1:4]
    a, b = map(int, seeds.split("-"))
    pids = [json.loads(x)["problem_id"] for x in open(probs, encoding="utf-8") if x.strip()]
    bad = [(f"{p}__s{k}", s) for p in pids for k in range(a, b + 1) for s in [state(os.path.join(d, f"{p}__s{k}.jsonl"))] if s]
    for n, s in bad:
        print(n, s)
    sys.exit(3 if bad else 0)


if __name__ == "__main__":
    main()
