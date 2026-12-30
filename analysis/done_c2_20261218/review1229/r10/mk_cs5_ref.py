"""mk_cs5_ref.py: the reference file of the cs5 outcome filter (Ruling C7, Task 10.14). Standard library only.

  python3 -I mk_cs5_ref.py FCR_EPDIR BOARDS_JSON V42_TRAIN TEACHER_EPDIR OUT.json

Per Job 4 board (BOARDS_JSON, 24 boards): fcr1g17's objective held at call 40 (footer score.objective_B, the incumbent the
harness scores at B = 40; None when nothing feasible is held), per seed, with calls_used (below 40 when the episode
reached the 120-decision cap first: the design held at its end is the one scored at 40), and the seed mean over the seeds that hold a feasible
design (n_feasible states how many). Per board of the Job 4 set and of the teacher episodes: the `ordinary` and `better`
levels as held on drc, with their source:
  Job 4 boards     the frozen Job 4 board file (rev1229/job4/data/boards.json), the labels Job 4 scores against
  other boards     the v4.2 train record (t4rev/v42_final/train.jsonl), witnesses_private, solver rev2
  neither          listed with ordinary None and source "not held"
Objective direction is min (added_cost, USD) on every T4 board; the file states it per board from the record.
"""
import glob
import json
import os
import statistics
import sys


def main():
    fcr, bj, v42p, ted, out = sys.argv[1:6]
    boards = json.load(open(bj, encoding="utf-8"))["boards"]
    v42 = {}
    for l in open(v42p, encoding="utf-8"):
        if l.strip():
            r = json.loads(l)
            v42[r["problem_id"]] = r
    per = {}
    method = set()
    for p in sorted(glob.glob(os.path.join(fcr, "*.jsonl"))):
        L = open(p, encoding="utf-8").read().strip().splitlines()
        h, f = json.loads(L[0]), json.loads(L[-1])
        assert f.get("type") == "footer" and not f.get("failed"), p
        sc = f["score"]
        assert sc["B"] == 40, p
        method.add(h["method"])
        per.setdefault(h["problem_id"], {})[h["seed"]] = {
            "objective_40": sc["objective_B"] if sc["feasible_B"] else None, "feasible_40": bool(sc["feasible_B"]),
            "direction": h["problem"]["objective"]["direction"], "episode_id": h["episode_id"],
            "calls_used": sc["calls_used"], "decisions": f["ledger"]["decisions"]}
    assert set(per) == set(boards), (sorted(set(per) ^ set(boards)))
    teacher_boards = sorted({os.path.basename(p).split("__")[0] for p in glob.glob(os.path.join(ted, "*.jsonl"))})
    job4 = {}
    for b in sorted(boards):
        seeds = per[b]
        vals = [s["objective_40"] for s in seeds.values() if s["feasible_40"]]
        dirs = {s["direction"] for s in seeds.values()}
        assert len(dirs) == 1
        job4[b] = {"seeds": {str(k): {"objective_40": v["objective_40"], "feasible_40": v["feasible_40"],
                                         "calls_used": v["calls_used"], "decisions": v["decisions"]} for k, v in sorted(seeds.items())},
                   "n_seeds": len(seeds), "n_feasible": len(vals),
                   "seed_mean_objective_40": statistics.mean(vals) if vals else None,
                   "direction": dirs.pop(),
                   "ordinary": boards[b]["ordinary"], "better": boards[b]["better"], "label_source": boards[b]["source"]}
    levels = {}
    for b in sorted(set(boards) | set(teacher_boards)):
        if b in boards:
            levels[b] = {"ordinary": boards[b]["ordinary"], "better": boards[b]["better"],
                         "source": "rev1229/job4/data/boards.json: " + boards[b]["source"]}
        elif b in v42:
            w = v42[b]["witnesses_private"]
            levels[b] = {"ordinary": w["ordinary"]["objective"], "better": w["better"]["objective"],
                         "source": "t4rev/v42_final/train.jsonl witnesses_private (solver rev2)"}
        else:
            levels[b] = {"ordinary": None, "better": None, "source": "not held"}
        levels[b]["direction"] = "min"
        levels[b]["in_job4"] = b in boards
        levels[b]["in_teacher_T4"] = b in teacher_boards
    doc = {"what": "cs5 outcome-filter reference (Ruling C7): fcr1g17 objective at call 40 per Job 4 board and seed, "
                   "seed mean over feasible seeds, and each board's ordinary / better level as held on drc",
           "fcr1g17_method": sorted(method), "fcr1g17_episodes": sum(len(v) for v in per.values()),
           "objective": "added_cost, USD, minimise; objective_40 = footer score.objective_B (harness incumbent at B = 40)",
           "job4_boards": job4, "board_levels": levels}
    with open(out, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1, sort_keys=True)
    nh = [b for b, v in levels.items() if v["source"] == "not held"]
    short = sorted("%s s%s %d" % (b, k, v["calls_used"]) for b, x in job4.items() for k, v in x["seeds"].items() if v["calls_used"] != 40)
    print("episodes ended before 40 counted calls (decision cap): %s" % short)
    print("job4 boards %d, fcr1g17 episodes %d, boards with levels %d (job4 %d, teacher %d), not held %s, all seeds feasible on %d boards" % (
        len(job4), doc["fcr1g17_episodes"], len(levels), len(boards), len(teacher_boards), nh,
        sum(1 for v in job4.values() if v["n_feasible"] == v["n_seeds"])))


if __name__ == "__main__":
    main()
