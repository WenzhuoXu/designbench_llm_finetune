"""Strict T1pub cells on the scale of record (coordinator 12-27, points 1-2 of the 20:xx message).

A (problem, seed) cell counts only when its episode ends in a footer without `failed`. Nothing is filled in: a missing,
unfinished or failed cell keeps every table of that seed set from being written (an episode with a `failed` footer is
run again, same problem and seed, before the table). Each counted episode is rescored against the record problem file
(witnesses_private and objective replaced, as dopt.rescore score does; T1pub linear), never the run-time footer score.
Run with the harness on PYTHONPATH.
"""
import copy, glob, hashlib, json, os, sys
from dopt.replay import read_log
from dopt.score import episode_score


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def problems(pf):
    return {json.loads(l)["problem_id"]: json.loads(l) for l in open(pf, encoding="utf-8") if l.strip()}


def files_of(src, k):
    """src: a directory holding <problem>__s<seed>.jsonl at any depth, or a glob with {k}."""
    if "{k}" in src:
        return sorted(glob.glob(src.format(k=k)))
    return sorted(glob.glob(os.path.join(src, "**", f"*__s{k}.jsonl"), recursive=True))


def rescore(h, recs, prob):
    pid = h["problem_id"]
    p = copy.deepcopy(h["problem"])
    p["witnesses_private"] = prob[pid]["witnesses_private"]
    p["objective"] = dict(prob[pid]["objective"])
    p["objective"].setdefault("q_scale", "linear")
    sc = episode_score([dict(h, problem=p)] + recs[1:])
    return {"S_B": sc["S_B"], "q_B": sc["q_B"], "feasible": bool(sc.get("feasible_B")), "wall_s": recs[-1].get("wall_s")}


def load(src, prob, seeds):
    """cells {(problem, seed): rescored} and the counts every table states."""
    cells = {}
    info = {"src": src, "files": 0, "footers": 0, "failed": [], "no_footer": [], "seed_mismatch": [], "duplicate": []}
    for k in seeds:
        for path in files_of(src, k):
            if os.path.basename(path).rsplit("__s", 1)[0] not in prob:
                continue
            info["files"] += 1
            for recs in read_log(path):
                h, foot = recs[0], recs[-1]
                key = (h["problem_id"], int(h["seed"]))
                tag = f"{key[0]}__s{key[1]}"
                if key[1] != k:
                    info["seed_mismatch"].append(path)
                elif foot.get("type") != "footer":
                    info["no_footer"].append(tag)
                elif foot.get("failed"):
                    info["footers"] += 1
                    info["failed"].append(tag)
                elif key in cells:
                    info["footers"] += 1
                    info["duplicate"].append(tag)
                else:
                    info["footers"] += 1
                    cells[key] = rescore(h, recs, prob)
    info["missing"] = [f"{p}__s{k}" for p in sorted(prob) for k in seeds if (p, k) not in cells]
    info["cells"] = len(cells)
    info["complete"] = not (info["missing"] or info["seed_mismatch"] or info["duplicate"])
    return cells, info


def require(infos):
    """Stop before any table when a line has a missing, unfinished, failed, duplicated or mislabelled cell."""
    bad = {lab: {k: i[k] for k in ("missing", "failed", "no_footer", "seed_mismatch", "duplicate") if i[k]}
           for lab, i in infos.items() if not i["complete"]}
    if bad:
        sys.exit("incomplete cells, no table written: " + json.dumps(bad))


def header(pf, infos, pairs=None):
    L = [f"Scored against `{pf}` (sha256 {sha256(pf)}): every episode rescored with this file's witnesses_private and "
         "objective (dopt.rescore score; T1pub linear), not the run-time footer score. No cell filled in."]
    L += [f"- {lab}: files {i['files']}, footers {i['footers']}, failed {len(i['failed'])}, cells used {i['cells']}"
          for lab, i in infos.items()]
    if pairs is not None:
        L.append(f"- pairs used: {pairs}")
    return L
