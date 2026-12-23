"""seed_sgo1b.py SRC DST [--dry-run]: the sgo1b run dir DST (coordinator 12-22 20:35) resumes sgo1 (SRC) from its newest
saved checkpoint K. Copies: ckpt_sgo/global_step_K and the tracker (K), the run caches (fin_cache, fin_cache_t3, op1p_cache,
without .lock files), rollout_cache (a cached generation of update K+1 is reused by the trainer's resume), rollouts_sgo,
anchor_texts, sgo_sigma.json, update_mark.json, trigger.json, START_USED.env/.sha1, .caches_seeded; sgo_records.jsonl and
progress.jsonl records of steps <= K. In each copied progress record "think_budget" is recomputed by the sgo1b rule (one
rate over all replies of the update: executed target turns + anchor replies, the counts from the record's own target and
anchor rates; anchor_rows from the step's sgo_records line), the old value kept as "think_budget_sgo1". Not copied: LOG.txt,
logs/, DONE, STOP_REQUEST, ABORTED, FINAL_BACKUP.txt, ckpt_backed.list, phase_times_sgo1.*, .stage_start.
Refused when DST/ckpt_sgo exists or SRC has no checkpoint. Writes DST/SEEDED.json last."""
import json
import os
import shutil
import sys
import time


def main():
    src, dst = sys.argv[1], sys.argv[2]
    dry = "--dry-run" in sys.argv
    trk = os.path.join(src, "ckpt_sgo", "latest_checkpointed_iteration.txt")
    K = int(open(trk).read().strip())
    ck = os.path.join(src, "ckpt_sgo", f"global_step_{K}")
    assert K >= 1 and os.path.isdir(ck), f"no checkpoint {ck}"
    assert not os.path.exists(os.path.join(dst, "ckpt_sgo")), f"{dst}/ckpt_sgo exists"
    recs = {}
    for ln in open(os.path.join(src, "sgo_records.jsonl")):
        r = json.loads(ln)
        recs[int(r["step"])] = (ln, r)
    prog = []
    for ln in open(os.path.join(src, "progress.jsonl")):
        r = json.loads(ln)
        if r.get("mode") != "gpg_sgo1" or int(r["step"]) > K:
            continue
        n_a = int(recs[int(r["step"])][1]["anchor_rows"])
        n_t = int(r["rows"]) - n_a
        b_t = round(float(r["think_budget_target"]) * n_t)
        b_a = round(float(r["think_budget_anchor"]) * n_a)
        r["think_budget_sgo1"] = r["think_budget"]
        r["think_budget"] = (b_t + b_a) / (n_t + n_a)
        r["think_budget_n"] = [b_t + b_a, n_t + n_a]
        r["think_budget_recomputed"] = "seed_sgo1b.py (sgo1b rule, counts from the record's rates)"
        prog.append(r)
    plan = {"K": K, "progress": [{k: p[k] for k in ("step", "think_budget", "think_budget_sgo1", "think_budget_n")}
                                 for p in prog],
            "records": sorted(s for s in recs if s <= K)}
    print(json.dumps(plan))
    if dry:
        return 0
    os.makedirs(dst, exist_ok=True)
    ign = shutil.ignore_patterns("*.lock", "__pycache__")
    shutil.copytree(ck, os.path.join(dst, "ckpt_sgo", f"global_step_{K}"))
    with open(os.path.join(dst, "ckpt_sgo", "latest_checkpointed_iteration.txt"), "w") as f:
        f.write(str(K))
    for d in ("fin_cache", "fin_cache_t3", "op1p_cache", "rollout_cache", "rollouts_sgo", "anchor_texts"):
        if os.path.isdir(os.path.join(src, d)):
            shutil.copytree(os.path.join(src, d), os.path.join(dst, d), ignore=ign, dirs_exist_ok=True)
    for f in ("sgo_sigma.json", "update_mark.json", "trigger.json", "START_USED.env", "START_USED.sha1", ".caches_seeded"):
        if os.path.exists(os.path.join(src, f)):
            shutil.copy2(os.path.join(src, f), os.path.join(dst, f))
    with open(os.path.join(dst, "sgo_records.jsonl"), "w") as f:
        for s in sorted(recs):
            if s <= K:
                f.write(recs[s][0] if recs[s][0].endswith("\n") else recs[s][0] + "\n")
    with open(os.path.join(dst, "progress.jsonl"), "w") as f:
        for r in prog:
            f.write(json.dumps(r) + "\n")
    plan.update(src=src, time=time.strftime("%F %T"))
    with open(os.path.join(dst, "SEEDED.json.tmp"), "w") as f:
        json.dump(plan, f, indent=1)
    os.replace(os.path.join(dst, "SEEDED.json.tmp"), os.path.join(dst, "SEEDED.json"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
