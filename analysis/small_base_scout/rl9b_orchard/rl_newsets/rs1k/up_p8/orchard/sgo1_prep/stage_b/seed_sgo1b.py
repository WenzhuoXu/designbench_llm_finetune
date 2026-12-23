"""seed_sgo1b.py SRC DST [--step N] [--reuse-gen] [--reuse-teacher] [--dry-run]: the sgo1b run dir DST (coordinator 12-22
20:35, 22:55) starts from a saved step N of sgo1 (SRC), or from merged_fcr1g17 with a fresh LoRA (--step 0).
  --step N   N >= 1: checkpoint SRC/ckpt_sgo/global_step_N when it is still on disk, else the Drive copy the run made
             (gdrive:dopt_backup/orchard/project/dopt_b1_9b/<SRC name>/ckpt_sgo/global_step_N, rclone copy); the tracker
             reads N. Default: SRC's newest checkpoint. N = 0: no checkpoint, no records (the stage starts from
             merged_fcr1g17 + fresh LoRA as sgo1 did).
  copied always: the run caches (fin_cache, fin_cache_t3, op1p_cache; keyed by design, method-free; no .lock files),
             START_USED.env/.sha1, .caches_seeded; for N >= 1 also sgo_sigma.json, update_mark.json, trigger.json, the
             records of steps <= N (sgo_records.jsonl, progress.jsonl, rollouts_sgo/step<k>, anchor_texts/step<k>).
             Each copied progress record gets "think_budget" by the pooled rule (one rate over all replies of the update:
             executed target turns + anchor replies, counts from the record's own target / anchor rates and the step's
             anchor_rows), the old value kept as "think_budget_sgo1"; records already carrying "think_budget_n" are kept.
  --reuse-gen      also copy rollout_cache/gpg_step{N+1}.pt when SRC has it (a generation of update N+1 made from
                   checkpoint N; the trainer then reuses it instead of generating). Off by default: only correct when the
                   method change leaves generation and the stored session values unchanged.
  --reuse-teacher  also copy rollout_cache/teacher_step{N+1}.pt (the teacher pass of that generation). Off by default:
                   only correct when the teacher's render x_T and scoring are unchanged.
Not copied: LOG.txt, logs/, DONE, STOP_REQUEST, ABORTED, FINAL_BACKUP.txt, ckpt_backed.list, phase_times_sgo1.*,
.stage_start. Refused when DST/ckpt_sgo or DST/SEEDED.json exists. Writes DST/SEEDED.json last."""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time

DRIVE = "gdrive:dopt_backup/orchard/project/dopt_b1_9b"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--step", type=int, default=None)
    ap.add_argument("--reuse-gen", action="store_true")
    ap.add_argument("--reuse-teacher", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    src, dst = a.src.rstrip("/"), a.dst.rstrip("/")
    newest = int(open(os.path.join(src, "ckpt_sgo", "latest_checkpointed_iteration.txt")).read().strip())
    K = newest if a.step is None else int(a.step)
    assert 0 <= K <= newest, f"step {K} not saved (newest {newest})"
    assert not os.path.exists(os.path.join(dst, "ckpt_sgo")), f"{dst}/ckpt_sgo exists"
    assert not os.path.exists(os.path.join(dst, "SEEDED.json")), f"{dst}/SEEDED.json exists"
    ck_local = os.path.join(src, "ckpt_sgo", f"global_step_{K}")
    ck_src = None
    if K >= 1:
        ck_src = ck_local if os.path.isdir(ck_local) else f"{DRIVE}/{os.path.basename(src)}/ckpt_sgo/global_step_{K}"
    recs, prog = {}, []
    if K >= 1:
        for ln in open(os.path.join(src, "sgo_records.jsonl")):
            r = json.loads(ln)
            recs[int(r["step"])] = (ln if ln.endswith("\n") else ln + "\n", r)
        last = {}
        for ln in open(os.path.join(src, "progress.jsonl")):
            r = json.loads(ln)
            if r.get("mode") == "gpg_sgo1" and int(r["step"]) <= K:
                last[int(r["step"])] = r
        for s in sorted(last):
            r = last[s]
            if "think_budget_n" not in r:
                n_a = int(recs[s][1]["anchor_rows"])
                n_t = int(r["rows"]) - n_a
                b_t = round(float(r["think_budget_target"]) * n_t)
                b_a = round(float(r["think_budget_anchor"]) * n_a)
                r["think_budget_sgo1"] = r["think_budget"]
                r["think_budget"] = (b_t + b_a) / (n_t + n_a)
                r["think_budget_n"] = [b_t + b_a, n_t + n_a]
                r["think_budget_recomputed"] = "seed_sgo1b.py (pooled rule, counts from the record's rates)"
            prog.append(r)
    rc = os.path.join(src, "rollout_cache")
    reuse = []
    if a.reuse_gen and os.path.exists(os.path.join(rc, f"gpg_step{K + 1}.pt")):
        reuse.append(f"gpg_step{K + 1}.pt")
    if a.reuse_teacher and os.path.exists(os.path.join(rc, f"teacher_step{K + 1}.pt")):
        reuse.append(f"teacher_step{K + 1}.pt")
    plan = {"src": src, "step": K, "newest": newest, "checkpoint": ck_src, "reuse": reuse,
            "progress": [{k: p.get(k) for k in ("step", "think_budget", "think_budget_sgo1", "think_budget_n")}
                         for p in prog], "records": sorted(s for s in recs if s <= K)}
    print(json.dumps(plan))
    if a.dry_run:
        return 0
    os.makedirs(dst, exist_ok=True)
    ign = shutil.ignore_patterns("*.lock", "__pycache__")
    for d in ("fin_cache", "fin_cache_t3", "op1p_cache"):
        if os.path.isdir(os.path.join(src, d)):
            shutil.copytree(os.path.join(src, d), os.path.join(dst, d), ignore=ign, dirs_exist_ok=True)
    for f in ("START_USED.env", "START_USED.sha1", ".caches_seeded"):
        if os.path.exists(os.path.join(src, f)):
            shutil.copy2(os.path.join(src, f), os.path.join(dst, f))
    if K >= 1:
        tgt = os.path.join(dst, "ckpt_sgo", f"global_step_{K}")
        if ck_src == ck_local:
            shutil.copytree(ck_local, tgt + ".tmp")
        else:
            subprocess.run(["rclone", "copy", ck_src, tgt + ".tmp"], check=True,
                           stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        assert os.listdir(tgt + ".tmp"), f"empty checkpoint copy from {ck_src}"
        os.replace(tgt + ".tmp", tgt)
        with open(os.path.join(dst, "ckpt_sgo", "latest_checkpointed_iteration.txt"), "w") as f:
            f.write(str(K))
        for f in ("sgo_sigma.json", "update_mark.json", "trigger.json"):
            if os.path.exists(os.path.join(src, f)):
                shutil.copy2(os.path.join(src, f), os.path.join(dst, f))
        for d in ("rollouts_sgo", "anchor_texts"):
            for s in range(1, K + 1):
                for nm in (f"step{s:05d}", f"step{s}.jsonl", f"step{s:05d}.jsonl"):
                    p = os.path.join(src, d, nm)
                    if os.path.isdir(p):
                        shutil.copytree(p, os.path.join(dst, d, nm), ignore=ign, dirs_exist_ok=True)
                    elif os.path.isfile(p):
                        os.makedirs(os.path.join(dst, d), exist_ok=True)
                        shutil.copy2(p, os.path.join(dst, d, nm))
        with open(os.path.join(dst, "sgo_records.jsonl"), "w") as f:
            for s in sorted(recs):
                if s <= K:
                    f.write(recs[s][0])
        with open(os.path.join(dst, "progress.jsonl"), "w") as f:
            for r in prog:
                f.write(json.dumps(r) + "\n")
    for nm in reuse:
        os.makedirs(os.path.join(dst, "rollout_cache"), exist_ok=True)
        shutil.copy2(os.path.join(rc, nm), os.path.join(dst, "rollout_cache", nm))
    plan["time"] = time.strftime("%F %T")
    with open(os.path.join(dst, "SEEDED.json.tmp"), "w") as f:
        json.dump(plan, f, indent=1)
    os.replace(os.path.join(dst, "SEEDED.json.tmp"), os.path.join(dst, "SEEDED.json"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
