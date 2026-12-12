# Chain USR1 boundary repair (coordinator 12-12, after the 06:41 boundary of job 184958)

Status: installed with the owner's approval on 12-12.
- 09:46: helper, stages 73 and 74 (+ step2 copies and MD5SUMS_s2 line), chain_v3.sh.
- 09:59: stage 72 (+ copy and line), after it ended rc=0 at 09:56.
- 09:59:59: successor 185438 replaced by 185460 (afterany:185083). Slurm's stored script of 185460 has md5 9311c9a9, the
  repaired chain_v3.sh.
- Stage 73 started at 09:56:19 from the new file.

## What failed at 06:41 (job 184958)

- **Chain side** (`chain_v3.sh`): the USR1 trap ends the chain's `wait` with 138 while the stage is still running. The
  chain then wrote `72.failed rc=138` and started stages 73 and 74.
- **Stage side** (`stop_ep` of stage 72): it sent TERM, then KILL, to the stage's process group. torchrun's four training
  processes each run in a session of their own, so they were outside that group.
  - The driver died at once, so the 400 s wait ended at once, and torchrun was killed about 1 s after the TERM.
  - The training processes trained on without a parent until the job ended at 06:52: step_00430 at 06:48:52, then a
    half-written step_00440.tmp.
  - They held the GPUs, and stage 74 aborted on them.

## Files (all installed by `install.sh`: temp name + mv, never in place)

| file | change | who reads it |
|---|---|---|
| `dopt_sft/code/usr1_boundary.sh` (new) | `ub_stop_tree`, `ub_fix_marker` and `ub_guard`; details below | sourced by stages 72-74 at their start |
| `dopt_sft/stages/72_lab27s2_train_9b.sh` (+ `lab27/step2` copy, MD5SUMS_s2 line) | sources the helper; `stop_ep` = `ub_stop_tree`; marker fix in the USR1 handler; guard as first line | the chain, when it starts the stage; **deferred while 72 runs** (install.sh skips the running stage; run it again after 72 ends) |
| `dopt_sft/stages/73_evallab27s2_9b.sh` (+ copy, MD5SUMS_s2 line) | same | the chain, when it starts 73 (after 72) |
| `dopt_sft/stages/74_lab27r3_9b.sh` (+ copy) | same | the chain, when it starts 74 |
| `dopt_sft/chain_v3.sh` | details below | the next `sbatch` of a successor only |

What `usr1_boundary.sh` provides:
- **`ub_stop_tree`**: records every descendant of the stage's work by parent pid before the first signal, and re-reads
  them every 5 s, so processes in sessions of their own stay known after their parent dies.
  1. TERM to the work (its own stop path).
  2. After it ends, or after 300 s: TERM to everything still alive.
  3. 60 s later: KILL.
  4. Then wait until no process of ours holds a GPU of this job (KILL after 30 s).
  It returns, and the stage exits 75 or 0, only when all of them are gone: at most about 8 min, inside the 10 min between
  USR1 and the time limit.
- **`ub_fix_marker`**: turns this boundary's `rc=138` marker into `rc=75`, which every chain job clears at its start.
- **`ub_guard`**: on any stage start after this job's USR1, waits for the interrupted stage to end, fixes its marker, and
  exits 75. The chain then ends and starts nothing further.

What `chain_v3.sh` changes:
- It waits on the stage again until it has really exited.
- After USR1, any rc counts as resumable: no `.failed` marker, and the chain ends.
- It starts no stage after USR1.
- It clears `rc=138` markers at start, as it does `rc=75` markers.

Not read in place by anything running:
- The running chain 185083 executes slurm's stored copy (`/var/spool/slurmd/job185083/slurm_script`, seen in `ps` on the
  node). It never reads `dopt_sft/chain_v3.sh`.
- Stage 72 (running since 07:09) keeps its file. Its replacement is deferred until it has ended.
- Stage 72 checked MD5SUMS_s2 at 07:09 and does not read it again.

## How the repair reaches the next boundary (job 185083 ends 12-13 about 06:52; USR1 about 06:42)

The boundary itself is handled by **185083's stored old chain code**. Nothing can change that copy. The repair works around
it from the stage side.

1. **Stage running at the boundary.** This is 73, 74, or 72 only if it has been rerun, and each of them carries the new
   stop. Its USR1 handler:
   - fixes its own marker;
   - ends every process of its work, including torchrun's training processes;
   - exits 75 only when no process of ours holds a GPU.
2. **What the old chain does next.** It writes `rc=138` at USR1 and starts the next runnable stage. If that stage is 73
   or 74, `ub_guard` waits for the interrupted stage to end, turns its marker into `rc=75` and exits 75, and the chain
   ends. If no stage is runnable, the chain idles and the interrupted stage's own handler fixes its marker.
3. **Successor, `install.sh --replace-successor`.** It cancels the pending successor 185438, for which slurm holds the
   old chain script, and submits the repaired `chain_v3.sh` with the same dependency (`afterany:185083`).
   - At its start (12-13 about 06:52) the new successor clears any `rc=75` or `rc=138` marker of this boundary, so the
     stopped stage reruns and resumes from its checkpoints.
   - Its own boundary (12-14) runs the repaired chain.
   - Without the replacement, 185438 runs the old code. It clears only `rc=75` markers, which the stage-side repair
     produces, and its own boundary on 12-14 again depends on the stage side.
   - Cost of replacing: the new job loses the queue age 185438 has gathered since 12-12 06:52.

Stages added to the chain later need two lines at their start, until every chain job runs the repaired `chain_v3.sh`
(from the replaced successor on):
- `. $CHAIN_DIR/code/usr1_boundary.sh` and `ub_guard <name>`;
- `ub_stop_tree <name> $EP` as their stop.
