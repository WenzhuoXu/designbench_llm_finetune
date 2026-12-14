# Orchard recovery and restart, 2026-12-14

Scope: method and data only. All times are the Orchard clock (EST) of 2026-12-14.

## 1. State now (13:20)

- Chain job **186248** (orchard-community-4, 4 H100, 64 CPUs, 24 h, started 12:28:56; successor **186350** queued by
  dependency) runs **stage 94** = lab27 step 7 training from its beginning: 9,120 rows, 570 steps of 16, init cs3
  (`adapters/run3/final`, sha1 072eadbc1d5d2c8d522f425108648031b1445b63). Stage start 13:01:38; kernel compile until
  13:08:30; step 10 at 13:19 (steps 9 and 10: 24 s each, the lost run's step 73: 26 s); four GPUs at 100 %,
  peak 59-63 GiB. At 24-45 s a step the training ends between about 17:00 and 20:00.
- Installed behind it, in `dopt_sft/stages`: `95_evallab27s7_9b`, `96_t4d1c2_9b`, `97_evalt4d1c2_9b`, `98_rs1k_9b`,
  `99_evalrs1k_9b` (13:01:38 and 13:15:36). The old chain path was used; no chain job was signalled or cancelled.
- drc GPUs 0-3 are RTX 4000 Ada, 20 GB each (read 12:3x: 0 %, 18 MiB). Step-7 training peaks at 58.8-62.8 GiB per GPU
  and the measurement serves the 9B at 131,072 tokens of context, so no stage of the queue fits there; drc ran the
  CPU row rebuild only. GPU 4 was not touched.

## 2. Inventory: what was found, where a copy exists, checks

Gone from `/project/community/wxu2` at 12:26: `cache`, `chain_boundary_20261212`, `dopt`, `dopt_b1`, `dopt_b1_9b`
(only `lab27/step7/LOG.txt` left), `dopt_sft`. Standing: `envs/kshot`, `envs/verl`, `images`, `hf` (9B snapshot
c2022362, 27B), `hf_home`, `repo_verl`, `env_backup/20261203`, `t4rev2`, the owner's other directories. The file system's
use fell from 5.6T (12:26) to 5.4T (12:35): the deletion was still running somewhere at that time.

| piece | restored from | check |
|---|---|---|
| chain script `chain_v3.sh` | `scontrol write batch_script 186248` | md5 9311c9a9 = git |
| `dopt_sft/code` (usr1_boundary.sh and 3 more) | Drive `orchard/project/dopt_b1_9b/wipe_20261213/code_adapters_20261213.tar` | usr1_boundary.sh md5 4ca57023 = git |
| lab27 tree of 12-13 (step2-4, r4, scorer; 528 files, 9.5G; without `run*`, `r5`) | Drive `.../wipe_20261213/lab27_20261213.tar` | step2 `MD5SUMS_s2` ok (71 files) |
| `harness`, `impl`, `rl9beval_orch` (2.6G, no adapters) | the code tar of 12-13 | harness COMMIT 55159df |
| cs3 adapter `adapters/run3/final` | Drive `drc/home/dopt_9b/run3/final` | sha1 072eadbc... = drc's copy |
| `lab27/r5` (201 files), `lab27/step5` (297), `s6_xfer`, `s6fill`, `t1c/xfer_drive`, `step6/work/keep` | Drive `orchard/home/lab27r5/r5`, `lab27s5/full`, `lab27/s6_xfer`, `lab27/s6_fill`, `lab27/t1c_xfer`, `lab27s6/keep` | r5 registry 064d226e; MANIFEST of t1c_xfer ok |
| `lab27/t1c/harness_t1c` (166 files) | rebuilt from `r5/harness_r5` + git T1pub family (setup_t1c_orch.sh's steps) | env.py 994a1c73, COMMIT 55159df |
| step-7 scripts, data, `measure_orch_lab27s7.sh` | git (`lab27_step7`), install_s7.sh's steps | `MD5SUMS_s7` written 12:53:42; held-out 0e77b22a, states_x237 a0e02660 |
| units of the T1pub collections (`C/`, `done/`) | Drive `lab27/orchard_t1c`, `lab27/drc_t1c` (to drc) | 375 of 375 and 237 of 237 states complete; Orchard's 114 units of states 7180-7236 are there |
| step-6 rows | rebuilt on drc from the units + `rows_s5.jsonl` (8,024 lines, sha1 0fafc2e2 = its list) | **SHA1SUMS identical to the lost run's** (Drive `lab27s6/keep/SHA1SUMS`): 8,676 lines, sha1 2aac557b... |
| step-7 rows | rebuilt on drc (score 237 states without solves: 26 both-rule, 103 either; screen 149 -> 118 -> 117 -> 111) | 9,120 lines = 8,676 + 4 x 111, sha1 f803116ebff407c00af2d6d2a6860ba07ec9d32a; the lost run also had 570 steps; no sha1 of its rows exists |
| solver bundle `dopt/solvers` (4.8G, 120,504 files) | Drive `trace/scratch/dopt/bundle` (two tars), `setup.sh`; `env_pinned.sh`, `bin/python_pinned` from drc | sha256 dc7103a8 / b7e2d4f8 ok; env.sh 471d08c2, env_pinned.sh 1aa36070, python_pinned 704e9f54 = drc's; python 3.11.18, numpy 2.4.6, ngspice 44.2 |
| T1pub stack `lab27/t1c/stack` (3,204 files), `data/train.jsonl`, pool2, state lists | drc -> Drive `recovery_20261214/t1c_up` (stack tgz 5ccd3b08, train 09e6aa46); `t1c_xfer` | `MD5SUMS_stack` ok; pool2 706 prefixes cc90a624 |
| `cache/home_r3b` | copies of `~/.triton`, `~/.nv/ComputeCache`, `~/.cache/flashinfer` (install_r3b.sh's step) | `.seeded` written 13:06:07 |
| `merged_run3` (18.0 GiB, 17 files) | Drive `trace/scratch/dopt/b1/merged_run3` | passes its `SHA1SUMS`; the five weight-file lines equal Orchard's list of record (`rl9beval/expected/merged_run3.SHA1SUMS`); MERGE.json adapter sha1 072eadbc |
| `t4d1c/ckpt_gpg/global_step_17` (2.1 GB) | Drive `orchard/project/dopt_b1_9b/t4d1c` | rclone check ok; data.pt md5 d07fb3d9 |
| `t4d1c_eval` (step 18's 30 held-out episodes, tables, converted adapter) | Drive `orchard/project/dopt_b1_9b/t4d1c_eval` | rclone check ok; 30 episodes |
| `lab27/r5work/pool`, `pool_r3h_9b` | Drive `orchard/home/lab27r5/pool`, `trace/scratch/dopt/b1/pool_r3h_9b` | rclone check ok |
| `impl_rs1`, `impl_t4d1`, `impl_rs1k` | git (`rl_newsets`, `rs1k/installed`) | MD5SUMS pass; list md5 t4d1 83822e56, rs1k d908e55a = record |
| `harness_rs1`, `rs1_prep/HARNESS_RS1.md5` | copy of `harness_t1c` (install_rs1.sh step 2) | 71 files equal |
| `rs1_prep/measure_orch_rs1.sh` | step 5's script through make_measure_s6.sh and make_measure_rs1.sh | md5 6c72dd0e = record; `MD5SUMS_evalk` 23695641 = record |
| held-out files, cs3's stored episodes (`rs1_prep/heldout`, `start_ref/cs3`) | step 7 / step 5 data; T3 list from trace `dopt/data/families/v4.1/T3/heldout_ref20261213.jsonl` | 0e77b22a / 6b967bd3 / 3616ee6f; 72 episodes cover the files |
| `pool_rs1` | make_pool_rs1.py on the restored sources | 1,199 prefixes, sha1 20892ee96f89... = record |
| `t4d1_prep/kit`, quadprog 0.1.14 | kit files from the main checkout (`analysis/stdeval_eval_20261210/fin_new/code`); wheel from PyPI | KIT.md5 md5 ef7d6afe = record; wheel sha256 a0985185 = record; finisher imports |
| `pool_t4d1` | make_pool_t4d1.py on `r5work/pool` | 3,177 prefixes, sha1 58c8e09b5813...; `t4d1_prep/SPEC.env` md5 7882dff8 = the installed file's |
| `dopt/data/families/v4/T3` | Drive `orchard/community/dopt/data/families/v4/T3` | rclone check ok |
| stages 97, 98, 99 | git copies of the installed files | md5 51b1a237, e9dac05b, a5790f47 = record |

## 3. The t4d1c continuation from global_step_17: what its resume needed changed

1. `96_t4d1c2_9b.sh`: `FROM=18` -> `FROM=17` and one comment line (installed md5 de16b61d; git copy 2d1eafd8). The
   progress window stays 12 updates (`DOPT_B1_PR_WINDOW=12`); everything else is the installed text.
2. `t4d1c/ckpt_gpg/latest_checkpointed_iteration.txt` = 17 (written; the lost file said 18).
3. `t4d1c/progress.jsonl` = the Drive copy's records of steps 1-17 (the Drive file has 18; kept as
   `progress.jsonl.drive`). Update 18 is run again and writes its own record.
4. `t4d1_prep/eval_t4d1c2.sh` (stage 97): the second table's reference is pinned to stage 92's stored step-18 episodes
   (`REF2=t4d1cg18`, three changed lines, md5 3798896a). Step 17 has no stored held-out episodes; with
   `CONT_FROM` = 17 the unchanged script would look for a `g17` folder. `MD5SUMS_stage_c2` was written again; its
   eval_t4d1c2.sh line is the only one that differs from the installed list.
5. Run-state files that were lost and were written again:
   - `QUOTAS.json`: the counts of record (repair 5, post 12, sheets 23, bare 24; fixed/learner [3,2] [6,6] [12,11]
     [12,12]), recomputed with quotas_t4d1.py's formulas on the rebuilt pool report (r_rep .0776, share_post .1707,
     n_post share 10 / floor 12). `p_contrast_rep` came from rs1's training log, which is lost: not recomputed (null).
   - `adv_scale.json`: the stage's seed file (T4|repair 1.466, `steps` empty). The lost file held the running
     per-cell range after 18 updates (EMA, beta 0.2). Effect: T4|repair is divided by rs1's seed range again and
     T4|improve takes its own range of the first update with 12 contrast rows; after 10 updates the seed's weight
     is 0.8^10 = 11 %. The first updates of the continuation therefore scale their return term differently from
     the lost run's updates 17-18.
   - `trigger.json`: mode gpg (the record of update 1's rate is lost).
   - `DONE` (stage 91's stop marker), `rs1/DONE` (the marker stage 96 reads).
   - `fin_cache`: empty. Finishes are computed again on the node's CPUs during generation.

## 4. Lost for good, and what it changes

| lost | copy | consequence |
|---|---|---|
| `t4d1c/ckpt_gpg/global_step_18` | none as a veRL checkpoint; its converted LoRA (`t4d1c_eval/adapter_step18`, sha1 71c0c9b9...) and its 30 held-out episodes are on Drive and restored | update 18 is run again from step 17 with new rollouts; stage 97's second table compares the final model with the lost step 18's episodes |
| `t4d1c/adv_scale.json`, `fin_cache`, `rollouts_gpg`, `logs`, original `QUOTAS.json`, `trigger.json`, `phase_times_u1.txt` | none | section 3, item 5; the per-update metric lines of updates 1-18 other than `progress.jsonl` are gone |
| lab27 step 7's first 73 steps (run ended 11:29:19 with rc 1 when its files vanished) | none | training restarted at step 0 at 13:01:38; 73 steps are redone (about half an hour at the lost run's 26 s a step) |
| the step-7 collection's units | all on Drive | nothing lost: 237 of 237 states complete |
| step-7 kernel caches (TileLang, triton) | none | compiled again, 13:02-13:08:30 |
| `rs1` run directory | checkpoints 1-8 and `progress.jsonl` on Drive (`orchard/project/dopt_b1_9b/rs1`); logs none | rs1's log values (for example p_contrast,rep) cannot be read again |
| `t4d1` (the stopped rs1-start run, no finished update) | none | none for the queue |
| `t4d1_score` (CPU finishes of the held-out scorer) | none | computed again in stage 97 |
| chain log and stage logs of 12-14 before 12:28 | none (the Drive tar ends 12-13) | the record of the morning's stages is what the sessions' pages quote |

Not restored and not needed by stages 94-99 (on Drive unless noted; presence on Drive not re-checked today except by
listing): the lab27 round run directories (`run*`), step 6's final adapter (`orchard/home/lab27s6/keep/final`) and
checkpoints, the unit run directories on Orchard, the other adapters of the code tar, `dopt/data` (Drive
`orchard/community/dopt`, 47 G), the 27B run `dopt_b1` (Drive `orchard/project/dopt_b1`), the cap* record tars
(`wipe_20261213`), `cache/vllm` and `cache/xdg` (made empty), the old `dopt_sft/stages` and logs up to 12-13 (in the
code tar; not extracted, so no old stage without a `.done` marker can run).

## 5. Where the stack lives now and how it is protected

`$HOME` (`/home/wxu2`) was at 79.2 % of its 25 G quota (about 5 G free) at 12:3x, so only the chain directory,
scripts and one small tar are there; models, rows, pools and checkpoints were rebuilt in place on
`/project/community/wxu2`, each with a Drive copy.

- `$HOME/dopt_stack/dopt_sft` = the chain directory (chain_v3.sh, `stages/`, `logs/`, `code/`, LOG.txt), reached
  through the symlink `/project/community/wxu2/dopt_sft`; `$HOME/dopt_stack/chain_boundary_20261212` likewise
  (symlinks made 12:27:21). After another sweep the directory is intact and two `ln -s` put the paths back.
- `$HOME/dopt_stack/src` = the uploaded stage sources and the recovery scripts (`src/recovery`, copies in `orchard/`
  beside this page).
- `$HOME/dopt_stack/backup/stack_small_20261214_1318.tar` (423,577,600 bytes, 1,640 entries, md5 c277eee6...) =
  Drive `recovery_20261214/stack_small_20261214_1318.tar` (check ok 13:17:21): `rs1_prep`, `t4d1_prep` (kit, wheel,
  site), the four impl trees, both harness copies, `pool_rs1`, `pool_t4d1`, the t4d1c run-state files, step 7's
  scripts and data, the T1pub harness and train file, `env_pinned.sh`, `python_pinned`, the T3 files, the chain
  directory and `~/bin/gbk.sh`.
- Drive, new today under `recovery_20261214/`: `lab27/step6/work/rows`, `lab27/step7/work/rows`, `lab27/s6/score`,
  `lab27/s7/score`, `t1c_up/` (stack tgz, train file), `lab27/step7/ckpt/step_N` (below), the tar above.
- Drive pushes from the rebuilt stack work: gbk.sh `check=ok` at 13:17:21 (tar) and 13:17:29 (checkpoint).
- Stage 94 pushes only at its end (`orchard/home/lab27s7/keep`, `rows`). Beside it now runs
  `s7_ckpt_backup_loop.sh` (under the chain job, reads only): every complete checkpoint at a multiple of 50 steps
  goes to Drive `recovery_20261214/lab27/step7/ckpt/step_N`; `s7_keep_home_copy.sh` copies the finished `keep/`
  (final adapter, about 0.7 G) to `$HOME/dopt_stack/backup/lab27s7_keep`.
- Stages 96 and 98 back up every update's checkpoint and `progress.jsonl` to Drive
  (`orchard/project/dopt_b1_9b/t4d1c`, `.../rs1k`; ckpt_backup_loop.sh, unchanged). The first push of the
  continuation replaces Drive's 18-record `t4d1c/progress.jsonl`; that file is kept as `t4d1c/progress.jsonl.drive`
  and in the tar.
- **The rclone Drive authorisation expires about 21:30 tonight.** Everything this recovery pulled from Drive was
  pulled by 13:15. After the expiry the stages' Drive pushes fail until the owner renews it; what the stages write
  after that exists only on `/project/community` (and step 7's `keep/` in `$HOME`).

Restore order after another sweep (each script skips what exists): the two symlinks; `93r_restore_9b.sh` (tars and
Drive copies, rows from `recovery_20261214/lab27`); `solvers_dl.sh`, `solvers_unpack.sh`; `restore2_t1c.sh`;
`restore3_pulls.sh`; `restore4_9699.sh` (or the tar); run under `srun --overlap --jobid <chain job>` on the node.

## 6. Files created by this session

Orchard `$HOME/dopt_stack/`: `dopt_sft/` (chain directory; `stages/93r_restore_9b.sh` + `.done`, stages 94-99),
`chain_boundary_20261212/`, `src/{lab27_step7, t1pub_orch_up, chain_boundary_20261212, rl_newsets, rs1k, kit_src,
lab27_step6, t3ref, recovery}`, `stage_build/` (the four stage files as installed), `markers/`, `backup/`,
`RECOVERY_LOG.txt`, the `*.out` / `*.err` / `*.log` files of the scripts, `s7_ckpt_backed.list`, `tar_code_dir/`.
Orchard `/project/community/wxu2/`: the symlinks `dopt_sft`, `chain_boundary_20261212`; `dopt/{bundle_dl, solvers,
data/families/v4/T3}`; `cache/{home_r3b, vllm, xdg}`; `dopt_b1_9b/` with everything in section 2, `rs1/{DONE,
RECOVERY_NOTE.txt}` and the run directory `t4d1c`. Moved, not deleted: the leftover `lab27/step7/LOG.txt` ->
`LOG.txt.lost_run_20261214`; the first run's `93r_restore_9b.failed` marker -> `dopt_sft/logs/`.
drc `/storage/wxu/recov_20261214/` (job j3655, CPU only): `rebuild_rows.sh`, the pulled units, `s6/`, `s7/`, logs.
Drive: `recovery_20261214/` (section 5). Local scratch: a copy of the T3 held-out list in transit from trace.
Nothing was deleted on Orchard, drc or Drive; the rclone configuration was not touched.

## 7. Times

| time | step |
|---|---|
| 12:26-12:35 | inventory of `/project/community/wxu2`, `$HOME`, Drive, drc |
| 12:27:21 | chain directory in `$HOME/dopt_stack`, symlinks at the old paths; chain_v3.sh from the job's batch script |
| 12:28:56 | chain job 186248 starts on orchard-community-4 (successor of 185745), queues 186350 |
| 12:34:11 | drc: row rebuild starts; 12:49:43 units pulled; 12:55:02 step-6 rows identical; 12:56:52 step-7 rows; 12:59:03 on Drive |
| 12:38:36 | stage `93r_restore_9b` installed; 12:38:56 start |
| 12:45:30 | stage 93r ends rc 4: tar cannot extract `dopt_sft/code` through the symlink into `$HOME`; 12:51:56 the directory is extracted beside and copied in; 12:52:30 the chain runs 93r again |
| 13:01:38 | stage 93r END rc 0 (rows pulled, sha1 lists equal, stages 94 / 95 installed); **stage 94 START** |
| 13:03:47 | solver bundle unpacked and checked (started 12:43:28) |
| 13:03:53-13:08:37 | Drive pulls for stages 96-99 (step-17 checkpoint, t4d1c_eval, pools, merged_run3) |
| 13:05:42-13:06:07 | T1pub stack, pool2, state lists, `cache/home_r3b` |
| 13:11 | step 1 of 570 logged; 13:19 step 10 |
| 13:14:21-13:15:08 | harness_rs1, impl trees, held-out files, measure script, both pools, kit, t4d1c run directory |
| 13:15:36 | stages 96-99 installed |
| 13:17:21 | stack tar on Drive and in `$HOME`; 13:17:29 first step-7 checkpoint push |

## 8. Follow-ups (not done here)

- Renewal of the rclone Drive authorisation before about 21:30 (the owner's action).
- The 27B run (`dopt_b1`), `dopt/data` beyond the T3 files, and the cap* records are not back on Orchard.
- What removed the directories of `/project/community/wxu2` on 12-14 11:29-11:37, and whether it repeats, is not known.

## 9. Second wave, 15:35-15:43 (added 16:20)

**What it took.** At 15:52 `/project/community/wxu2` held only `cache`, `dopt`, `dopt_b1_9b` and the two symlinks: every
entry rebuilt after 12:27 stood (merged_run3 complete against its SHA1SUMS list, old file times included), every entry
that had survived the first wave was gone. Names present at 12:26 and gone at 15:52: `echo_edit`, `env_backup`,
`envkit_chain`, `envs`, `ext_report_20261210`, `hardslice`, `hf`, `hf_home`, `hold`, `images`, `kshot3`,
`kshot3_check`, `kshot4`, `kshot5`, `lab27_r3b_20261212`, `planner1`, `repo_kshot3`, `repo_kshot3c`, `repo_kshot4`,
`repo_kshot5`, `repo_verl`, `t4rev2`, `wenwenw`, `xfer_orchard`. The file system's use went 3.1T (15:52) -> 2.9T (16:16).

**Effect on the chain.** Stage 94 ended at 15:35:09 at step 339 of 570 (trainer rc 135, stage rc 24); 95-99 failed in
43 s (95 / 97 / 99 rc 3: the stage before had not finished; 96 / 98 rc 6: `envs/verl` gone). GPUs idle 15:35:09-16:09:49.

| piece | restored from | where | check |
|---|---|---|---|
| `envs/kshot` (7.9G), `envs/verl` (991M), `repo_verl` (72M), env build files, flash-attn wheel | Drive `orchard/community/env_backup/20261203` by `~/envkit/restore_envs.sh` (unchanged), on the node, 15:53:43-16:08:22 (879 s) | old paths | archive `MD5SUMS` ok; kshot: torch 2.13.0+cu130, vllm 0.29.0, peft 0.21.0, transformers 5.17.0, tilelang 0.1.12, fla 0.5.2, 4 GPUs seen; verl: TransferQueue 0.1.11, veRL commit 4f8f090a |
| Qwen3.5-9B base, revision c2022362 (15 files, 19G) | HF hub, `hf download --cache-dir` from a throwaway venv in node `/tmp`, 15:55:26-15:56:49 | `hf/models--Qwen--Qwen3.5-9B/snapshots/c2022362...` (hub layout) | sha256 of every LFS blob equals its blob name (15:58:31) |
| `hf_home` | made empty | old path | its earlier content was not recorded; stage 94 runs with it empty |
| env archive set (3.7G) | copy of the node's download | `env_backup/20261203` (use: `restore_envs.sh --from`) and node `/tmp/env_restore_186248` | `MD5SUMS` ok 16:14:13 |

Not restored (no stage of 94-99 reads them): `images` (dopt_b1 sqsh; Drive `trace/group/envimg`), the 27B base,
`t4rev2`, `envkit_chain`, and the other names of the list above.

**Chain.** No job was signalled. Stage `93s_wait_restore_w2_9b` (waits for a marker file, no GPU) was installed at
15:56:30 and started 15:57:19, which kept job 186248 from its 60-minute idle exit. `w2_ready.sh` (16:09:34, on the
node) checked the imports above, the base, the newest complete checkpoint, that no GPU process and no GPU memory of
ours was left (0 MiB on all four), moved the six `.failed` markers of 94-99 to `dopt_sft/logs/*.failed.wave2_1609xx`
and wrote the marker. 93s END rc 0 16:09:49; **stage 94 START 16:09:49, resumed from `step_00330`** (complete on disk;
also pushed to Drive 15:58:17, `recovery_20261214/lab27/step7/ckpt/step_00330`, check ok). Step 339 of the resumed run
repeats the lost run's step 339 (loss .6119 against .6121, per-token .6812 in both). Step 342 at 16:16; checkpoint
`step_00340` complete; four GPUs 100 %, 61-68 GiB. 228 steps at the run's 26 s a step: end about 17:55, then the
adapter's Drive push and stages 95-99. Stage 96 had already written `t4d1c/CONT_FROM` (17) and renamed `DONE` to
`DONE_step17` at 15:35:18; on its next start it continues from step 17 as set up. `rs1k/` holds stage 98's first
start files (START_USED, adv_scale seed).

**Protection.** The checkpoint loop (every 50th step to Drive) and the watcher for the final adapter were started
again at 16:10:22. Envs: Drive, plus the archive set on `/project/community` and in node `/tmp`. Base model: HF hub
(83 s). After the Drive authorisation expires (about 21:30) the env restore depends on those two off-Drive copies;
`$HOME` (20.7 G of 25 G) cannot hold the 3.7 G set beside the step-7 adapter copy.

Files created in this wave: `$HOME/dopt_stack/src/recovery/{w2_hf_dl.sh, 93s_wait_restore_w2_9b.sh, w2_ready.sh}`,
`dopt_sft/stages/93s_wait_restore_w2_9b.sh` (+ `.done`), `$HOME/dopt_stack/wave2/*.out`,
`$HOME/dopt_stack/markers/w2_ready`, node `/tmp/wxu2_hfdl_venv`, `/tmp/wxu2_hfdl_home`, `/tmp/env_restore_186248`;
on community `envs`, `repo_verl`, `hf`, `hf_home`, `env_backup/20261203`. Nothing was deleted.
