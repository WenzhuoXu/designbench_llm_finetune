# Orchard dopt_b1_9b before the wipe (coordinator 12-13 04:1x)

Sizes are MB from du on 12-13 04:10-04:20.

## Needed to continue lab27 and not on Drive before today

All of these are now on Drive. Each tarball passed gbk's md5 check, and the cluster copies are kept.
Drive location: gdrive:dopt_backup/orchard/project/dopt_b1_9b/wipe_20261213/.

### lab27_20261213.tar (17,129 MB, list in lab27_20261213.list)

| item | MB |
|---|---|
| round 1-4 collections: lab27/run, run2, run3, run4 | 2407 + 2652 + 608 + 692 |
| run_drc, run2_drc, run3_drc | 272 + 67 + 115 |
| rows: step2/3/4 work/rows | 2094 + 2157 + 2210 |
| step2/3/4 score_r2/r3/r4 | 1225 + 337 + 317 |
| dry runs | 485 + 65 |
| score_interim_1211_1420 | 559 |
| r4work/pool_src + draw summary + logs | 171 |

Also in this tarball, each about 1 MB or less:
- r5 including harness_r5;
- r4, the uploads, tools, logs;
- every lab27 script, the states_lab27*.jsonl files and the MD5SUMS files;
- the step directories' scripts, configs, repos and trainer logs.

### code_adapters_20261213.tar (5,995 MB)

| item | MB |
|---|---|
| eval adapters cap2_step44 / cap3_step68 / cap4v_step86 (rl9beval_orch/drc/rl9beval/adapters) | 1982 |
| cap1_step20 adapter (cap5fv_prep/adapters) | 661 |
| rl9beval_orch without merged copies: drc/meas, meas_r2, meas_r3, meas_cs3_s12, meas_rl9b_cap20_s3/44/68/86, repo_meas*, code | ~3,000 |
| harness (55159df) | 4 |
| impl (dopt_rl) | small |
| /project/community/wxu2/dopt_sft: stages, chain scripts, code, rows_kept | 471 |

### Already on Drive before today
- adapters/run3/final (661 MB): Drive copy from drc, same sha1 072eadbc.
- lab27 step2/3/4 work/keep, meaning the step 2-4 adapters (668, 662, 662).
- step2/3 meas (54, 67).
- r4work gen and pool (252, 60).
- score_184828 (1510).
- Every cap*/run* ckpt_gpg step listed in the ledger.
- ENV_MANIFEST and the B1 env kit.

### Still to back up when their stages end
- lab27/step4/work/meas: stage 80 is writing it.
- lab27/run5 and r5work: stage 81.

## Regenerable, deleted 12-13 04:31 (73,736 MB)

Each deleted item is merged_run3 + one LoRA adapter. Each adapter file was checked against the sha1 in its MERGE.json and is
listed in code_adapters_20261213.tar. No queued or running stage reads these copies:
- stages 80 and 81, the r5 scripts, chain_v3.sh, kshot5 and dx45 were checked;
- dx45 reads adapters/run3/final, merged_run3 and lab27/step2.

| deleted | MB | adapter |
|---|---|---|
| merged_cap1_s20 | 18,434 | cap5fv_prep/adapters/cap1_step20 (227d570b) |
| rl9beval_orch/drc/rl9beval/merged_cap44 | 18,434 | adapters/cap2_step44 (e92e1edb) |
| rl9beval_orch/drc/rl9beval/merged_cap68 | 18,434 | adapters/cap3_step68 (bdd6c022) |
| rl9beval_orch/drc/rl9beval/merged_cap86 | 18,434 | adapters/cap4v_step86 (6da22d2a) |

/project/community free space: 61 G before the deletion, 114 G right after, 131 G at 04:40.

## Regenerable or not needed for lab27, kept because a stage reads them

| item | MB | reason kept |
|---|---|---|
| merged_run3 | 18,434 | regenerable from the HF base c2022362 + run3/final; dx45 reads it |
| lab27 step2/3/4 work/run | 3,303 each | training directories; each final adapter is also in keep/ on Drive; stage 81 reads step4/work/run/final, dx45 reads step2 |
| lab27 step2/3/4 work/cache | ~655 each | token caches |

## Not on Drive and not needed for lab27 (earlier RL lines)

| item | MB |
|---|---|
| rollouts_gpg of run1, run2, run2k, cap1, cap2, cap3, cap4v, cap5fv | 28,306 |
| rollout_cache of the same runs (last-step resume caches of finished runs) | 10,391 |
| fallback rows of the same runs | ~3,600 |
| cap4v/vf, cap5fv/vf | 2,769 + 478 |

## Part 2 (coordinator 12-13 04:5x)

- Stage 80's meas: lab27/step4/work/meas, 59 files. It is on Drive at orchard/home/lab27s4/meas, md5 ok. The stage had
  already copied it.
- Raw records of the ended RL stages: one tarball per run, at wipe_20261213/records_<run>.tar with a file list for each.
  Every tarball passed gbk's md5 check (05:22). Cluster copies are kept. The per-file copy (bk2) managed ~3.6 files/s
  against ~88k files, so it was stopped after the meas.

| run | tarball bytes | files | contents |
|---|---|---|---|
| run1 | 1,892,249,600 | 3,073 | rollouts_gpg, fallback |
| run2 | 9,861,795,840 | 21,245 | rollouts_gpg, fallback |
| run2k | 4,728,883,200 | 9,729 | rollouts_gpg, fallback |
| cap1 | 3,294,085,120 | 10,241 | rollouts_gpg, fallback |
| cap2 | 4,552,724,480 | 12,289 | rollouts_gpg, fallback |
| cap3 | 4,664,698,880 | 12,307 | rollouts_gpg, fallback |
| cap4v | 6,282,096,640 | 5,290 | rollouts_gpg, fallback, vf |
| cap5fv | 1,148,876,800 | 1,558 | rollouts_gpg, fallback, vf |
| cap5fv2 | 74,792,960 | 5 | vf |

- rollout_cache (10,391 MB): the deletion was refused by this session's permission check (auto mode, "destructive").
  It is still on the cluster; deleting it needs the owner's approval in this session.
