# lab27 round 4 and step 4 (12-12 evening)

- Stage 78_lab27r4_9b.sh (md5 b43101a8) installed 19:14:54 in chain job 185083, started 19:15:04.
  - Phase A: step-3 adapter (sha1 3e5fd10398f7) merged at 19:16:00 into node-local /tmp. vLLM was ready at 19:18:20.
    150 episodes (50 v4 T4 train problems × seeds 0-2) started at 19:18:22.
  - Phases B (pool + draw) and C (collection) were installed with PHASES_READY at 19:24:03.
    - MD5SUMS_r4 covers r4_states.sh, r4_pool.py, lab27_draw_r4.py, r4_merge.sh and lab27_chain_r4.sh (5ffe9343).
- The draw code path was checked on pool_r3h_9b (seed-0 logs): 370 of 400 states, pick rounds 24-31, 50 problems.
- Stage 79_lab27s4_train_9b.sh (4299095d) and stage 80_evallab27s4_9b.sh (d7518dd8) were installed at 19:27:21.
  - Step 4 is: rounds 1-4 screened T4 rows + rows_r3 mix-in, init cs3, one pass.
  - Then held-out T4 seeds 0-2, with the table of steps 4, 3 and 2 against cs3 (t4pair_lab27s4_s3_s2_vs_cs3).
- Working files on Orchard:
  - code: dopt_b1_9b/lab27/r4 (LOG.txt);
  - work: lab27/r4work (gen, pool_src, pool, logs);
  - collection run dir: lab27/run4;
  - states: lab27/states_lab27_r4.jsonl;
  - step 4: lab27/step4.
- Phase A ended 20:01:25: 150 episodes, dopt verify 150/150 ok. Its end line says "seed-1/2 episode files 0": that count
  looks in the parent dir, not the method subdir. The real count is 100, as phase B logs. The line is left unchanged:
  r4_gen.sh is under MD5SUMS_r4a, which a rerun of the stage checks.
- Phase B ended 20:02:58.
  - Pool: 4,021 entries (50 initial + 3,971 base) from 100 clean episodes, sha1 cd93c1bb00b8.
  - s_P equals pool_r3h_9b's on every entry (0 changed).
  - States: 370 (cut from 400) over 50 problems, pick rounds 24-31.
- Phase C started 20:03:37.
  - The 27B on GPUs 0-1 and the step-3 model on GPUs 2-3; clients up at 20:08 / 20:09.
  - 740 + 1,110 units; the first units finished.
