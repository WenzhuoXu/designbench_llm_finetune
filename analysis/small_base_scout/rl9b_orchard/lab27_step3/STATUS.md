# lab27 step 3 - status

- 12-12 12:25 row counts (dry run 185490, round 3 on 318 of 370 states collected so far; step3/logs/dryrun_185490.out):
  screened T4 r1 547, r2 642, r3 467 = 1,656; mix-in rows_r3 13,578; total 15,234; 953 steps of 16.
  Round 3 alone is below step 2's 1,189; rounds 1-3 together are above it. Sent to the coordinator 12:26.
- 12-12 12:26:47 installed behind the running stage 74 (install_s3.sh): 75_lab27r3b_9b.sh (md5 e37bbecf, the 11:46 file
  unchanged), 76_lab27s3_train_9b.sh (171f455f), 77_evallab27s3_9b.sh (06906d49). MD5SUMS_s3 in lab27/step3.
- Stage 76 scores round 3 again on all collected units (waits up to 60 min for drc's C files), builds the rows, trains from
  the step-2 adapter; stage 77 measures held-out T4 at seeds 0-2 and writes work/meas/t4pair_lab27s3_vs_cs3.md.
