# lab27 round 5 (coordinator 12-13 02:0x)

- Stage 81_lab27r5_9b.sh (md5 2afbf160) installed 02:21 in the dopt_sft chain, after stage 80. It runs when stage 80
  ends (about 04:50); chain job 185083 has its limit at 06:52, then the successor 185460 reruns it (resumable).
- Phase A (r5_gen.sh):
  - The step-4 adapter (lab27/step4/work/run/final) is merged; its sha1 is read once stage 79's run/DONE exists.
  - The step-4 model plays 50 v4.2 T4 train problems (stdeval train_prelim.jsonl, sha256 68c7bae335c85b68) and
    50 T2pub train problems (t2pub_v1/train.jsonl, 987734e06753b911), seeds 0-2: 300 episodes.
  - Measurement copy: step 4's measure_orch_lab27s4.sh with H = lab27/r5/harness_r5 and the table step off
    (5 diff lines).
- harness_r5 is a cp -a of dopt_b1_9b/harness (55159df) plus:
  - t4_thermal_r2 (env.py 7006f690) and t2pub_airfoil (00ebe37, env.py e8a26fb1);
  - registry T4_thermal -> ThermalEnvR2. Records carry family "T4", family_of() returns "T4", so the T4|improve
    log-cost cell and the row filter keyed on "T4" apply unchanged. T2pub is registered, alias T2pub;
  - cli._save stores an unscored log when `better` is missing (KeyError), and the result line takes S_B None;
  - solver_check TIMING gains cpu_s.
- Install checks on Orchard:
  - all 50 + 50 records load: T4 as ThermalEnvR2 with solver revision rev2, T2pub as PubAirfoilEnv on XFOIL;
  - the header the client writes names rev2;
  - solver_check on both files is bitwise (max_rel_diff 0).
- Phase B (r5_states.sh):
  - Every seed-1/2 T4 episode header must name rev2 (is_rev2_header).
  - r5_pool.py is pool.py da6a4803's build with one line changed. The replay check keeps an episode whose only
    episode-level finding is "finished episode without a score": `better` is absent, the score is not part of any
    state, and "score ..." findings were already ignored.
  - s_P is the build's own: objective_scale = |design-0 objective| (reading0), else the family unit. No witness.
  - Round 4's draw (lab27_draw_r4.py, unchanged) runs per family: T4 orders 2340.. and T2pub orders 2710.., pick
    rounds 32.., 370 states each, T4 first.
- Phase C (lab27_chain_r5.sh): lab27_chain_r4.sh with run5, the r5 states and pool, harness_r5, and the step-4
  merge. 26 diff lines.
- Units: g27 2 per state, the step-4 model ("cs3" role) 3 per state. At 740 states that is 1,480 + 2,220.

## Stage 81 failure at 05:50 and repair (coordinator 12-13 06:08)

Stage 81 ended at 05:50:23 with rc=2. Phases A and B kept their outputs: 150 + 150 episodes and a pool of 8,049 entries.

Defect 1, phase C (lab27_chain_r5.sh, lines 72-74):
- The per-host solver check ran on $W/dopt/data/families/v4/{T3,T4}/train.jsonl.
- In harness_r5, T4 is ThermalEnvR2, which rejects the v4 records ("declares solver revision None").
- The check now runs on the round-5 problem files, r5/data/T4_v42_train_prelim.jsonl and T2pub_v1_train.jsonl.

Defect 2, phase B (the round-4 draw):
- Each pick round's order was built from the T3 and T4 rows only (`seq` from t3 and t4), so every T2pub pick was discarded: 0 states from 3,398 eligible entries.
- lab27_draw_r5.py appends the rows of any other family, shuffled with the same generator.
- With only T3/T4 present, no random number changes. The T4 draw rerun is byte-identical to 05:48's.
- The T2pub draw gives 370 states over 50 problems, picks 32-39. Calls-left bins: 5:45, 10:45, 15:46, 20:48, 25:91, 30:47, 35:48.

Install (fix_0613/fix_r5.sh):
- r5_states.sh calls lab27_draw_r5.py, and MD5SUMS_r5 is rewritten.
- The T4-only states file is moved to r5work/states_lab27_r5.t4only_0548.jsonl, so phase B redraws to 740 states and rewrites MD5SUMS_r5c.
- The originals are kept as *.orig_0548.
- 06:12: stages/81_lab27r5_9b.failed was moved to r5/81_lab27r5_9b.failed_0550. Chain 185083 was idle-polling and restarts the stage.
