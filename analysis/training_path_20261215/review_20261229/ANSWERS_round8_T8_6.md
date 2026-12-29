# Round 8, Task 8.6: answers

Two parts:
- T2pub finishes of the stored seed 3-5 episodes of cs3 and fcr1g17.
- Finishes of cs4's stored T4 and T3 episodes, seeds 0-2.

q40 is the call-40 quality: 0 if infeasible, .5 at `ordinary`, 1 at `better`. Finished q40 is the same quality after the numerical finisher has run from the episode's last leader.

Every value below is a mean with two SEs in brackets: (SE over problems / SE over seeds). Pairs are matched on cells (problem, seed).

## 1. T2pub: cs3 and fcr1g17, seeds 3-5, with seeds 0-2

**Placement**
- trace, partition cpuonly-debug (QOS cpuonly-debug-qos, 24 CPUs, 48 GB, 4 h limit), slurm 811601. It ran from 14:13:34 to 14:41:41.
- The order said cpuonly with `--qos=normal`. The scheduler estimated that queue's start at 22:53 for any job size. A first submission there (62 CPUs) was cancelled before it started; it had copied nothing.
- No core was taken from Job 4 on drc.

**Method**
- Driver: `done_c2/r8/r8_t2pub.sh`; worktree copy at `analysis/done_c2_20261218/review1229/r8_trace/`.
- Finisher: `run_c2_fd.sh` logic. There is one `fin_fd.py` per episode, started from the last leader, with WORKERS=1.
- Problem file: `data/families/t2pub_v1/heldout.jsonl`, md5 d74694f2d9a4860b7d93d4d8d2d93956. The driver checks this md5 before it runs.
- Scoring: `score_c2.py`. Leaders were read on drc (cs3 456, fcr1g17 540).
- Outputs, both on trace and in the worktree `r8_trace/out/`:
  - `tables/T2pub_{cs3,fcr1g17}_s35.json`
  - `r8/T2pub_<L>_s{0,3}to5.json`
  - `r8/paired_T2pub_fin_s{0,3}-5.{json,out}`
  - `r8/lines_T2pub.md`
- Counts:
  - 30 finisher outputs for each line.
  - All 60 episodes feasible at call 40.
  - The finisher improved the design in all 60.

**Line values**

| line | seeds | episodes | q40 raw | finished q40 |
|---|---|---|---|---|
| cs3 | 0-5 | 60 | .796 (.017 / .005) | .926 (.011 / .011) |
| fcr1g17 | 0-5 | 60 | .817 (.018 / .020) | .928 (.015 / .015) |
| cs3 | 3-5 | 30 | .797 (.030 / .007) | .913 (.015 / .013) |
| fcr1g17 | 3-5 | 30 | .786 (.022 / .033) | .915 (.023 / .031) |
| cs3 | 0-2 (stored) | 30 | .795 (.019 / .009) | .938 (.012 / .015) |
| fcr1g17 | 0-2 (stored) | 30 | .847 (.026 / .010) | .941 (.013 / .004) |

**Pair fcr1g17 − cs3**

| seeds | n | raw | finished |
|---|---|---|---|
| 0-5 | 60 | +.021 (.024 / .019) | +.002 (.017 / .010) |
| 3-5 | 30 | −.011 (.030 / .028) | +.001 (.020 / .018) |

In both rows, unmatched cells: only_a 0, only_b 0.

**Finisher codes, seeds 3-5**

| line | stopped_at_limit | converged | stopped_on_noise | calls (mean / median) |
|---|---|---|---|---|
| cs3 | 23 | 6 | 1 | 369.9 / 313 |
| fcr1g17 | 26 | 3 | 1 | 397.4 / 368.5 |

The stored seeds 0-2 for comparison:
- cs3: converged 10, stopped_at_limit 20.
- fcr1g17: stopped_at_limit 23, converged 6, stopped_on_noise 1.

**Problem record in the episodes**
- In the seed 3-5 episodes, each problem's stored `problem_sha` differs between the cs3 and fcr1g17 lines (30 of 30 cells).
- Field by field, the problem records differ only in `witnesses_private.better`:
  - cs3's episodes store None;
  - fcr1g17's store the reference design and objective.
- This field is private: it is not shown to the model.
- Scoring reads the problem file of record (md5 above), not the episode's copy. The prompts the two lines saw are therefore the same problem.

## 2. cs4: T4 and T3 finishes, seeds 0-2

**Placement**
- drc at `nice -n 19`, inside `r8_cpu.sh` (slurm-mcp j3863, finished 14:13:32).
- The T4 and T3 finisher environments exist only on drc.
- At nice 19 the work competes only with another user's nice-19 processes, not with Job 4 (nice 0).

**Method**
- Inputs: `meas_cs4/episodes_{T3,T4}`, copied from `rev1229/cs4_sft`.
- Pipeline: `code/fin_drc_ext.sh cs4 T4 T3`, which runs leaders.py → fin_c2_t3t4.py → score_c2.py.
- Outputs:
  - `tables/{T3,T4}_cs4.json`
  - pairs `rev1229/r8/paired_{T3,T4}_cs4_s0-2.{json,out}`
  - worktree copy: `analysis/done_c2_20261218/review1229/r8/drc_out/`
- Problem files:
  - cs4's T3 and T4 episodes carry the same record-file `problem_sha` as fcr1g17, base 27B and base 9B.
  - cs3's stored T3/T4 episodes ran on the earlier prelim problem file (already recorded in `seeds_ext_t4.sh`). Its pairs are matched by (problem_id, seed), as in every earlier cs3 pair.

**Line values, seeds 0-2**

| family | line | q40 raw | finished q40 | feasible at 40 | finisher codes | improved |
|---|---|---|---|---|---|---|
| T4 | cs4 | .745 (.034 / .019) | .760 (.033 / .019) | 30/30 | converged 25, efnf 4, ratio 1 | 26 |
| T3 | cs4 | .691 (.019 / .013) | .959 (.010 / .008) | 30/30 | ratio (trust-region stop) 22, restore_stall 7, converged 1 | 30 |

**Pairs, seeds 0-2, n 30 each**

| family | pair | raw | finished |
|---|---|---|---|
| T3 | cs4 − cs3 | −.005 (.034 / .032) | +.028 (.034 / .030) |
| T3 | fcr1g17 − cs4 | +.027 (.017 / .013) | −.002 (.006 / .012) |
| T4 | cs4 − cs3 | +.045 (.019 / .021) | +.049 (.018 / .022) |
| T4 | fcr1g17 − cs4 | +.037 (.017 / .018) | +.034 (.019 / .016) |
