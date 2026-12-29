# Round 1, Task 1.3 (EngiBench part): state of trace 811300 and stored Beams2D / HeatConduction2D numbers

Written 12-29 09:40 from stored files on trace (`/trace/scratch/biosimmlab/wxu2/dopt/done_c3`). Reading: owner-approved
12-18 22:36 (PATH.md "Criterion 3"): Beams2D and HeatConduction2D, 10 conditions each, seeds 0-2, 40 charged calls,
raw S_40, no finisher.

## Trace job 811300 (fcr1g17, slurm-mcp j3832)

- State at 09:38: RUNNING on trace29, 6 h 07 min elapsed (server ready 03:27:36, KV 710,872 tokens; clients started
  03:27:59). Log: `done_c3/eb_fcr1g17_811300.out`.
- Episodes: `done_c3/eb_fcr1g17/episodes/fcr1_qwen35_9b_g17/` holds 25 finished `.jsonl` (Beams2D 10, HeatConduction2D 15)
  and 19 `.partial`; 16 cells not started. 60 are needed (30 per task).
- Served model: fcr1 step 17 merged bf16 (`done_c3/merged_fcr1g17`, trace copy of drc done_c2/models/merged_fcr1g17),
  same sampling, budgets and first prompt per paired episode as the stored lines (script `done_c3/code/run_eb_trace.sh`).
- fcr1g17 Beams2D / HeatConduction2D numbers: **not measured** (the line is incomplete; tables are written only when all
  60 episodes have footers). The per-task pairs fcr1g17 − cs3 and fcr1g17 − base 9B with both SEs follow at the end
  of the job.

## Stored lines (complete)

Table `done_c3/tables/eb_c3.md` (json `eb_c3.json`), built by `done_c3/code/eb_table.py`.
Episodes: base 9B `done_c3/eb_base/episodes/base_qwen35_9b` (60 files: Beams2D 30, HeatConduction2D 30);
cs3 `done_c3/eb_cs3/episodes/cs3_qwen35_9b` (60 files: 30 / 30). No missing cell. Seeds 0-2, 10 conditions per task.

| line | task | episodes | S_40 | SE conditions | SE seeds | feasible at 40 | format errors / decision | think budget reached / decision |
|---|---|---|---|---|---|---|---|---|
| base9b | Beams2D | 30 | 0.650 | 0.038 | 0.011 | 30 / 30 | 0.027 | 0.010 |
| base9b | HeatConduction2D | 30 | 0.674 | 0.030 | 0.022 | 30 / 30 | 0.059 | 0.003 |
| base9b | mean of the two | 60 | 0.662 | 0.024 | 0.010 | 60 / 60 | 0.043 | 0.007 |
| cs3 | Beams2D | 30 | 0.769 | 0.033 | 0.023 | 30 / 30 | 0.024 | 0.120 |
| cs3 | HeatConduction2D | 30 | 0.661 | 0.026 | 0.012 | 30 / 30 | 0.003 | 0.041 |
| cs3 | mean of the two | 60 | 0.715 | 0.021 | 0.012 | 60 / 60 | 0.013 | 0.079 |

| pair | task | paired episodes | difference | SE conditions | SE seeds |
|---|---|---|---|---|---|
| cs3 − base9b | Beams2D | 30 | +0.119 | 0.036 | 0.029 |
| cs3 − base9b | HeatConduction2D | 30 | −0.013 | 0.025 | 0.028 |
| cs3 − base9b | mean of the two | 60 | +0.053 | 0.022 | 0.002 |

## Lines never read on EngiBench

- tlc17b: **not measured** (no EngiBench episode was ever run for it).
- cs4, base 27B, teacher: **not measured** on EngiBench.
