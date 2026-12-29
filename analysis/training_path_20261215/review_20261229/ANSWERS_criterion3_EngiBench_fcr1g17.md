# Criterion 3: EngiBench, fcr1g17 with base 9B and cs3 (table only; no interpretation)

## Run

- Job: trace 811300 (slurm-mcp j3832), node trace29, one A40, COMPLETED.
  - Started 03:26:14; client log ends 16:13:48 with "60 finished episodes, 0 partial".
  - Exit 0 at 16:14:10.
- Model: fcr1g17 = Qwen3.5-9B + fcr1 step-17 adapter (adapter_sha1 67fe0ef47b02), as a merged copy.
  - Sampling: temperature 1.0, top-p 0.95, top-k 20, presence penalty 1.5.
- Conditions: the same 20 conditions as the stored seed-0 set.

## Inputs and counts

Episode files under `/trace/scratch/biosimmlab/wxu2/dopt/done_c3/`:

| line | episode dir | files |
|---|---|---|
| base9b | `eb_base/episodes/base_qwen35_9b` | 60 |
| cs3 | `eb_cs3/episodes/cs3_qwen35_9b` | 60 |
| fcr1g17 | `eb_fcr1g17/episodes/fcr1_qwen35_9b_g17` | 60 |

Missing cells: none.
- Every pair is matched on 30 of 30 (condition, seed) cells per task, and 60 of 60 cells for the mean of the two tasks.

## Table

- Script: `code/eb_table.py` (unchanged since 12-18), run with
  `tables/eb_c3_fcr1g17_r8check base9b=... cs3=... fcr1g17=... --pair fcr1g17:cs3 fcr1g17:base9b cs3:base9b`.
- `tables/eb_c3_fcr1g17_20261229.{md,json}` already existed, written at 16:30. My run gives byte-identical files (md5 of the md: 287fe00d645a8d493a210b30d4c1e48c).
- Worktree copy: `analysis/done_c2_20261218/review1229/eb_c3/`.

| line | task | episodes | S_40 | SE conditions | SE seeds | feasible at 40 | format errors / decision | think budget reached / decision |
|---|---|---|---|---|---|---|---|---|
| base9b | Beams2D | 30 | 0.650 | 0.038 | 0.011 | 30 / 30 | 0.027 | 0.010 |
| base9b | HeatConduction2D | 30 | 0.674 | 0.030 | 0.022 | 30 / 30 | 0.059 | 0.003 |
| base9b | mean of the two | 60 | 0.662 | 0.024 | 0.010 | 60 / 60 | 0.043 | 0.007 |
| cs3 | Beams2D | 30 | 0.769 | 0.033 | 0.023 | 30 / 30 | 0.024 | 0.120 |
| cs3 | HeatConduction2D | 30 | 0.661 | 0.026 | 0.012 | 30 / 30 | 0.003 | 0.041 |
| cs3 | mean of the two | 60 | 0.715 | 0.021 | 0.012 | 60 / 60 | 0.013 | 0.079 |
| fcr1g17 | Beams2D | 30 | 0.743 | 0.027 | 0.024 | 30 / 30 | 0.008 | 0.141 |
| fcr1g17 | HeatConduction2D | 30 | 0.670 | 0.030 | 0.020 | 30 / 30 | 0.007 | 0.062 |
| fcr1g17 | mean of the two | 60 | 0.706 | 0.020 | 0.022 | 60 / 60 | 0.008 | 0.102 |

| pair | task | paired episodes | difference | SE conditions | SE seeds |
|---|---|---|---|---|---|
| fcr1g17 − cs3 | Beams2D | 30 | −0.026 | 0.024 | 0.041 |
| fcr1g17 − cs3 | HeatConduction2D | 30 | +0.009 | 0.018 | 0.009 |
| fcr1g17 − cs3 | mean of the two | 60 | −0.009 | 0.015 | 0.023 |
| fcr1g17 − base9b | Beams2D | 30 | +0.093 | 0.018 | 0.013 |
| fcr1g17 − base9b | HeatConduction2D | 30 | −0.004 | 0.026 | 0.032 |
| fcr1g17 − base9b | mean of the two | 60 | +0.044 | 0.016 | 0.022 |
| cs3 − base9b | Beams2D | 30 | +0.119 | 0.036 | 0.029 |
| cs3 − base9b | HeatConduction2D | 30 | −0.013 | 0.025 | 0.028 |
| cs3 − base9b | mean of the two | 60 | +0.053 | 0.022 | 0.002 |

## Drive copy

- Destination: `gdrive:dopt_backup/xfer_rev1229/eb_fcr1g17` (the run folder, 329 MB) and `.../eb_fcr1g17_tables/` (both table files).
- Method: `~/bin/gbk.sh`, which checks md5 per file and keeps the local copy.
- Status: done. Trace job 811862 (slurm-mcp j3883) completed at 18:30:36.
- Ledger rows in `~/gdrive_ledger.tsv`, all with md5 check ok and the local copy kept:
  - run folder: 176 files, 366,607,089 bytes;
  - md: 1 file;
  - json: 1 file.
