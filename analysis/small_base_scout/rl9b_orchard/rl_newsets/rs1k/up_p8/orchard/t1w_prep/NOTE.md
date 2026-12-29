# T1pub: transient waveform per thread, and the re-measurement of three lines (coordinator order 12-29 00:45)

## 1. The two solver stacks

| copy | path (under `dopt_b1_9b`) | from | harness | md5 list (3,201 files, paths relative to the folder above `stack`) |
|---|---|---|---|---|
| (i) held-out interface | `lab27/t1w/stack` | `lab27/t1c/stack` | `harness_rs1` (55159df) | `t1w_prep/STACK_t1w.md5` (md5 27d755c3) |
| (ii) t1op interface | `lab27/t1opw/stack` | `lab27/t1op/stack` | `harness_t1op` | `t1w_prep/STACK_t1opw.md5` (md5 476d0ed7) |

Changed text, the same in both (`patch_t1w.py`): in `agfeas/obj/sor.py` the module dictionary `_LAST` is a `threading.local()`; set to None at the start of a
solve, filled by the solve's own `read_wr`, read after `evaluate`. The stack's own path changes in `sor.py`, `agfeas_eval.py`, `ngspice_trace/ngspice.sh`.
Everything else is byte-equal to the source stack (`diff -r` in the build output). md5: `sor.py` d25b55a0 (i), b03ad724 (ii); `agfeas_eval.py` eb3fa3db (i), da5acff2 (ii).
The source stacks are unchanged. `harness_t1op` names `lab27/t1op/stack` as its default: a run on (ii) exports `DOPT_AGFEAS=.../lab27/t1opw/stack/agfeas`.
The drc copy `/home/wxu/dopt_9b/t1pub/stack` still has the module dictionary.

## 2. Row check (`run_check.sh`, 12-29 00:33-00:59, Orchard)

Design 0 solved alone, then in 84 simultaneous threads of one process (21 per circuit, mixed, released together). Compared: the full reading text.

| circuit | `output peak-to-peak 351-401 us`, alone | (i) equal texts in threads | (ii) equal texts in threads |
|---|---|---|---|
| Fan_SMC | 0 mV | 21/21 | 21/21 |
| Peng_ACBC | 0 mV | 21/21 | 21/21 |
| Peng_IAC | 0 mV | 21/21 | 21/21 |
| Sau_CFCC | 0.5086 mV | 21/21 | 21/21 |

Verify of four stored tlc17b episodes (seed 1) on (i), all solves live. The stored prompts hold the wrong field, so prompt differences are expected.

| episode | decisions / calls | decisions whose prompt differs | solver numbers, ledger, score that differ |
|---|---|---|---|
| Fan_SMC s1 | 40 / 40 | 39 (all but 0) | 0 |
| Peng_ACBC s1 | 40 / 40 | 36 (all but 0, 34-36) | 0 |
| Peng_IAC s1 | 40 / 40 | 38 (all but 0, 1) | 0 |
| Sau_CFCC s1 | 40 / 40 | 39 (all but 0) | 0 |

## 3. Stage `98zz_w1pub_9b` (kit `dopt_b1_9b/t1pubw`, here `kit/`; output `dopt_b1_9b/t1pubw_eval`)

- Sorts directly after `98zz_t3s1220_9b`; no other stage is open. Job 197327, or 198051 across the time limit (per-decision checkpoints, rc 75).
- Lines: tlc17b step 112 (LoRA module on `merged_fcr1g17`, sha1 0a76d1150086, no merge), fcr1g17 (`merged_fcr1g17`), cs3 (base + `run3/final`, sha1 072eadbc1d5d).
  T1pub record file sha256 1c4d2be3, seeds 0-20, 84 episodes per line; **84 at once per line, the three lines at the same time**.
- GPUs 0-2: `merged_fcr1g17` with the tlc17b module; one server set answers both lines by model name. GPU 3: cs3.
- Sampling and budgets as in `eval_tlc17b.sh`. Method names, and so episode ids and sampling seeds, are those of the stored lines.
- Order: episodes, servers stopped, first prompts, tables, md5 list, Drive, then the replay check line by line with `SLURM_CPUS_ON_NODE` workers (84 ok required), Drive.
- Tables (`tables_t1pubw.sh`, stage 17's scripts): readouts per line, pair and pair3 for tlc17b - fcr1g17, tlc17b - cs3, fcr1g17 - cs3 on seeds 0-20 and 0-2, think tables,
  `A8_tlc17b_t1pubw.json` (new T1pub; T4, T2pub, T3 as stored). The same scripts run on the stored episodes give the stored `A8_tlc17b.json` exactly.
- Expected: about 3 h of episodes with the servers up (12 GPU-h), then about 2.2 h of replay check on the CPUs with the four GPUs held but unused (9 GPU-h).
  Basis: 50 CPU-s per solve and 2,661 s per 84-episode verify (12-28), 3 x about 3,400 solves on 64 CPUs.
- Stop: `touch dopt_b1_9b/t1pubw_eval/STOP`.

Drive: `orchard/project/dopt_b1_9b/t1w_prep` (both stacks as tar files, md5 lists, scripts, check outputs, stage kit; 27 files, check ok).
