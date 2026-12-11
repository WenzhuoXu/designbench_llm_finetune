# lab27 round 2, drc side (12-11 17:14; not downloaded from drc)

Location /storage/wxu/lab27. Each file is the round-1 file with these changes only:

- `lab27_drc_r2.sh` (md5 a1b77a3c): `lab27_drc.sh` (md5 4f5015f2) with
  - `OUT=$T/run2`;
  - `states_lab27_r2.jsonl`;
  - `MD5SUMS_r2`;
  - log tag `[lab27r2 drc $ROLE]`;
  - log names `vllm_r2_*` and `client_r2_*`.

  Its episode sha1 check is unchanged: all 100 round-2 episode logs are round-1 logs.
- `sync_drc_r2.sh`: `sync_drc.sh` with run dir `run2` and Drive folders `drc_run2` / `orchard_run2`.
- `lab27_drc_r2_after.sh`: waits for round 1's `lab27_drc.sh` (pid 3196412, job j3370) to end and its m27 vLLM to leave
  GPU 4, then execs `lab27_drc_r2.sh`.
- `MD5SUMS_r2`:
  - `lab27_collect.py` 2ed5d7ca
  - `lab27_drc_r2.sh` a1b77a3c
  - `states_lab27_r2.jsonl` fcb5bbad

  `states_lab27_r2.jsonl` was copied from Orchard through gdrive:dopt_backup/lab27/r2_inputs; its md5 matches.
- Jobs: j3436 runs `lab27_drc_r2_after.sh 3196412`; j3437 runs `sync_drc_r2.sh`.

Orchard side:

- Stage `dopt_sft/stages/71_lab27r2_9b.sh` (md5 5e1b6bd8), installed 17:13 by temp name + mv.
- `lab27/lab27_chain_r2.sh` (841e0910).
- `lab27/run2` (ORDER_REVERSE).
- `tools/sync_orchard_r2.sh`, running on login-001 as pid 3727093, log `tools/sync_orchard_r2.log`.
