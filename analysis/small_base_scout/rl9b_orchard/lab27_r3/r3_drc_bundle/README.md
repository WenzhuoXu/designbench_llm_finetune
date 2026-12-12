# lab27 round 3, drc side (bundle staged on Orchard 12-12; text files only)

T4 states only, 370 states, from `lab27_draw_r3.py`; disjoint from rounds 1 and 2. On drc only the 27B units run (ROLE g27, 740 units), as in round 2. The cs3 units run on Orchard.

drc works front to back. Orchard stage 74 (after stage 73) works from the end (`run3/ORDER_REVERSE` on Orchard). The two sites exchange done markers through Drive (`gdrive:dopt_backup/lab27/drc_run3` and `orchard_run3`), as in round 2.

## Files (copy all into /storage/wxu/lab27/)

| file | what it is |
|---|---|
| `lab27_drc_r3.sh` | `lab27_drc.sh` (md5 4f5015f2) with `OUT=$T/run3`, `states_lab27_r3.jsonl`, input check `MD5SUMS_r3`, solver check on T4 only, log tag `[lab27r3 drc $ROLE]`, logs `vllm_r3_*` / `client_r3_*`. The header lists every change. |
| `sync_drc_r3.sh` | `sync_drc.sh` with run dir `run3` and Drive folders `drc_run3` / `orchard_run3` |
| `states_lab27_r3.jsonl` | 370 T4 states (md5 970cbf4b) |
| `MD5SUMS_r3` | collector `lab27_collect.py` (2ed5d7ca), `lab27_drc_r3.sh`, `states_lab27_r3.jsonl` |
| `BUNDLE_MD5SUMS` | md5 of the bundle files, to check the copy |

## Must already exist under /storage/wxu/lab27 (all used by rounds 1-2)

- `lab27_collect.py`, md5 2ed5d7ca (unchanged since round 1)
- `m27/` (Qwen3.8-27B @1d4bf0f2)
- `pool/episodes/` and `state_logs.sha1`. Every episode log of round 3 is a round-1 log.
- `logs/`, `tmp/`, `cache/` (created if missing)

The script also needs `/home/wxu/dopt_9b/repo_meas` (harness 55159df, tree eef0d7c3), `/storage/wxu/dopt/solvers`, `/storage/wxu/dopt9b_tp/merged_run3` (reference tokenizer) and `/storage/wenwenw/envs/vllm_drc`, as in rounds 1-2.

## Start

1. Stop round 2's driver by its own trap: `kill -TERM 3572646` (lab27_drc_r2.sh; exit 75; its cleanup ends the clients and the 27B vLLM). Wait until no lab27 vLLM is left on GPU 4. The other processes on GPU 4 (vsr / abgatr) stay untouched.
2. Copy and check:
   ```
   cd /storage/wxu/lab27 && cp <bundle>/{lab27_drc_r3.sh,sync_drc_r3.sh,states_lab27_r3.jsonl,MD5SUMS_r3} . && chmod +x lab27_drc_r3.sh sync_drc_r3.sh && md5sum -c MD5SUMS_r3
   ```
3. Start two jobs, the way j3436 and j3437 were started (same submit_job settings and environment as j3436, for example a UTIL value if j3436 set one):
   - collection: `ROLE=g27 bash /storage/wxu/lab27/lab27_drc_r3.sh` (sets `CUDA_VISIBLE_DEVICES=4` itself);
   - sync: `bash /storage/wxu/lab27/sync_drc_r3.sh`.

## Stop and resume

- `touch /storage/wxu/lab27/run3/STOP`: clients stop claiming and finish their units. TERM to the driver ends at once; per-decision checkpoints are kept.
- Rerunning `lab27_drc_r3.sh` resumes from the checkpoints and skips units with a done marker from either site.
- `run3/SYNC_STOP` ends the sync after one last push. Set it when every round-3 unit is done.
- `/storage/wxu/lab27/m27` stays while round 3 runs on drc.
