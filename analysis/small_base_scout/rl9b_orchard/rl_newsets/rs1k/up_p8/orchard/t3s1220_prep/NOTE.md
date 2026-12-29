# Stage 98zz's end and the held-out T3 seeds 12-20 (coordinator order 12-28 22:40)

## A. T1pub replay check and the end of stage 98zz (Orchard job 197327)

| time | what |
|---|---|
| 22:31:57 - 23:16:18 | replay of the stage's verify command with 64 workers: 2,661 s (`dopt_b1_9b/tlc17b_eval_par/{par_verify_T1pub.sh,RUN.txt,verify_T1pub.json,verify_T1pub.log}`) |
| 22:40 | reference seeds 3-20 of cs3 and fcr1g17 put into `tlc17b_refs/T1pub/{cs3,fcr1g17}` (from Drive, content equal to drc by md5, seeds 0-2 equal to the stored files, 84 finished episodes per line; `tlc17b_refs/MD5_T1pub_1228.txt`) |
| 23:16:51 | json copied to `tlc17b_eval/meas/runs/sft/verify_T1pub.json` (md5 3823228b8ac109ea55cc016969febace), then SIGTERM to pid 3610599 only (`handover.sh`, `HANDOVER.txt`) |
| 23:26:39 | `stage 98zz_evaltlc17bk_9b END rc=0` |

Replay: n_episodes 84, n_ok 0, n_failed_runs 0. The json keeps the first 20 failing episodes (up to 50 differences each): all 715 differences there are "stored
request differs from the prompt rebuilt from the state"; none is a solver number, the call ledger or a score. The other 64 failing episodes are counted, their
differences are not stored.

Script text (`measure_orch_tlc17b.sh:186-196`, `eval_tlc17b.sh`):
- The verify's exit code is not read (no `set -e`, no `||`). `state/sft_T1pub.n3.done` is written before the verify. `score` runs next on the episodes and writes `score_T1pub.json`.
- `verify_T1pub.json` is opened once afterwards: the `log` line prints its first 140 characters.
- The measurement script then returns 0; `eval_tlc17b.sh` stops the servers, touches `meas/EVAL_DONE`, backs up, and runs `readouts_tlc17b.sh`, the T4 scorer and
  `a8_tlc17b.py`. They read the episodes, the reference episodes and their own tables, not `verify_*.json` or `score_*.json`.
- Return code 7 (servers stopped, no readouts) comes only from `STOPPED.txt`: an episode that failed twice, three client failures, or a problem file / solver check.

## B. Held-out T3, seeds 12-20, cs3 and fcr1g17 (stage 98zz_t3s1220_9b)

- Code `dopt_b1_9b/t3s1220` (`MD5_stage.txt`), stage `dopt_sft/stages/98zz_t3s1220_9b.sh`; output `dopt_b1_9b/seeds_ext`, names as in drc `done_c2/seeds_ext`:
  `meas_cs3_T3/runs/sft/episodes_T3/cs3_qwen35_9b/<problem>__s<k>.jsonl`, `meas_fcr1g17_T3/runs/episodes_T3/fcr1_qwen35_9b_g17/<problem>__s<k>.jsonl`.
- Conditions of the drc blocks: vLLM 0.29.0 (both hosts), bf16, max-model-len 131072, gpu-mem .90, max-num-seqs 48 (cs3) / 64 (fcr1g17), harness 55159df
  (`llm.py`, `context.py`, `episode.py` md5 equal on drc and Orchard), B 40, think 8000, answer cap 1024, T 1.0, top-p .95, top-k 20, presence penalty 1.5.
  cs3 = base c2022362 + LoRA `adapters/run3/final` (sha1 072eadbc1d5d); fcr1g17 = `merged_fcr1g17`.
- Different from drc: two servers per line, both lines at once, 90 episodes at once per line (drc: one server, 30 at once).
- `dopt.cli llm` has no first seed; `llm_seeds.py` runs the same command on seeds 12-20. Episode ids, and so the sampling seeds, are the harness's own.
- Problem file `rs1_prep/heldout/T3.jsonl` (sha256 10261468) for both lines, as ordered. The drc cs3 blocks (seeds 0-11) carry `heldout.jsonl` sha256 3a9e29ad: the same
  10 problems, differing only in the private reference designs and the field `reference_class`. That changes the footer score, not the prompt or the solver, so cs3's
  footer scores of seeds 0-11 and 12-20 are not on one scale. `pair3_fam_k.py` and drc `k_rule.py` rescore on the record file. A check of one problem sha for all cs3
  headers (`pf_from_headers.py`) must be given the two sets separately.
- At the end: replay check with 64 workers, score, first prompts against the stored seeds 0-2 of both lines (`state/ctx0.txt`), `MD5_T3_s12-20.txt`,
  Drive `orchard/project/dopt_b1_9b/seeds_ext`, `T3_s12-20_DONE`. At the chain's time limit the stage stops with rc 75 and job 198051 resumes it from the per-decision checkpoints.

### Result (job 197327, 12-28 23:27:40 - 12-29 02:00:41, rc 0)

| line | episodes | client time | replay check |
|---|---|---|---|
| cs3 | 90/90 | 8,883 s | 90 ok, 0 failures |
| fcr1g17 | 90/90 | 7,976 s | 90 ok, 0 failures |

First prompts: 10 problems, 240 episodes (seeds 0-2 and 12-20 of both lines), one first prompt per problem. md5 list `MD5_T3_s12-20.txt` (180 episodes,
md5 861ad01e831347b4dff3305ea3f1d092). Drive `orchard/project/dopt_b1_9b/seeds_ext`, 02:00:16. Log `RUN_LOG_T3_s12-20.txt`.
