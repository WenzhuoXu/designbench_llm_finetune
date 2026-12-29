# Round 8, Task 8.11: base 27B on held-out T4 seeds 3-8, prepared for drc GPU 4 (not launched)

## State

The driver is written and on drc at `/storage/wxu/done_c2/code/r8/seeds_ext_t4_27b.sh` (CR stripped, `bash -n`
clean). It has not been started. Repo copy: `analysis/done_c2_20261218/review1229/r8/seeds_ext_t4_27b.sh`. Launch
command, after Gemini confirms and Job 4 has finished:

```
nohup bash /storage/wxu/done_c2/code/r8/seeds_ext_t4_27b.sh > /storage/wxu/done_c2/seeds_ext/logs/driver_T4_27b.out 2>&1 &
```

(or as a slurm-mcp drc job with gpus 0, as Job 4 runs; the script pins GPU 4 itself and takes `gpu4.lock`).

## What it runs

- Gate: it refuses to start unless these hold.
  - `rev1229/job4/ALL_DONE` exists, and `gpu4.lock` is free.
  - GPU 4 is the RTX PRO 6000.
  - The 27B snapshot is present, and the record file `data/T4.jsonl` has md5 6b967bd3.
  - r8's seeds 0-8 tables of fcr1g17 and cs3 exist (they do, since 14:08).
- Episodes: the contract of the stored base 27B seeds 0-2 reading (`run_base_drc.sh 27b`; episode headers of
  `done_c2/meas_27b`).
  - Model and server: Qwen3.8-27B snapshot 1d4bf0f2, vLLM bf16 on 127.0.0.1, served rl9b, gpu-mem .90, max-num-seqs 64,
    max-model-len 131072, prefix caching, no enforce_eager.
  - Client: `measure_seeds.sh` (harness 55159df, think budget 8000, answer cap 1024, T 1.0 / top-p .95 / top-k 20 /
    presence 1.5), at the stored CONC 16.
  - Seeds: the stored seeds 0-2 are copied in, so `--seeds 9` runs only seeds 3-8, 60 episodes.
  - Failures: a failed footer is moved aside and the block retried, at most 3 tries. The script requires 90 episodes
    before it releases GPU 4.
- Finish and pairing:
  - The stored T4 finisher (`fin_drc_ext.sh`, unchanged) runs at nice 19 on seeds 3-5 and 6-8.
  - The results are joined with the stored `tables/T4_27b.json`.
  - `paired_c2.py` then pairs fcr1g17 − 27b and cs3 − 27b on seeds 0-8 and 3-8, giving
    `seeds_ext/tables/paired_T4_fin_27b_s{0,3}-8.*`.

## Cost

- Disk: about 0.28 GB of episodes on drc /storage, at the stored 140 MB per 30 episodes. /storage had 36 GB free at
  14:20.
- GPU time: not measured. The stored 27B T4 run shared its server with three other families, so it gives no clean T4
  time. Job 4's base 27B line (72 episodes, CONC 30, the fourth line) will give the per-episode time before launch.
