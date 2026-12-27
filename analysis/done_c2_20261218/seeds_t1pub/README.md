# T1pub held-out added seeds (coordinator order 12-27)

Scripts as run on drc (`/storage/wxu/done_c2/code`), outputs under `/storage/wxu/done_c2/seeds_t1pub`.

- `k_rule.py` (drc copy is the file of record): per-episode S_40 rescored against the record T1pub file, paired
  fcr1g17 - cs3, one-way random-effects ANOVA, k rule. Record: `seeds_t1pub/krule/K_RECORD.md`, `k_rule_s012.json`.
- `line_sb.py`: per-line S_40 (se problems / se seeds), feasible counts, q_B, wall per episode, by seed range.
- `seeds_t1pub_cs3.sh`: cs3 served as its stored seeds 0-2 reading (`/home/wxu/dopt_9b/t1pub/code/eval_cs3_t1pub.sh`:
  base Qwen3.5-9B + run3/final LoRA, gpu-mem .75, max-num-seqs 48), client `t1pub/code/measure_t1pub.sh` unchanged.
- `seeds_t1pub_merged.sh` + `seeds_t1pub_fcr1.sh` / `seeds_t1pub_pkb1.sh`: merged-weight lines served as on Orchard
  (plain vLLM on the bf16 merged checkpoint, gpu-mem .90, max-num-seqs 64), client `measure_seeds.sh`
  (= `../measure_base.sh` with NS from the caller). Each line releases GPU 4 when its client ends.
- `fetch_merged.sh`: Drive copies of Orchard `dopt_b1_9b/merged_{fcr1g17,pkb1g18}`, md5-checked.
- (a)/(b) tables: Orchard `lab27/step5/pair3_fam.py` with `lab27/step4/t4pair{,3}.py` and
  `rl9beval/seed3/readout_{seed3,d}.py`, copied to drc `code/pair3k`; one change: `t4pair.SEEDS` read from
  `PAIR_SEEDS` (default 0,1,2) and the title names the seed list. On seeds 0-2 it reproduces
  `fcr1_eval/tables/pair3_fcr1_vs_cs3_T1pub.md`.
