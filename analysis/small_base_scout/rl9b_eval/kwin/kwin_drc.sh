#!/bin/bash
# coordinator 12-07 17:40: per-call reward / q series of the held-out episodes (9B cs3 s0, 9B run2 g24 s0, 27B base
# s0-s2, 27B g24 s0), then the report over these and the 9B train-pool series from trace. CPU only.
set -euo pipefail
K=/home/wxu/dopt_9b/rl9beval/kwin
E=/home/wxu/dopt_9b/rl9beval
M1=/home/wxu/dopt_9b/meas
export PYTHONPATH=/home/wxu/dopt_9b/repo_meas
PY=/storage/wxu/dopt/solvers/py/bin/python
$PY $K/kwin.py extract \
  --set "cs3_ho=9B=/home/wxu/dopt_9b/meas_r3/runs/sft/episodes_T*/cs3_qwen35_9b/*__s0.jsonl" \
  --set "g24_ho=9B=$E/meas_rl9b_g24/runs/sft/episodes_T*/b1rl_qwen35_9b_g24/*__s0.jsonl" \
  --set "base_ho=27B=$M1/ref/v4_heldout_base/episodes_T*/base_qwen38/*__s[0-9].jsonl" \
  --set "g24_ho=27B=/storage/wxu/b27eval/meas_b27_g24/runs/b27/episodes_T*/b1rl_qwen38_27b_g24/*__s0.jsonl" \
  --problems $M1/data/v4.1/T1/heldout.jsonl --problems /storage/wxu/dopt/data/families/v4/T2/heldout.jsonl \
  --problems $M1/data/v4.1/T3/heldout.jsonl --problems $M1/data/v4.1/T4/heldout_rev2.jsonl \
  --units T1=163.59477120000003,T2=91.27993044406315,T3=1638.1449011689042,T4=9.254956199999999 \
  --out $K/series_ho.jsonl
$PY $K/kwin.py report --series $K/series_ho.jsonl --series $K/series_train.jsonl \
  --within 9B=cs3_ho,g24_ho --within 27B=base_ho --out $K/kwin
ls -la $K
