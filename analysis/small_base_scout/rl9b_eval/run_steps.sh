#!/bin/bash
# coordinator 12-07 13:50: incumbent-improvement step size by call window, existing seed-0 held-out episodes, CPU only
set -euo pipefail
E=/home/wxu/dopt_9b/rl9beval
M1=/home/wxu/dopt_9b/meas
OUT=$E/breakdown; mkdir -p $OUT
export PYTHONPATH=/home/wxu/dopt_9b/repo_meas
PY=/storage/wxu/dopt/solvers/py/bin/python
$PY $E/src/call_steps.py \
  --problems $M1/data/v4.1/T1/heldout.jsonl --problems /storage/wxu/dopt/data/families/v4/T2/heldout.jsonl \
  --problems $M1/data/v4.1/T3/heldout.jsonl --problems $M1/data/v4.1/T4/heldout_rev2.jsonl \
  --units T1=163.59477120000003,T2=91.27993044406315,T3=1638.1449011689042,T4=9.254956199999999 \
  --arm "rl27_g24=/storage/wxu/b27eval/meas_b27_g24/runs/b27/episodes_T*/b1rl_qwen38_27b_g24/*__s0.jsonl" \
  --arm "base27=$M1/ref/v4_heldout_base/episodes_T*/base_qwen38/*__s0.jsonl" \
  --arm "rl9b_g24=$E/meas_rl9b_g24/runs/sft/episodes_T*/b1rl_qwen35_9b_g24/*__s0.jsonl" \
  --arm "cs3_9b=/home/wxu/dopt_9b/meas_r3/runs/sft/episodes_T*/cs3_qwen35_9b/*__s0.jsonl" \
  --pair rl27_g24:base27 --pair rl9b_g24:cs3_9b --out $OUT/steps
ls -la $OUT/steps.*
