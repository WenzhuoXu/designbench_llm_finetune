#!/bin/bash
# task 2 (coordinator 12-07 12:25): call breakdown of existing held-out episodes, CPU only
set -euo pipefail
E=/home/wxu/dopt_9b/rl9beval
M1=/home/wxu/dopt_9b/meas
OUT=$E/breakdown; mkdir -p $OUT
export PYTHONPATH=/home/wxu/dopt_9b/repo_meas
PY=/storage/wxu/dopt/solvers/py/bin/python
P=(--problems $M1/data/v4.1/T1/heldout.jsonl --problems /storage/wxu/dopt/data/families/v4/T2/heldout.jsonl
   --problems $M1/data/v4.1/T3/heldout.jsonl --problems $M1/data/v4.1/T4/heldout_rev2.jsonl)
A=(--arm "rl27_g24=/storage/wxu/b27eval/meas_b27_g24/runs/b27/episodes_T*/b1rl_qwen38_27b_g24/*__s0.jsonl"
   --arm "base27=$M1/ref/v4_heldout_base/episodes_T*/base_qwen38/*__s0.jsonl"
   --arm "cs3_9b=/home/wxu/dopt_9b/meas_r3/runs/sft/episodes_T*/cs3_qwen35_9b/*__s0.jsonl")
X=(--pair rl27_g24:base27 --pair cs3_9b:base27)
if [ -n "${RL9B:-}" ]; then A+=(--arm "rl9b_g$RL9B=$E/meas_rl9b_g$RL9B/runs/sft/episodes_T*/b1rl_qwen35_9b_g$RL9B/*__s0.jsonl"); X+=(--pair rl9b_g$RL9B:cs3_9b --pair rl9b_g$RL9B:base27); fi
$PY $E/src/call_breakdown.py "${P[@]}" "${A[@]}" "${X[@]}" --out $OUT/breakdown${RL9B:+_rl9b}
ls -la $OUT
