#!/bin/bash
# compose.sh: both configs resolve with stand-ins for the launcher's variables; then kl_check.py with both paid weights
R9=/project/community/wxu2/dopt_b1_9b; C=$R9/impl_diag1/configs; PY=/project/community/wxu2/envs/verl/bin/python; P=$R9/rev29_prep/diag1/prep
for v in $(cat $C/b1_9b_diag1_*.yaml | grep -oE 'oc.env:[A-Z0-9_]+' | cut -d: -f2 | sort -u); do case $v in DOPT_AGENT_THREADS|DOPT_B1_CPUS) export $v=3 ;; *) export $v=${!v:-/x/$v} ;; esac; done
export DOPT_B1_CONFIGS=$C HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 DOPT_SGO_STOP_ID=248069 DOPT_SGO_EOS_IDS=248046 CUDA_VISIBLE_DEVICES=
for a in unpin pinned; do $PY $P/compose.py $C b1_9b_diag1_$a; done
export DOPT_B1_RUN=/tmp/wxu2_klcheck DOPT_MPR_PP=1.5 PYTHONPATH=$R9/harness_rs1le:$R9/impl_diag1
$PY $P/kl_check.py 0.0 2>&1 | tail -6; $PY $P/kl_check.py 0.7 2>&1 | tail -6
