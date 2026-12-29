#!/bin/bash
# compose.sh: the config resolves with both starts; every variable the launcher exports gets a stand-in
R9=/project/community/wxu2/dopt_b1_9b; C=$R9/impl_gst18/configs
for v in $(grep -oE 'oc.env:[A-Z0-9_]+' $C/b1_9b_gst18.yaml | cut -d: -f2 | sort -u); do case $v in DOPT_GST18_ADAPTER) ;; DOPT_AGENT_THREADS|DOPT_B1_CPUS) export $v=3 ;; *) export $v=${!v:-/x/$v} ;; esac; done
export DOPT_B1_CONFIGS=$C HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 DOPT_SGO_STOP_ID=248069 DOPT_SGO_EOS_IDS=248046
unset DOPT_GST18_ADAPTER; /project/community/wxu2/envs/verl/bin/python $R9/gst18_prep/check/compose.py $C b1_9b_gst18
export DOPT_GST18_ADAPTER=$R9/tlc17b_eval/adapter_step112; /project/community/wxu2/envs/verl/bin/python $R9/gst18_prep/check/compose.py $C b1_9b_gst18 | head -1
