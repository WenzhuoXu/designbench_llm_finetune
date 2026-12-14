#!/bin/bash
# Writes rs1's one start variable, rs1_prep/START.env, by temp name + mv (stage 87 waits for the file):
#   bash write_start.sh cs3      the supervised start cs3 (merged_run3), stored held-out episodes rs1_prep/start_ref/cs3
#   bash write_start.sh step6    the lab27 step-6 adapter (lab27/step6/work/run/final): its sha1 is taken here, its
#                                stage-86 T1pub held-out episodes are copied to rs1_prep/start_ref/lab27s6/T1pub; T4 and
#                                T3 start episodes are measured by stage 88
# Refuses when START.env exists (the run's checkpoints belong to one start).
set -euo pipefail
R9=/project/community/wxu2/dopt_b1_9b; P=$R9/rs1_prep; S6=$R9/lab27/step6
[ ! -e $P/START.env ] || { echo "ABORT: $P/START.env exists: $(grep -v '^#' $P/START.env | tr '\n' ' ')"; exit 2; }
case ${1:-} in
  cs3)
    [ -s $R9/merged_run3/MERGE.json ] && [ "$(ls $P/start_ref/cs3/*/*.jsonl | wc -l)" -eq 72 ] || { echo "ABORT: merged_run3 or the cs3 episodes missing"; exit 3; }
    cp $P/START.env.cs3 $P/.START.env.tmp ;;
  step6)
    AD=$S6/work/run/final; X=$S6/work/meas/runs/sft/episodes_T1pub/lab27s6_qwen35_9b; D=$P/start_ref/lab27s6/T1pub
    [ -e $S6/work/TRAIN_DONE ] && [ -s $AD/adapter_model.safetensors ] || { echo "ABORT: step 6 not trained ($AD)"; exit 3; }
    [ -e $S6/work/meas/EVAL_DONE ] && [ "$(ls $X/*.jsonl | wc -l)" -eq 12 ] || { echo "ABORT: stage 86's 12 T1pub episodes not there ($X)"; exit 3; }
    rm -rf $D.tmp; mkdir -p $D.tmp && cp $X/*.jsonl $D.tmp/ && rm -rf $D && mv $D.tmp $D
    sed -e "s/^START_ADAPTER_SHA1=.*/START_ADAPTER_SHA1=$(sha1sum < $AD/adapter_model.safetensors | cut -d' ' -f1)/" $P/START.env.step6 > $P/.START.env.tmp
    grep -q '^START_ADAPTER_SHA1=[0-9a-f]\{40\}$' $P/.START.env.tmp || { echo "ABORT: sha1 not written"; rm -f $P/.START.env.tmp; exit 3; } ;;
  *) echo "usage: write_start.sh cs3|step6"; exit 2 ;;
esac
mv $P/.START.env.tmp $P/START.env
echo "wrote $P/START.env (sha1 $(sha1sum < $P/START.env | cut -c1-12)):"; grep -v '^#' $P/START.env
