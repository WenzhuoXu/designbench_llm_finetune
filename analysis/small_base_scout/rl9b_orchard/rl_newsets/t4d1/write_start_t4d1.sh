#!/bin/bash
# t4d1: applies the start rule and writes t4d1_prep/START.env (temp name + mv) and START_DECISION.txt. Run by stage 89 on
# its node at the first start (CPU: the scorer's finishes on rs1's and cs3's 30 held-out T4 episodes each).
#   cs3    the supervised start (merged_run3) + fresh LoRA                                   (the default of the rule)
#   rs1    rs1's last checkpoint (the adapter stage 88 converted, rs1_eval/adapter_step<N>) merged on rs1's start in the
#          node's /tmp by stages 89 / 90 (merge_sft_adapter.py, 248 modules) + fresh LoRA; only when rs1 passes the rule
# rs1's start is read from rs1/START_USED.env. A start other than cs3 there would add the second bar (rs1 - cs3) and a
# two-step merge; rs1 runs from cs3 (rs1_prep/START_DECISION.txt, 12-14 01:15), so that case ends here with exit 4.
# Refuses when START.env exists (the run's checkpoints belong to one start).
set -uo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; P=$R9/t4d1_prep; RS=$R9/rs1; RE=$R9/rs1_eval
source $P/SPEC.env
export SCD=${SCD:-$R9/t4d1_score}; L=$SCD/t4rev/finn/t4d1
[ ! -e $P/START.env ] || { echo "ABORT: $P/START.env exists: $(grep -v '^#' $P/START.env | tr '\n' ' ')"; exit 2; }
[ -e $RS/DONE ] && [ -s $RS/START_USED.env ] || { echo "ABORT: rs1 has not stopped ($RS/DONE, START_USED.env)"; exit 3; }
unset START_NAME START_MODEL START_ADAPTER; source $RS/START_USED.env
[ "${START_NAME:-}" = cs3 ] && [ -z "${START_ADAPTER:-}" ] || { echo "ABORT: rs1's start is '${START_NAME:-?}', not cs3"; exit 4; }
RS_START=$START_MODEL
N=$(tr -dc 0-9 < $RS/ckpt_gpg/latest_checkpointed_iteration.txt 2>/dev/null)
X=$RE/meas/runs/sft/episodes_T4/rs1_qwen35_9b_g$N; AD=$RE/adapter_step$N
CHOICE=cs3; WHY=""; LINE=""
if [ ! -e $RE/meas/EVAL_DONE ] || [ "$(ls $X/*.jsonl 2>/dev/null | wc -l)" -ne 30 ]; then
  WHY="rs1's 30 held-out T4 episodes are not there ($X): the rule cannot be passed"
else
  bash $P/score_t4d1.sh cs3 "$CS3_T4/*.jsonl" > $SCD.start_cs3.log 2>&1 \
    && bash $P/score_t4d1.sh rs1g$N "$X/*.jsonl" cs3 > $SCD.start_rs1.log 2>&1 \
    || { echo "ABORT: scoring failed ($(tail -1 $SCD.start_cs3.log $SCD.start_rs1.log 2>/dev/null | tr '\n' ' ' | cut -c1-300))"; exit 3; }
  LINE=$(python3 $P/start_rule_t4d1.py $L rs1g$N cs3) || { echo "ABORT: start_rule_t4d1.py failed"; exit 3; }
  WHY="rule on $L/score_rs1g$N.json vs score_cs3.json (table $SCD/tables/score_rs1g${N}_vs_cs3.md)"
  echo "$LINE" | grep -q '"passes": true' && CHOICE=rs1
fi
if [ $CHOICE = rs1 ]; then
  [ -s $AD/adapter_model.safetensors ] || { echo "ABORT: $AD/adapter_model.safetensors missing (stage 88's conversion)"; exit 3; }
  { echo "# t4d1 start = rs1 step $N (adapter converted by stage 88) merged on rs1's start + fresh LoRA"
    echo "START_NAME=rs1g$N"; echo "START_ADAPTER=$AD"
    echo "START_ADAPTER_SHA1=$(sha1sum < $AD/adapter_model.safetensors | cut -d' ' -f1)"
    echo "START_PARENT=$RS_START"; echo "START_MODEL=/tmp/t4d1_start_rs1g$N"; } > $P/.START.env.tmp
else
  [ -s $R9/merged_run3/MERGE.json ] || { echo "ABORT: $R9/merged_run3/MERGE.json missing"; exit 3; }
  { echo "# t4d1 start = cs3 (merged_run3) + fresh LoRA"; echo "START_NAME=cs3"; echo "START_MODEL=$R9/merged_run3"; } > $P/.START.env.tmp
fi
{ echo "time: $(date '+%F %T') on $(hostname -s) job ${SLURM_JOB_ID:-none}"; echo "choice: $CHOICE"; echo "why: $WHY"; echo "rule: $LINE"; } > $P/START_DECISION.txt
mv $P/.START.env.tmp $P/START.env
echo "wrote $P/START.env (sha1 $(sha1sum < $P/START.env | cut -c1-12)): $(grep -v '^#' $P/START.env | tr '\n' ' ') | $LINE"
