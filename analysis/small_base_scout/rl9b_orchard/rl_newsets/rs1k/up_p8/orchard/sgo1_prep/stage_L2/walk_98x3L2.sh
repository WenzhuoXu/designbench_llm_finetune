#!/bin/bash
# walk_98x.sh X STEP: the 98x_sgo1_9b launch path once on CPU (no GPU, no trainer start, no teacher server), with the
# interpreter and environment each step uses (cbd1_prep/s5e/walk_98v5e.sh's form).
#   STEP tok    under the harness Python (python_pinned, PYTHONPATH harness_rs1:impl_sgo1): tok_align_sgo.py on the pool
#               (9B render vs 27B render of real first decisions of every cell, token by token); writes
#               $B/token_ids.env (STOP_ID, THINK_OPEN, EOS_IDS of the 9B tokenizer when both tokenizers agree)
#   STEP run    (1) run_98x_sgo1L2.sh up to the teacher staging (every md5, import, config grep, token-id and pool check)
#               with RUN = $R9/sgo1_walk; (2) sgo_stage_9b.sh's checks before the teacher servers; (3) in that shell, under
#               the trainer Python: walk_sgo.py (config, pool draws of three updates, state round trip, loss registry,
#               trainer module, teacher client, teacher vLLM flags). rc 0 writes $B/WALK_OK.
set -uo pipefail
X=$1; STEP=$2
W=/project/community/wxu2; R9=$W/dopt_b1_9b; B=$R9/sgo1_build
IMPL=$R9/impl_sgo1L2; HARN=$R9/harness_rs1; POOL=${SGO1_POOL:-$R9/pool_sgo1}; RUN=$R9/sgo1L2_walk
SNAP=$R9/cbd1_s1/hf/models--Qwen--Qwen3.8-27B/snapshots/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0
FPY=$W/dopt/solvers/bin/python_pinned; VPY=$W/envs/verl/bin/python
if [ "$STEP" = tok ]; then
  source $X/START.env 2>/dev/null || source $R9/cbd1_s5e/START.env
  ( source $W/dopt/solvers/env.sh; [ -f $W/dopt/solvers/env_pinned.sh ] && source $W/dopt/solvers/env_pinned.sh
    export DOPT_SGO_BC_DIR=$R9/cbd1_s1/code DOPT_B1_9B_T1PUB_STACK=$R9/lab27/t1c/stack DOPT_AGFEAS=$R9/lab27/t1c/stack/agfeas
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1 PYTHONPATH=$HARN:$IMPL
    $FPY $X/tok_align_sgo.py $POOL/pool.jsonl $START_MODEL $SNAP 4 ) > $B/tok_align.jsonl 2> $B/tok_align.err; rc=$?
  tail -1 $B/tok_align.jsonl; echo "rc=$rc"
  [ $rc -eq 0 ] || { tail -5 $B/tok_align.err; exit 1; }
  python3 - $B/tok_align.jsonl > $B/token_ids.env.tmp <<'PY' && mv $B/token_ids.env.tmp $B/token_ids.env && cat $B/token_ids.env
import json, sys
r = json.loads(open(sys.argv[1]).readline())
s = r["ids_student"]
print(f"STOP_ID={s['stop']}")
print("THINK_OPEN=" + ",".join(str(x) for x in s["think_open"]))
print("EOS_IDS=" + ",".join(str(x) for x in sorted({s["im_end"], s["eos"]} - {None})))
PY
  exit $?
fi
rm -rf $RUN
echo "== 1. run_98x_sgo1L2.sh up to the teacher staging"
SGO1_WALK_X=$X SGO1_WALK_RUN=$RUN CHAIN_DIR=$W/dopt_sft bash $X/run_98x_sgo1L2.sh; rc=$?; echo "rc=$rc"
[ $rc -eq 0 ] && [ ! -e $RUN/ABORTED ] || { cat $RUN/ABORTED 2>/dev/null; exit 1; }
cat $RUN/checks/token_ids.txt
source $X/SPEC.env; source $X/START.env
export DOPT_B1_9B_MODEL=$START_MODEL DOPT_B1_9B_IMPL=$IMPL DOPT_B1_9B_RUN=$RUN DOPT_B1_9B_POOL=$POOL DOPT_B1_9B_HARNESS=$HARN
export DOPT_B1_9B_FAMILIES="$FAMILIES" DOPT_B1_9B_CONFIG_NAME=b1_9b_sgo1 DOPT_B1_9B_T1PUB_STACK=$R9/lab27/t1c/stack
export DOPT_T4D1_KIT=$R9/t4d1_prep/kit DOPT_T4D1_FIN_CACHE=$RUN/fin_cache DOPT_T4D1_FIN_PYTHON=$FPY DOPT_T4D1_FIN_SITE=$R9/t4d1_prep/site
export DOPT_PKB1_T3_KIT=$R9/pkb1_prep/kit_t3 DOPT_PKB1_T3_FIN_CACHE=$RUN/fin_cache_t3 DOPT_PKB1_QUOTAS=""
export DOPT_SGO_TEACHER_MODEL=$SNAP DOPT_SGO_TEACHER_TOK=$SNAP DOPT_SGO_STOP_ID=$STOP_ID DOPT_SGO_THINK_OPEN=$THINK_OPEN
export DOPT_SGO_EOS_IDS=$EOS_IDS DOPT_SGO_BC_DIR=$R9/cbd1_s1/code DOPT_SGO_T2PUB_ANCHORS=$R9/mfr1_prep/anchor_t2pub/pool.jsonl
export DOPT_SGO_T3_ANCHORS=$R9/pool_pkb1/pool.jsonl DOPT_SGO_TOPK=5 DOPT_SGO_CONC=8
echo "== 2. sgo_stage_9b.sh checks before the teacher servers (its own lines, RUN = $RUN; teacher weights read from the snapshot)"
sed -n '1,/^# ── teacher servers ──/p' $IMPL/scripts/sgo_stage_9b.sh | grep -v '^# ── teacher servers ──' \
  | sed 's|\[ -e \$TMODEL/.copied \]|[ -s $TMODEL/config.json ]|' > $RUN/sgo_stage_head.sh
echo 'echo "stage checks passed: CONFIG=$CONFIG_NAME DOPT_PYTHON=$DOPT_PYTHON PYTHONPATH=$PYTHONPATH"' >> $RUN/sgo_stage_head.sh
# the variables sgo_stage_9b.sh exports between the teacher start and the trainer start (teacher URLs: placeholders)
echo 'M=sgo; export DOPT_SGO_TEACHER_URLS=http://127.0.0.1:1,http://127.0.0.1:2 DOPT_B1_CKPT=$RUN/ckpt_$M DOPT_B1_ROLLOUT_DIR=$RUN/rollouts_$M DOPT_B1_EXP=b1_$M DOPT_B1_INIT_STATE="" DOPT_B1_RAY_TMP=/tmp/rb1_walk_$$' >> $RUN/sgo_stage_head.sh
echo 'echo "== 3. config, pool draws, loss, trainer, teacher client, vLLM flags under $VPY in the stage shell (cwd $RUN)"' >> $RUN/sgo_stage_head.sh
echo 'cd $RUN && $VPY '$X'/walk_sgo.py $IMPL/configs $CONFIG_NAME 2>&1 | grep -v "Warning\|warn("; exit ${PIPESTATUS[0]}' >> $RUN/sgo_stage_head.sh
bash $RUN/sgo_stage_head.sh; rc=$?; echo "rc=$rc"
[ $rc -eq 0 ] && date > $B/${WALK_MARK:-WALK_OK}
exit $rc
