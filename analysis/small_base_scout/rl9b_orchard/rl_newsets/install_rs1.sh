#!/bin/bash
# rs1 install on Orchard (login node; copies, md5s and one JSON pass over about 9,000 pool lines, no solver, no model).
# Inputs in this directory: impl_rs1/ (configs filled from the coordinator's specification, MD5SUMS on LF content) and
# SPEC.env (from SPEC.env.template). The start model is not installed here: rs1_prep/START.env is written on the
# coordinator's decision (START.env.cs3 / START.env.step6), and stages/87_rs1_9b.sh waits for it.
# Upload this directory (rl_newsets/) to $R9/rs1_prep/up, then: bash $R9/rs1_prep/up/install_rs1.sh
# Creates only new names: $R9/rs1_prep, $R9/impl_rs1, $R9/harness_rs1, $R9/pool_rs1 and, last, the chain stage
# dopt_sft/stages/87_rs1_9b.sh (temp name + mv). Nothing a running stage reads is written: lab27/t1c/harness_t1c,
# lab27/t1c/stack, lab27/t1c/pool2, lab27/r5work/pool, pool_r3h_9b and impl_cap1 are only read.
# Exit codes: 0 installed; 2 an input is missing or fails its md5; 3 SPEC-PENDING left; 4 pool assembly failed.
set -euo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; P=$R9/rs1_prep; U=$P/up; DS=$W/dopt_sft/stages
IMPL=$R9/impl_rs1; HARN=$R9/harness_rs1; POOL=$R9/pool_rs1; T1C=$R9/lab27/t1c; SRC=$R9/impl_cap1
cd $U
find . -type f \( -name '*.sh' -o -name '*.py' -o -name '*.yaml' -o -name '*.json' -o -name '*.env' -o -name '*.template' -o -name MD5SUMS \) -exec sed -i 's/\r$//' {} +
[ -s $U/SPEC.env ] || { echo "ABORT: $U/SPEC.env missing"; exit 2; }
source $U/SPEC.env
: "${FAMILIES:?}" "${POOL_SRC:?}" "${POOL_TRAIN:?}"
grep -v '^ *#' $U/impl_rs1/configs/b1_9b.yaml | grep -q 'SPEC-PENDING' && { echo "ABORT: b1_9b.yaml carries SPEC-PENDING"; exit 3; }
grep -q '"pending"' $U/impl_rs1/configs/adv_scale_seed_rs1.json && { echo "ABORT: the seed file carries the pending key"; exit 3; }
(cd $U/impl_rs1 && md5sum -c --quiet MD5SUMS) || { echo "ABORT: uploaded impl_rs1 fails its MD5SUMS"; exit 2; }
# the files that must equal impl_cap1's (everything but the changed ones)
for f in dopt_rl/__init__.py dopt_rl/adv.py dopt_rl/agent_loop.py dopt_rl/losses.py dopt_rl/pairs.py dopt_rl/ref_adapter.py \
         dopt_rl/reward.py configs/agent_loops_9b.yaml configs/adv_scale_seed_9b_u1.json scripts/ckpt_backup_loop.sh; do
  cmp -s $U/impl_rs1/$f $SRC/$f || { echo "ABORT: $f differs from impl_cap1's"; exit 2; }
done
# the stop rule's script is the copy the stages since cap4 ran
PRS=$(ls $R9/impl_cap5fv2/scripts/progress_rule.py $R9/impl_cap5fv/scripts/progress_rule.py $R9/impl_cap4v/scripts/progress_rule.py 2>/dev/null | head -1)
[ -n "$PRS" ] && cmp -s $U/impl_rs1/scripts/progress_rule.py $PRS || { echo "ABORT: progress_rule.py differs from the later stages copy ${PRS:-, none found}"; exit 2; }
bash -n $U/impl_rs1/scripts/b1_stage_9b.sh && bash -n $U/impl_rs1/scripts/host_solver_check.sh && bash -n $U/87_rs1_9b.sh
mkdir -p $P
# 1. code
if [ ! -e $IMPL ]; then
  rm -rf $IMPL.tmp && cp -a $U/impl_rs1 $IMPL.tmp && chmod +x $IMPL.tmp/scripts/*.sh && mv $IMPL.tmp $IMPL
elif ! diff -rq $U/impl_rs1 $IMPL > /dev/null; then
  # a changed upload replaces the installed code only while the stage has never started (no run directory)
  [ ! -e $R9/rs1 ] || { echo "ABORT: $IMPL differs from the upload and $R9/rs1 exists (the stage has started)"; exit 2; }
  rm -rf $IMPL.tmp && cp -a $U/impl_rs1 $IMPL.tmp && chmod +x $IMPL.tmp/scripts/*.sh \
    && mv $IMPL $IMPL.replaced_$(date +%m%d_%H%M%S) && mv $IMPL.tmp $IMPL
fi
# 2. harness: a copy of the T1pub collection's harness (55159df + t4_thermal_r2 + t2pub_airfoil + t1pub_analog)
if [ ! -e $HARN ]; then
  [ "$(cat $T1C/harness_t1c/COMMIT)" = 55159df ] || { echo "ABORT: harness_t1c is not 55159df"; exit 2; }
  (cd $T1C && grep ' harness_t1c/' MD5SUMS_t1c | md5sum -c --quiet) || { echo "ABORT: harness_t1c fails MD5SUMS_t1c"; exit 2; }
  rm -rf $HARN.tmp && cp -a $T1C/harness_t1c $HARN.tmp && find $HARN.tmp -name __pycache__ -type d -prune -exec rm -rf {} + && mv $HARN.tmp $HARN
fi
(cd $HARN && find dopt -type f -name '*.py' | sort | xargs md5sum) > $P/.HARNESS_RS1.md5.tmp && mv $P/.HARNESS_RS1.md5.tmp $P/HARNESS_RS1.md5
(cd $T1C/harness_t1c && md5sum -c --quiet $P/HARNESS_RS1.md5) || { echo "ABORT: harness_rs1 differs from harness_t1c"; exit 2; }
# 3. T1pub stack: the collection's own md5 lines for the stack files; the design0 acceptance script
(cd $T1C && grep ' stack/' MD5SUMS_t1c) > $P/.T1PUB_STACK.md5.tmp && mv $P/.T1PUB_STACK.md5.tmp $P/T1PUB_STACK.md5
(cd $T1C && md5sum -c --quiet $P/T1PUB_STACK.md5) || { echo "ABORT: T1pub stack fails its md5 lines"; exit 2; }
cp $T1C/up/t1c_d0_ok.py $P/.d0.tmp && mv $P/.d0.tmp $P/t1c_d0_ok.py
# 4. pool (train problems only; s_P by reward.objective_scale, never a witness)
if [ ! -e $POOL ]; then
  SA=(); for s in $POOL_SRC; do SA+=(--src "$s"); done
  TA=(); for t in $POOL_TRAIN; do TA+=(--train "$t"); done
  EA=(); for e in ${POOL_EXPECT:-}; do EA+=(--expect "$e"); done
  for e in ${POOL_PHASE:-}; do EA+=(--phase "$e"); done
  for e in ${POOL_ASIS:-}; do EA+=(--asis "$e"); done
  NA=(); [ -n "${POOL_NO_PROBLEM:-}" ] && NA=(--no-problem $POOL_NO_PROBLEM)
  python3 $IMPL/scripts/make_pool_rs1.py --out $POOL "${SA[@]}" "${TA[@]}" ${EA[@]+"${EA[@]}"} ${NA[@]+"${NA[@]}"} \
    > $P/make_pool.log 2> $P/make_pool.err || { echo "ABORT: pool assembly failed: $(tail -2 $P/make_pool.err)"; exit 4; }
fi
PSHA=$(sha1sum < $POOL/pool.jsonl | cut -c1-40)
[ "$PSHA" = "$(cat $POOL/pool.sha1)" ] || { echo "ABORT: $POOL/pool.sha1 does not match pool.jsonl"; exit 4; }
# 5. SPEC.env for the stage (the upload's file + the pool's sha1)
{ grep -v '^POOL_SHA1=' $U/SPEC.env; echo "POOL_SHA1=$PSHA"; } > $P/.SPEC.env.tmp && mv $P/.SPEC.env.tmp $P/SPEC.env
# 6. the chain stage, last
if [ ! -e $DS/87_rs1_9b.sh ] || { [ ! -e $R9/rs1 ] && ! cmp -s $U/87_rs1_9b.sh $DS/87_rs1_9b.sh; }; then
  cp $U/87_rs1_9b.sh $DS/.87_rs1_9b.tmp && chmod +x $DS/.87_rs1_9b.tmp && mv $DS/.87_rs1_9b.tmp $DS/87_rs1_9b.sh
fi
cmp -s $U/87_rs1_9b.sh $DS/87_rs1_9b.sh || { echo "ABORT: installed stage differs from the upload"; exit 2; }
echo "installed $(date '+%F %T'): stage md5 $(md5sum < $DS/87_rs1_9b.sh | cut -c1-8); impl $(md5sum < $IMPL/MD5SUMS | cut -c1-8); pool $(wc -l < $POOL/pool.jsonl) prefixes sha1 ${PSHA:0:12}"
[ -s $P/START.env ] && echo "start: $(grep -v '^#' $P/START.env | tr '\n' ' ')" || echo "start: $P/START.env not written yet (the stage waits for it)"
python3 -c "import json; r=json.load(open('$POOL/pool_report.json')); print(json.dumps({k: r[k] for k in ('by_stratum','problems','decision_states','s_P_null','dropped')}))"
