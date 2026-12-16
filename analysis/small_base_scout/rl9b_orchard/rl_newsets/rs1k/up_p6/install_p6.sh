#!/bin/bash
# install_p6.sh: installs path stage 5 (98h_imp1_9b: imp1, circuits after feasibility) and its evaluation
# (98i_evalimp1_9b) behind 98g. New files only, each by temp name + mv; the prep files first, the stage files last
# (98i before 98h, so 98h is never in the chain without its evaluation). Nothing installed is edited.
# Needs the trainer and pool build in place: impl_imp1 (MD5SUMS), pool_imp1b (pool.jsonl), imp1_prep/SPEC.env.
# Definition: coordinator 12-16 01:40 (reward lsv1, gamma 1, draw 87 / 16 / 14 / 11, window 2) without the hand-off (owner
# 12-16 05:40); harness_rs1 everywhere.
set -euo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; P=$R9/rs1_prep; I5=$R9/imp1_prep; S=$W/dopt_sft/stages
IMPL=$R9/impl_imp1; POOL=$R9/pool_imp1b
U=$(cd "$(dirname "$0")" && pwd); O=$U/out
say() { echo "$(date '+%F %T') [install p6] $*"; }
for f in $O/98h_imp1_9b.sh $O/98i_evalimp1_9b.sh $O/eval_imp1.sh $U/readouts_imp1.sh $U/decide_start_imp1.sh; do
  [ -s $f ] || { say "ABORT: $f missing"; exit 1; }
  ! grep -q $'\r' $f || { say "ABORT: CR characters in $f"; exit 1; }
  bash -n $f
done
! grep -q $'\r' $U/start_rule_imp1.py || { say "ABORT: CR characters in start_rule_imp1.py"; exit 1; }
python3 -c "import ast,sys; ast.parse(open(sys.argv[1]).read())" $U/start_rule_imp1.py
for t in $R9/imp1 $R9/imp1_eval $S/98h_imp1_9b.sh $S/98i_evalimp1_9b.sh $S/98h_imp1_9b.done $S/98h_imp1_9b.failed $S/98i_evalimp1_9b.done $S/98i_evalimp1_9b.failed \
         $I5/decide_start_imp1.sh $I5/start_rule_imp1.py $I5/eval_imp1.sh $I5/readouts_imp1.sh $I5/MD5SUMS_stage_i5 $I5/MD5SUMS_evali5; do
  [ ! -e $t ] || { say "ABORT: $t exists"; exit 1; }
done
[ -e $S/98g_evalrs1k3_9b.sh ] || { say "ABORT: stage 98g is not installed"; exit 1; }
[ ! -e $S/98g_evalrs1k3_9b.done ] || say "NOTE: stage 98g is already done"
# ---- the trainer, pool and spec of imp1, as stage 98h checks them
[ -s $I5/SPEC.env ] || { say "ABORT: $I5/SPEC.env missing"; exit 1; }
! grep -q $'\r' $I5/SPEC.env || { say "ABORT: CR characters in SPEC.env"; exit 1; }
( set +u; source $I5/SPEC.env
  [ -n "$FAMILIES" ] && [ -n "$POOL_SHA1" ] || { echo "SPEC.env lacks FAMILIES or POOL_SHA1"; exit 1; }
  [ "$(sha1sum < $POOL/pool.jsonl | cut -c1-40)" = "$POOL_SHA1" ] || { echo "pool.jsonl sha1 is not SPEC.env's POOL_SHA1"; exit 1; }
  for f in ${HOST_CHECK_FILES:-}; do [ -s $f ] || { echo "HOST_CHECK_FILES: $f missing"; exit 1; }; done
  echo "SPEC.env: FAMILIES '$FAMILIES', T1PUB ${T1PUB:-1}, POOL_SHA1 $POOL_SHA1, pool $(wc -l < $POOL/pool.jsonl) prefixes" ) \
  || { say "ABORT: the spec / pool check failed"; exit 1; }
[ -s $IMPL/scripts/b1_stage_9b.sh ] && (cd $IMPL && md5sum -c --quiet MD5SUMS) || { say "ABORT: $IMPL lacks scripts/b1_stage_9b.sh or fails its MD5SUMS"; exit 1; }
! grep -rlq $'\r' $IMPL || { say "ABORT: CR characters in $IMPL: $(grep -rl $'\r' $IMPL | tr '\n' ' ')"; exit 1; }
C=$IMPL/configs/b1_9b.yaml
! { grep -v '^ *#' $C | grep -q 'SPEC-PENDING'; } || { say "ABORT: $C carries SPEC-PENDING lines"; exit 1; }
! grep -q '"pending"' $IMPL/configs/adv_scale_seed_rs1.json || { say "ABORT: the scale seed carries the pending key"; exit 1; }
grep -q '^    use_kl_loss: true' $C && grep -q '^    kl_loss_coef: 0.05' $C && grep -q '^    kl_loss_type: low_var_kl' $C \
  && grep -q '^  save_freq: 1' $C && grep -q '^    enable_sleep_mode: true' $C && grep -q '^    enforce_eager: false' $C \
  || { say "ABORT: $C lacks KL 0.05 / save_freq 1 / sleep mode / enforce_eager false"; exit 1; }
grep -q '^  dopt_cell_counts: {T1pub: {improve: 87, repair: 16}, T3: {repair: 14}, T4: {repair: 11}}' $C \
  && grep -q '^  dopt_cell_reward: {T1pub: {improve: lsv1, repair: rs1k}, T3: {repair: rs1k}, T4: {repair: rs1k}}' $C \
  && grep -q '^  dopt_cell_gamma: {T1pub: {improve: 1.0}}' $C && grep -q '^  dopt_cell_window: {T1pub: {improve: 2, repair: 2}, T3: {repair: 2}, T4: {repair: 2}}' $C \
  || { say "ABORT: $C lacks imp1's cells (87 / 16 / 14 / 11, lsv1, gamma 1, window 2)"; exit 1; }
python3 -c "import json,sys; a=json.load(open(sys.argv[1]))['s']; b=json.load(open(sys.argv[2]))['s']; sys.exit(0 if a==b and a else 1)" \
  $IMPL/configs/s_table_imp1.json $I5/s_table.json || { say "ABORT: impl s table differs from imp1_prep/s_table.json"; exit 1; }
[ -d $POOL/lsearch_seed ] || say "NOTE: $POOL/lsearch_seed missing: every search runs in the stage"
(cd $R9/harness_rs1 && md5sum -c --quiet $P/HARNESS_RS1.md5); (cd $R9/lab27/t1c && md5sum -c --quiet $P/T1PUB_STACK.md5)
(cd $R9/rs1k3_prep && md5sum -c --quiet MD5SUMS_stage_k3 && md5sum -c --quiet MD5SUMS_evalk3); (cd $R9/impl_rs1k && md5sum -c --quiet MD5SUMS)
[ "$(sha1sum < $R9/pool_rs1/pool.jsonl | cut -c1-40)" = 20892ee96f890e822e88b4f80d17e354dcabde11 ] || { say "ABORT: pool_rs1/pool.jsonl is not the installed one"; exit 1; }
snap() { { md5sum $(ls $S/*.sh | grep -v -e 98h_imp1_9b.sh -e 98i_evalimp1_9b.sh) $(find $R9/rs1k3_prep $R9/t4d1p_prep $R9/t4d1_prep $P $R9/impl_rs1k -maxdepth 2 -type f | LC_ALL=C sort) 2>/dev/null || true; } | md5sum; }
BEFORE=$(snap)
put() { cp $1 $2.tmp_p6; chmod ${3:-755} $2.tmp_p6; mv $2.tmp_p6 $2; }
put $U/decide_start_imp1.sh $I5/decide_start_imp1.sh
put $U/start_rule_imp1.py $I5/start_rule_imp1.py 644
put $O/eval_imp1.sh $I5/eval_imp1.sh
put $U/readouts_imp1.sh $I5/readouts_imp1.sh
(cd $I5 && md5sum decide_start_imp1.sh start_rule_imp1.py SPEC.env > .MD5SUMS_stage_i5.tmp_p6 \
   && md5sum eval_imp1.sh readouts_imp1.sh ../rs1_prep/measure_orch_rs1.sh ../t4d1_prep/score_t4d1.sh ../t4d1_prep/start_rule_t4d1.py > .MD5SUMS_evali5.tmp_p6 \
   && [ "$(wc -l < .MD5SUMS_stage_i5.tmp_p6)" -eq 3 ] && [ "$(wc -l < .MD5SUMS_evali5.tmp_p6)" -eq 5 ] \
   && mv .MD5SUMS_stage_i5.tmp_p6 MD5SUMS_stage_i5 && mv .MD5SUMS_evali5.tmp_p6 MD5SUMS_evali5 \
   && md5sum -c --quiet MD5SUMS_stage_i5 && md5sum -c --quiet MD5SUMS_evali5)
put $O/98i_evalimp1_9b.sh $S/98i_evalimp1_9b.sh
put $O/98h_imp1_9b.sh $S/98h_imp1_9b.sh
cmp $O/98h_imp1_9b.sh $S/98h_imp1_9b.sh; cmp $O/98i_evalimp1_9b.sh $S/98i_evalimp1_9b.sh
cmp $O/eval_imp1.sh $I5/eval_imp1.sh; cmp $U/readouts_imp1.sh $I5/readouts_imp1.sh
cmp $U/decide_start_imp1.sh $I5/decide_start_imp1.sh; cmp $U/start_rule_imp1.py $I5/start_rule_imp1.py
say "installed copies equal the built files"
AFTER=$(snap)
[ "$AFTER" = "$BEFORE" ] && say "existing files unchanged" || say "WARNING: an existing file's md5 changed"
say "chain order from here: $(ls $S/*.sh | LC_ALL=C sort | while read f; do b=$(basename $f .sh); [ -e $S/$b.done ] || [ -e $S/$b.failed ] || printf '%s ' $b; done)"
md5sum $S/98h_imp1_9b.sh $S/98i_evalimp1_9b.sh $I5/decide_start_imp1.sh $I5/start_rule_imp1.py $I5/eval_imp1.sh $I5/readouts_imp1.sh $I5/SPEC.env $I5/MD5SUMS_stage_i5 $I5/MD5SUMS_evali5 $IMPL/MD5SUMS $I5/s_table.json $POOL/pool.jsonl
