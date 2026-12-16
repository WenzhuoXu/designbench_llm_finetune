#!/bin/bash
# install_p5.sh: installs path stage 4 (98f_rs1k3_9b: the rs1k repair RL, second pass) and its evaluation
# (98g_evalrs1k3_9b) behind 98e. New files only, each by temp name + mv; the prep directory first, the stage files
# last (98g before 98f, so 98f is never in the chain without its evaluation). Nothing installed is edited.
set -euo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; P=$R9/rs1_prep; K3=$R9/rs1k3_prep; S=$W/dopt_sft/stages
U=$(cd "$(dirname "$0")" && pwd); O=$U/out
say() { echo "$(date '+%F %T') [install p5] $*"; }
for f in $O/98f_rs1k3_9b.sh $O/98g_evalrs1k3_9b.sh $O/eval_rs1k3.sh $O/readouts_rs1k3.sh $U/decide_start_rs1k3.sh $U/REF_cs3_rs1k3.env; do
  [ -s $f ] || { say "ABORT: $f missing"; exit 1; }
  ! grep -q $'\r' $f || { say "ABORT: CR characters in $f"; exit 1; }
  bash -n $f
done
! grep -q $'\r' $U/start_rule_rs1k3.py || { say "ABORT: CR characters in start_rule_rs1k3.py"; exit 1; }
python3 -c "import ast,sys; ast.parse(open(sys.argv[1]).read())" $U/start_rule_rs1k3.py
for t in $K3 $R9/rs1k3 $R9/rs1k3_eval $S/98f_rs1k3_9b.sh $S/98g_evalrs1k3_9b.sh $S/98f_rs1k3_9b.done $S/98f_rs1k3_9b.failed $S/98g_evalrs1k3_9b.done $S/98g_evalrs1k3_9b.failed; do
  [ ! -e $t ] || { say "ABORT: $t exists"; exit 1; }
done
[ -e $S/98e_evalpath_9b.sh ] || { say "ABORT: stage 98e is not installed"; exit 1; }
(cd $P && md5sum -c --quiet MD5SUMS_evalk2); (cd $R9/t4d1p_prep && md5sum -c --quiet MD5SUMS_stage_p && md5sum -c --quiet MD5SUMS_path)
(cd $R9/impl_rs1k && md5sum -c --quiet MD5SUMS)
snap() { { md5sum $(ls $S/*.sh | grep -v -e 98f_rs1k3_9b.sh -e 98g_evalrs1k3_9b.sh) $(find $R9/t4d1p_prep $P -maxdepth 1 -type f | LC_ALL=C sort) 2>/dev/null || true; } | md5sum; }
BEFORE=$(snap)
D=$K3.tmp_p5; rm -rf $D; mkdir $D
cp $U/decide_start_rs1k3.sh $U/start_rule_rs1k3.py $U/REF_cs3_rs1k3.env $O/eval_rs1k3.sh $O/readouts_rs1k3.sh $D/
chmod 755 $D/*.sh
(cd $D && md5sum decide_start_rs1k3.sh start_rule_rs1k3.py > MD5SUMS_stage_k3 \
   && md5sum eval_rs1k3.sh readouts_rs1k3.sh REF_cs3_rs1k3.env ../rs1_prep/measure_orch_rs1.sh > MD5SUMS_evalk3 \
   && [ "$(wc -l < MD5SUMS_stage_k3)" -eq 2 ] && [ "$(wc -l < MD5SUMS_evalk3)" -eq 4 ])
mv $D $K3
(cd $K3 && md5sum -c --quiet MD5SUMS_stage_k3 && md5sum -c --quiet MD5SUMS_evalk3)
put() { cp $1 $2.tmp_p5; chmod 755 $2.tmp_p5; mv $2.tmp_p5 $2; }
put $O/98g_evalrs1k3_9b.sh $S/98g_evalrs1k3_9b.sh
put $O/98f_rs1k3_9b.sh $S/98f_rs1k3_9b.sh
cmp $O/98f_rs1k3_9b.sh $S/98f_rs1k3_9b.sh; cmp $O/98g_evalrs1k3_9b.sh $S/98g_evalrs1k3_9b.sh
cmp $O/eval_rs1k3.sh $K3/eval_rs1k3.sh; cmp $O/readouts_rs1k3.sh $K3/readouts_rs1k3.sh
cmp $U/decide_start_rs1k3.sh $K3/decide_start_rs1k3.sh; cmp $U/start_rule_rs1k3.py $K3/start_rule_rs1k3.py; cmp $U/REF_cs3_rs1k3.env $K3/REF_cs3_rs1k3.env
say "installed copies equal the built files"
AFTER=$(snap)
[ "$AFTER" = "$BEFORE" ] && say "existing files unchanged" || say "WARNING: an existing file's md5 changed"
say "chain order from here: $(ls $S/*.sh | LC_ALL=C sort | while read f; do b=$(basename $f .sh); [ -e $S/$b.done ] || [ -e $S/$b.failed ] || printf '%s ' $b; done)"
md5sum $S/98f_rs1k3_9b.sh $S/98g_evalrs1k3_9b.sh $K3/*
