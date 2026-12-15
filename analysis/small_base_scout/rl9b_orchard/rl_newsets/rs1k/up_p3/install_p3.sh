#!/bin/bash
# Path stage 3, install (coordinator 12-15 09:30): new directory dopt_b1_9b/t4d1p_prep, chain stages 98c / 98d, and the
# parent-reference file of stage 98b (rs1_prep/REF_PARENT_rs1k2.env). New files only, each by temp name + mv.
set -euo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; P=$R9/rs1_prep; T4=$R9/t4d1_prep; PP=$R9/t4d1p_prep; S=$W/dopt_sft/stages; O=$P/up_p3/out; L=$W/dopt_sft
cd $O
for f in 98c_t4d1p_9b.sh 98d_evalt4d1p_9b.sh eval_t4d1p.sh decide_start_t4d1p.sh; do bash -n $f; done
python3 -m py_compile start_rule_t4d1p.py && rm -rf __pycache__
if grep -rl $'\r' $O; then echo "ABORT: CR characters"; exit 2; fi
for t in $PP $S/98c_t4d1p_9b.sh $S/98d_evalt4d1p_9b.sh $R9/t4d1p $R9/t4d1p_eval $P/REF_PARENT_rs1k2.env $S/98b_evalrs1k2_9b.done $S/98b_evalrs1k2_9b.failed $R9/rs1k2_eval; do
  [ ! -e $t ] || { echo "ABORT: $t exists"; exit 2; }
done
[ "$(ls $L/logs | grep -c '^98[bcd]_')" -eq 0 ] || { echo "ABORT: a chain log of 98b / 98c / 98d exists"; exit 2; }
(cd $T4 && md5sum -c --quiet MD5SUMS_stage_c2) && (cd $R9/impl_t4d1 && md5sum -c --quiet MD5SUMS) && (cd $P && md5sum -c --quiet MD5SUMS_evalk2) && echo "MD5SUMS_stage_c2, impl_t4d1/MD5SUMS, MD5SUMS_evalk2 pass"
[ -s $R9/t4d1c/QUOTAS.json ] && [ -d $R9/t4d1c/fin_cache ] && [ -e $R9/t4d1c/DONE ] && [ -s $R9/merged_lab27s8/MERGE.json ] && [ -s $R9/merged_lab27s8.SHA1SUMS ] && echo "t4d1c quotas / fin_cache / DONE and merged_lab27s8 present"
keep() { md5sum $S/*.sh $P/*.sh $P/*.env* $P/MD5SUMS* $T4/*.sh $T4/*.py $T4/*.env $T4/MD5SUMS_stage_c2 $R9/impl_t4d1/MD5SUMS $R9/t4d1c/QUOTAS.json $R9/rs1k2/START_USED.env $P/start_ref/lab27s8.T1pub.MD5SUMS; }
before=$(keep | md5sum)
D=$R9/.t4d1p_prep.tmp; rm -rf $D; mkdir $D
cp eval_t4d1p.sh decide_start_t4d1p.sh start_rule_t4d1p.py $D/ && chmod 755 $D/eval_t4d1p.sh $D/decide_start_t4d1p.sh
(cd $D && md5sum eval_t4d1p.sh decide_start_t4d1p.sh start_rule_t4d1p.py ../t4d1_prep/score_t4d1.sh ../t4d1_prep/merge_start_t4d1.sh \
   ../t4d1_prep/start_rule_t4d1.py ../t4d1_prep/SPEC.env ../t4d1_prep/kit/KIT.md5 > MD5SUMS_stage_p && [ "$(wc -l < MD5SUMS_stage_p)" -eq 8 ])
mv $D $PP
(cd $PP && md5sum -c --quiet MD5SUMS_stage_p) && echo "MD5SUMS_stage_p passes"
cp REF_PARENT_rs1k2.env $P/.REF_PARENT_rs1k2.env.tmp && mv $P/.REF_PARENT_rs1k2.env.tmp $P/REF_PARENT_rs1k2.env
for f in 98d_evalt4d1p_9b.sh 98c_t4d1p_9b.sh; do cp $f $S/.$f.tmp && chmod 755 $S/.$f.tmp && mv $S/.$f.tmp $S/$f; done
after=$(keep | md5sum)
# the two new stage files and the new reference file are in the listing after the install: compare without them
after2=$( { md5sum $(ls $S/*.sh | grep -v '98[cd]_') $(ls $P/*.sh) $(ls $P/*.env* | grep -v '/REF_PARENT_rs1k2.env$') $P/MD5SUMS* $T4/*.sh $T4/*.py $T4/*.env $T4/MD5SUMS_stage_c2 $R9/impl_t4d1/MD5SUMS $R9/t4d1c/QUOTAS.json $R9/rs1k2/START_USED.env $P/start_ref/lab27s8.T1pub.MD5SUMS; } | md5sum)
[ "$before" = "$after2" ] && echo "existing files unchanged" || echo "WARNING: an existing file changed"
cmp $O/98c_t4d1p_9b.sh $S/98c_t4d1p_9b.sh && cmp $O/98d_evalt4d1p_9b.sh $S/98d_evalt4d1p_9b.sh && cmp $O/eval_t4d1p.sh $PP/eval_t4d1p.sh \
  && cmp $O/decide_start_t4d1p.sh $PP/decide_start_t4d1p.sh && cmp $O/start_rule_t4d1p.py $PP/start_rule_t4d1p.py && cmp $O/REF_PARENT_rs1k2.env $P/REF_PARENT_rs1k2.env \
  && echo "installed copies equal the built files"
echo "--- chain order, C locale then en_US.UTF-8"
ls $S/*.sh | LC_ALL=C sort | tail -n 7 | xargs -n1 basename | tr '\n' ' '; echo
ls $S/*.sh | LC_ALL=en_US.UTF-8 sort | tail -n 7 | xargs -n1 basename | tr '\n' ' '; echo
echo "--- md5"
md5sum $S/98c_t4d1p_9b.sh $S/98d_evalt4d1p_9b.sh $PP/eval_t4d1p.sh $PP/decide_start_t4d1p.sh $PP/start_rule_t4d1p.py $PP/MD5SUMS_stage_p $P/REF_PARENT_rs1k2.env
tail -n 2 $L/LOG.txt
echo "installed $(date '+%F %T')"
