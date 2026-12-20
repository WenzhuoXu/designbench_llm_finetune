#!/bin/bash
# fcr1 install (new files only; temp name + mv; CR stripped; md5s recorded in fcr1_prep/INSTALL.md5). GO is written last.
set -euo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; X=$R9/fcr1_prep; U=$X/up; S=$W/dopt_sft/stages; RUN=$R9/fcr1
[ ! -e $R9/impl_fcr1 ] || { echo "impl_fcr1 exists"; exit 2; }
[ ! -e $S/98q_evalfcr1_9b.sh ] && [ ! -e $X/GO ] || { echo "98q or GO exists"; exit 2; }
(cd $R9/.impl_fcr1.tmp && md5sum -c --quiet MD5SUMS) && mv $R9/.impl_fcr1.tmp $R9/impl_fcr1
put() { tr -d '\r' < $U/$1 > $2.tmp.$$ && chmod ${3:-644} $2.tmp.$$ && mv $2.tmp.$$ $2; }
for f in run_98p_fcr1.sh eval_fcr1.sh readouts_fcr1.sh; do put $f $X/$f 755; done
for f in SPEC.env QUOTAS_fcr1.json REFS_fcr1.env make_stage_fcr1.py make_eval_fcr1.py; do put $f $X/$f; done
mkdir -p $RUN
[ -e $RUN/START.env ] || put START_fcr1.env $RUN/START.env
[ -e $RUN/VARIANT.yaml ] || put VARIANT_fcr1.yaml $RUN/VARIANT.yaml
(cd $X && md5sum eval_fcr1.sh readouts_fcr1.sh REFS_fcr1.env > MD5SUMS_evalfcr1.tmp && mv MD5SUMS_evalfcr1.tmp MD5SUMS_evalfcr1)
(cd $X && md5sum -c --quiet MD5SUMS_evalfcr1)
put 98q_evalfcr1_9b.sh $S/.98q_evalfcr1_9b.sh.new 755 && mv $S/.98q_evalfcr1_9b.sh.new $S/98q_evalfcr1_9b.sh
bash -n $X/run_98p_fcr1.sh && bash -n $X/eval_fcr1.sh && bash -n $X/readouts_fcr1.sh && bash -n $S/98q_evalfcr1_9b.sh
grep -c $'\r' $X/run_98p_fcr1.sh $S/98q_evalfcr1_9b.sh $X/eval_fcr1.sh || true
(cd $X && md5sum run_98p_fcr1.sh eval_fcr1.sh readouts_fcr1.sh SPEC.env QUOTAS_fcr1.json REFS_fcr1.env MD5SUMS_evalfcr1 q_table_fcr1.json; \
 md5sum $S/98p_fcr1_9b.sh $S/98q_evalfcr1_9b.sh $RUN/START.env $RUN/VARIANT.yaml; md5sum $R9/impl_fcr1/MD5SUMS) > $X/INSTALL.md5.tmp && mv $X/INSTALL.md5.tmp $X/INSTALL.md5
cat $X/INSTALL.md5
date '+%F %T' > $X/GO.tmp && mv $X/GO.tmp $X/GO
echo "GO written $(cat $X/GO)"
