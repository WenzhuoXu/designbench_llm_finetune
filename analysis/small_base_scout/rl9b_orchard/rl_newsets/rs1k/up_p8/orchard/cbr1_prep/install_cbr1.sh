#!/bin/bash
# cbr1 install (new files only; temp name + mv; CR stripped; md5s in cbr1_prep/MD5SUMS_cbr1). The gate stage
# stages/98r_cbr1_9b.sh is installed already; GO is written separately once the archive seed is checked.
set -euo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; X=$R9/cbr1_prep; U=$X/up; S=$W/dopt_sft/stages; T=$R9/.impl_cbr1.tmp
[ ! -e $R9/impl_cbr1 ] && [ ! -e $S/98s_evalcbr1_9b.sh ] && [ ! -e $R9/cbr1 ] || { echo "impl_cbr1, 98s or run dir exists"; exit 2; }
rm -rf $T && cp -r $U/impl_cbr1 $T
find $T -type f \( -name '*.py' -o -name '*.sh' -o -name '*.yaml' -o -name '*.json' \) -exec sed -i 's/\r$//' {} +
find $T -name __pycache__ -prune -exec rm -rf {} +
(cd $T && rm -f MD5SUMS && find . -type f ! -name MD5SUMS | sort | xargs md5sum > MD5SUMS && md5sum -c --quiet MD5SUMS) && mv $T $R9/impl_cbr1
diff <(cd $R9/impl_fcr1d && sort -k2 MD5SUMS) <(cd $R9/impl_cbr1 && sort -k2 MD5SUMS) || true
put() {   # SRC DST [MODE]: CR stripped, temp name + mv
  tr -d '\r' < $1 > $2.new && { [ -z "${3:-}" ] || chmod $3 $2.new; } && mv $2.new $2
}
for f in make_stage_cbr1.py make_eval_cbr1.py eval_cbr1.sh readouts_cbr1.sh REFS_cbr1.env QUOTAS_cbr1.json SPEC.env \
         START_cbr1.env VARIANT_cbr1.yaml install_cbr1.sh merge_fcr1g17.sh; do
  put $U/$f $X/$f
done
chmod 755 $X/eval_cbr1.sh $X/readouts_cbr1.sh
put $U/run_98r_cbr1.sh $X/run_98r_cbr1.sh 755 && bash -n $X/run_98r_cbr1.sh
(cd $X && md5sum eval_cbr1.sh readouts_cbr1.sh REFS_cbr1.env > MD5SUMS_evalcbr1.tmp && mv MD5SUMS_evalcbr1.tmp MD5SUMS_evalcbr1)
tr -d '\r' < $U/98s_evalcbr1_9b.sh > $S/.98s_evalcbr1_9b.sh.new && chmod 755 $S/.98s_evalcbr1_9b.sh.new \
  && bash -n $S/.98s_evalcbr1_9b.sh.new && mv $S/.98s_evalcbr1_9b.sh.new $S/98s_evalcbr1_9b.sh
mkdir -p $R9/cbr1.tmp && cp $X/START_cbr1.env $R9/cbr1.tmp/START.env && cp $X/VARIANT_cbr1.yaml $R9/cbr1.tmp/VARIANT.yaml \
  && mv $R9/cbr1.tmp $R9/cbr1
(cd / && md5sum ${S#/}/98r_cbr1_9b.sh ${S#/}/98s_evalcbr1_9b.sh ${X#/}/run_98r_cbr1.sh ${X#/}/make_stage_cbr1.py \
   ${X#/}/make_eval_cbr1.py ${X#/}/MD5SUMS_evalcbr1 ${X#/}/QUOTAS_cbr1.json ${X#/}/SPEC.env ${X#/}/START_cbr1.env \
   ${R9#/}/cbr1/START.env ${R9#/}/cbr1/VARIANT.yaml ${R9#/}/impl_cbr1/MD5SUMS ${R9#/}/impl_cbr1/configs/b1_9b_cbr1.yaml \
   ${R9#/}/merged_fcr1g17.SHA1SUMS) > $X/MD5SUMS_cbr1.tmp && mv $X/MD5SUMS_cbr1.tmp $X/MD5SUMS_cbr1
(cd / && md5sum -c --quiet $X/MD5SUMS_cbr1) && echo "MD5SUMS_cbr1 ok"
grep -lr $'\r' $R9/impl_cbr1 $X/run_98r_cbr1.sh $S/98s_evalcbr1_9b.sh $X/eval_cbr1.sh && echo "CR FOUND" || echo "no CR"
cat $X/MD5SUMS_cbr1; ls $S | tail -4
