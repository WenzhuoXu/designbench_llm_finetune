#!/bin/bash
# mfr1 install (new files only; temp name + mv; CR stripped; md5s in mfr1_prep/MD5SUMS_mfr1). Uploads in mfr1_prep/up.
# Installs impl_mfr1, the stage body and eval files, the gate stages/98t_mfr1_9b.sh and the eval stage 98u_evalmfr1_9b.sh,
# the run dir mfr1 (START.env, VARIANT.yaml). GO is written separately once run_seed.sh and run_check.sh have passed.
set -euo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; X=$R9/mfr1_prep; U=$X/up; S=$W/dopt_sft/stages; T=$R9/.impl_mfr1.tmp
[ ! -e $R9/impl_mfr1 ] && [ ! -e $S/98t_mfr1_9b.sh ] && [ ! -e $S/98u_evalmfr1_9b.sh ] && [ ! -e $R9/mfr1 ] \
  || { echo "impl_mfr1, 98t, 98u or run dir exists"; exit 2; }
rm -rf $T && cp -r $U/impl_mfr1 $T
find $T -type f \( -name '*.py' -o -name '*.sh' -o -name '*.yaml' -o -name '*.json' -o -name '*.md' \) -exec sed -i 's/\r$//' {} +
find $T -name __pycache__ -prune -exec rm -rf {} +
(cd $T && rm -f MD5SUMS && find . -type f ! -name MD5SUMS | sort | xargs md5sum > MD5SUMS && md5sum -c --quiet MD5SUMS) && mv $T $R9/impl_mfr1
diff <(cd $R9/impl_cbr1 && sort -k2 MD5SUMS) <(cd $R9/impl_mfr1 && sort -k2 MD5SUMS) || true
put() {   # SRC DST [MODE]: CR stripped, temp name + mv
  tr -d '\r' < $1 > $2.new && { [ -z "${3:-}" ] || chmod $3 $2.new; } && mv $2.new $2
}
for f in make_stage_mfr1.py make_eval_mfr1.py eval_mfr1.sh readouts_mfr1.sh REFS_mfr1.env QUOTAS_mfr1.json SPEC.env \
         START_mfr1.env VARIANT_mfr1.yaml install_mfr1.sh check_mfr1.py; do
  put $U/$f $X/$f
done
chmod 755 $X/eval_mfr1.sh $X/readouts_mfr1.sh
put $U/run_98t_mfr1.sh $X/run_98t_mfr1.sh 755 && bash -n $X/run_98t_mfr1.sh
(cd $X && md5sum eval_mfr1.sh readouts_mfr1.sh REFS_mfr1.env > MD5SUMS_evalmfr1.tmp && mv MD5SUMS_evalmfr1.tmp MD5SUMS_evalmfr1)
for st in 98t_mfr1_9b 98u_evalmfr1_9b; do
  tr -d '\r' < $U/$st.sh > $S/.$st.sh.new && chmod 755 $S/.$st.sh.new && bash -n $S/.$st.sh.new && mv $S/.$st.sh.new $S/$st.sh
done
mkdir -p $R9/mfr1.tmp && cp $X/START_mfr1.env $R9/mfr1.tmp/START.env && cp $X/VARIANT_mfr1.yaml $R9/mfr1.tmp/VARIANT.yaml \
  && mv $R9/mfr1.tmp $R9/mfr1
(cd / && md5sum ${S#/}/98t_mfr1_9b.sh ${S#/}/98u_evalmfr1_9b.sh ${X#/}/run_98t_mfr1.sh ${X#/}/make_stage_mfr1.py \
   ${X#/}/make_eval_mfr1.py ${X#/}/MD5SUMS_evalmfr1 ${X#/}/QUOTAS_mfr1.json ${X#/}/SPEC.env ${X#/}/START_mfr1.env \
   ${R9#/}/mfr1/START.env ${R9#/}/mfr1/VARIANT.yaml ${R9#/}/impl_mfr1/MD5SUMS ${R9#/}/impl_mfr1/configs/b1_9b_mfr1.yaml \
   ${X#/}/ARCH_SEED.md5 ${X#/}/ANCHOR.md5 ${R9#/}/merged_fcr1g17.SHA1SUMS) > $X/MD5SUMS_mfr1.tmp && mv $X/MD5SUMS_mfr1.tmp $X/MD5SUMS_mfr1
(cd / && md5sum -c --quiet $X/MD5SUMS_mfr1) && echo "MD5SUMS_mfr1 ok"
grep -lr $'\r' $R9/impl_mfr1 $X/run_98t_mfr1.sh $S/98t_mfr1_9b.sh $S/98u_evalmfr1_9b.sh $X/eval_mfr1.sh && echo "CR FOUND" || echo "no CR"
cat $X/MD5SUMS_mfr1; ls $S | tail -6
