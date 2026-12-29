#!/bin/bash
# install_ek2.sh kit | stage: d2u_ek (reading of diag2_t4_unpin_rl) from this template folder; `stage` puts the reading stage on the chain
set -euo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; G=$R9/rev29_prep/diag2/d2_ek; ST=$W/dopt_sft/stages; D=$R9/d2u_ek; ME=98zz_zl2readdiag2_9b
gen() {   # SRC DST MODE
  sed -e "s#@A@#d2u#g; s#@RUN@#diag2_t4_unpin_rl#g; s#@ME@#$ME#g; s#@TRAIN@#98zz_zl1diag2t4_9b#g; s#@FAMS@#T4 T1pub T3 T2pub#g" $1 > $2.tmp$$
  ! grep -q $'\r' $2.tmp$$ || { echo "$1 holds CR"; exit 1; }; ! grep -nE '@[A-Z]+@' $2.tmp$$ || { echo "$1: placeholder left"; exit 1; }
  chmod $3 $2.tmp$$; mv $2.tmp$$ $2; }
case $1 in
kit)
  [ ! -e $D/MD5_stage.txt ] || { echo "$D is installed"; exit 1; }; mkdir -p $D/data
  for f in eval_d1.sh measure_orch_d1.sh readouts_d1.sh post_d1.sbatch; do gen $G/$f $D/$f 755; done
  for f in REFS_d1.env read_d1.py ep_state.py pair3_fam_k.py T1PUB_SEEDS; do gen $G/$f $D/$f 644; done
  cp $R9/d1u_ek/STACK_t1w.md5 $R9/d1u_ek/HARNESS_RS1.md5 $D/; cp $R9/rev29_prep/diag2/tr24/T4train24_run.jsonl $D/data/
  md5sum < $D/measure_orch_d1.sh | cut -d' ' -f1 > $D/measure_orch_d1.sh.md5
  gen $G/stage.tpl $D/STAGE_$ME.sh 755
  for f in $D/*.sh $D/*.sbatch; do bash -n $f; done
  (cd $D && find . -type f ! -name MD5_stage.txt | sort | xargs md5sum > MD5_stage.txt); ls $D | tr '\n' ' '; echo ;;
stage) cp $D/STAGE_$ME.sh $ST/.$ME.tmp; mv $ST/.$ME.tmp $ST/$ME.sh; ls $ST | tail -6 ;;
esac
