#!/bin/bash
# install_ek.sh kit | stage1 | stage2: d1u_ek (diag1_unpin_rl) and d1p_ek (diag1_pinned_clean) from this template folder; stage1 / stage2 put a reading stage on the chain
set -euo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; G=$R9/rev29_prep/d1_ek; ST=$W/dopt_sft/stages
gen() {   # A RUN ME TRAIN FAMS SRC DST MODE
  sed -e "s#@A@#$1#g; s#@RUN@#$2#g; s#@ME@#$3#g; s#@TRAIN@#$4#g; s#@FAMS@#$5#g" $6 > $7.tmp$$
  ! grep -q $'\r' $7.tmp$$ || { echo "$6 holds CR"; exit 1; }; ! grep -nE '@[A-Z]+@' $7.tmp$$ || { echo "$6: placeholder left"; exit 1; }
  chmod $8 $7.tmp$$; mv $7.tmp$$ $7; }
U=(d1u diag1_unpin_rl 98zz_zk2readd1u_9b 98zz_zk1diag1unpin_9b "T1pub T4 T3 T2pub")
V=(d1p diag1_pinned_clean 98zz_zm2readd1p_9b 98zz_zm1diag1pinned_9b "T1pub")
case $1 in
kit)
  for A in d1u d1p; do
    [ $A = d1u ] && P=("${U[@]}") || P=("${V[@]}")
    D=$R9/${A}_ek; [ ! -e $D/MD5_stage.txt ] || { echo "$D is installed"; exit 1; }; mkdir -p $D
    for f in eval_d1.sh measure_orch_d1.sh readouts_d1.sh post_d1.sbatch; do gen "${P[@]}" $G/$f $D/$f 755; done
    for f in REFS_d1.env read_d1.py beats.py ep_state.py pair3_fam_k.py T1PUB_SEEDS; do gen "${P[@]}" $G/$f $D/$f 644; done
    cp $R9/j2pub/STACK_t1w.md5 $D/STACK_t1w.md5
    (cd $R9/harness_rs1 && find . -type f -not -path '*/__pycache__/*' | sort | xargs md5sum) > $D/HARNESS_RS1.md5
    md5sum < $D/measure_orch_d1.sh | cut -d' ' -f1 > $D/measure_orch_d1.sh.md5
    gen "${P[@]}" $G/stage.tpl $D/STAGE_${P[2]}.sh 755
    for f in $D/*.sh $D/*.sbatch; do bash -n $f; done
    (cd $D && ls | grep -v MD5_stage.txt | xargs md5sum > MD5_stage.txt); ls $D | tr '\n' ' '; echo
  done ;;
stage1) cp $R9/d1u_ek/STAGE_${U[2]}.sh $ST/.${U[2]}.tmp; mv $ST/.${U[2]}.tmp $ST/${U[2]}.sh; ls $ST | tail -4 ;;
stage2) cp $R9/d1p_ek/STAGE_${V[2]}.sh $ST/.${V[2]}.tmp; mv $ST/.${V[2]}.tmp $ST/${V[2]}.sh; ls $ST | tail -4 ;;
esac
