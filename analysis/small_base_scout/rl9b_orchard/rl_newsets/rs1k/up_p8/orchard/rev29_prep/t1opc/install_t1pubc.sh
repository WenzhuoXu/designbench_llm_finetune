#!/bin/bash
# install_t1pubc.sh kit | stage: R9/t1pubc from this folder's kit; stage puts 98zz_zn3pubc_9b on the chain
set -euo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; G=$R9/rev29_prep/t1opc; X=$R9/t1pubc; ST=$W/dopt_sft/stages; ME=98zz_zn3pubc_9b
case $1 in
kit)
  [ ! -e $X/MD5_stage.txt ] || { echo "$X is installed"; exit 1; }; mkdir -p $X
  ! grep -lr $'\r' $G/kit || exit 1
  SHA=$(sha256sum < $R9/t1opc_prep/heldout/T1pub_t1opc.jsonl | cut -c1-8)
  for f in $G/kit/*; do b=$(basename $f); sed "s/@SHA8@/$SHA/g" $f > $X/$b.tmp; case $b in *.sh|*.sbatch) chmod 755 $X/$b.tmp; bash -n $X/$b.tmp ;; esac; mv $X/$b.tmp $X/$b; done
  cp $R9/t1pubo/STACK_t1opw.md5 $X/; cp $R9/t1pubo/verify_follow.py $X/
  (cd $R9/harness_t1opc && find . -type f -not -path '*/__pycache__/*' | sort | xargs md5sum) > $X/HARNESS_T1OPC.md5
  (cd $X && ls | grep -v MD5_stage.txt | xargs md5sum > MD5_stage.txt); ls $X ;;
stage) (cd $X && md5sum -c --quiet MD5_stage.txt); cp $X/STAGE_$ME.sh $ST/.$ME.tmp; mv $ST/.$ME.tmp $ST/$ME.sh; ls $ST | tail -6 ;;
esac
