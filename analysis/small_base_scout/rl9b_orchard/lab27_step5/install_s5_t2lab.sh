#!/bin/bash
# lab27 step 5, stage 83's T2pub part on the labelled held-out file (coordinator 12-13 12:1x). Run on the Orchard login node
# from $S5/up_t2lab (files uploaded there) before stage 83 starts: installs data/T2pub_v1_heldout_lab.jsonl (trace
# t2pub_v1/heldout.jsonl of 12:02, sha256 46b3048a21b17da9; the earlier data/T2pub_v1_heldout.jsonl plus
# witnesses_private.better on all ten, same problems in the same order), pair3_fam.py, eval_lab27s5.sh (PF_T2pub = the
# labelled file) and readouts_s5.sh (paired S_B table on T2pub) by temp name + mv, and rewrites MD5SUMS_s5.
set -uo pipefail
W=/project/community/wxu2; S5=$W/dopt_b1_9b/lab27/step5; U=$S5/up_t2lab; CL=$W/dopt_sft/logs/chain_185460.out
grep -q "stage 83_evallab27s5_9b START" $CL && { echo "ABORT: stage 83 has started"; exit 2; }
[ "$(sha256sum < $U/T2pub_v1_heldout_lab.jsonl | cut -c1-16)" = 46b3048a21b17da9 ] || { echo "ABORT: labelled file sha256"; exit 2; }
cd $S5 && md5sum -c --quiet MD5SUMS_s5 || { echo "ABORT: MD5SUMS_s5 does not hold before the install"; exit 2; }
cp $U/T2pub_v1_heldout_lab.jsonl $S5/data/.t2lab.tmp && mv $S5/data/.t2lab.tmp $S5/data/T2pub_v1_heldout_lab.jsonl
for f in pair3_fam.py eval_lab27s5.sh readouts_s5.sh; do cp $U/$f $S5/.$f.tmp && mv $S5/.$f.tmp $S5/$f; done
cp MD5SUMS_s5 MD5SUMS_s5.pre_t2lab
md5sum lab27s5_train.sh eval_lab27s5.sh readouts_s5.sh build_rows_s5.py s5_rev2.py s5_rows_bc.py readout_s5.py pair_s5.py \
  pair3_fam.py cfg_s5.yaml measure_orch_lab27s5.sh make_measure_s5.sh measure_cs3_0108.sh data/T4_v42_heldout_final.jsonl \
  data/T4_v42_heldout_final_0108.jsonl data/T2pub_v1_heldout_lab.jsonl > .MD5SUMS_s5.new && mv .MD5SUMS_s5.new MD5SUMS_s5
md5sum -c --quiet MD5SUMS_s5 && echo s5_md5ok
diff MD5SUMS_s5.pre_t2lab MD5SUMS_s5 | grep '^[<>]' || true
grep -q "stage 83_evallab27s5_9b START" $CL && echo "WARNING: stage 83 started during the install"
echo "installed $(date '+%F %T')"
