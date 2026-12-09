#!/bin/bash
# 12-09: Orchard copies of drc's measurement scripts with paths changed only (diffs kept beside them):
#   code/measure_orch_cap{2,3}.sh  <- drc rl9beval/code/measure_rl9b_cap{2,3}.sh (md5-checked against drc's .md5)
#   code/run_seed3_orch_capS.sh    <- drc rl9beval/seed3/run_seed3_capS.sh
# Changes: W (drc /home/wxu/dopt_9b -> $DW, the md5-checked mirror), solver bundle (/storage/wxu/dopt/solvers -> Orchard's
# /project/community/wxu2/dopt/solvers), Qwen3.5-9B tokenizer snapshot c2022362 (Orchard HF cache), T2 problem file dir
# (Orchard's v4 copy, md5 = drc's), TMPDIR (node-local when ORCH_TMP is set), Drive backup folder (orchard/...).
set -euo pipefail
E=/project/community/wxu2/dopt_b1_9b/rl9beval_orch; DW=$E/drc; EV=$DW/rl9beval; C=$E/code
mkdir -p $C
SUB=(-e "s#^W=/home/wxu/dopt_9b;#W=$DW;#"
     -e "s#^SOLV=/storage/wxu/dopt/solvers#SOLV=/project/community/wxu2/dopt/solvers#"
     -e "s#^MODEL=\\\$W/hf/hub/models--Qwen--Qwen3.5-9B/#MODEL=/project/community/wxu2/hf/models--Qwen--Qwen3.5-9B/#"
     -e "s#echo /storage/wxu/dopt/data/families/v4/#echo /project/community/wxu2/dopt/data/families/v4/#"
     -e "s#^export TMPDIR=\\\$W/tmp #export TMPDIR=\${ORCH_TMP:-\$W/tmp} #"
     -e "s#drc/home/dopt_9b/rl9beval/meas_rl9b_cap#orchard/project/dopt_b1_9b/rl9beval_orch/meas_rl9b_cap#g")
for ST in cap2 cap3; do
  S=$EV/code/measure_rl9b_$ST.sh
  [ "$(md5sum < $S | cut -d' ' -f1)" = "$(cat $S.md5)" ] || { echo "$S differs from drc's md5"; exit 1; }
  sed "${SUB[@]}" $S > $C/measure_orch_$ST.sh
  diff $S $C/measure_orch_$ST.sh > $C/measure_orch_$ST.diff || true
  md5sum < $C/measure_orch_$ST.sh | cut -d' ' -f1 > $C/measure_orch_$ST.sh.md5
  echo "measure_orch_$ST.sh: $(grep -c '^>' $C/measure_orch_$ST.diff) lines changed; drc paths left: $(grep -cE '/home/wxu|/storage/' $C/measure_orch_$ST.sh || true) (comments)"
done
S=$EV/seed3/run_seed3_capS.sh
sed -e "s#^W=/home/wxu/dopt_9b;#W=$DW;#" -e "s#/storage/wxu/dopt/solvers/#/project/community/wxu2/dopt/solvers/#g" \
    -e "s#P2=/storage/wxu/dopt/data/families/v4/#P2=/project/community/wxu2/dopt/data/families/v4/#" $S > $C/run_seed3_orch_capS.sh
diff $S $C/run_seed3_orch_capS.sh > $C/run_seed3_orch_capS.diff || true
echo "run_seed3_orch_capS.sh: $(grep -c '^>' $C/run_seed3_orch_capS.diff) lines changed; drc paths left: $(grep -cE '/home/wxu|/storage/' $C/run_seed3_orch_capS.sh || true)"
echo "drc paths in the python the scripts run: $(grep -lE '/home/wxu|/storage/wxu' $DW/code_meas/*.py $EV/seed3/*.py $EV/src/*.py 2>/dev/null | tr '\n' ' ')"
