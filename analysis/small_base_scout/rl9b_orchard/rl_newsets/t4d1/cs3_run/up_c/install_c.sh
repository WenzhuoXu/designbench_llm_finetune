#!/bin/bash
# t4d1c install (coordinator's order 12-14 07:05): new files only, each by temp name + mv; nothing existing is changed.
set -euo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; P=$R9/t4d1_prep; S=$W/dopt_sft/stages; O=$P/up_c/out
cd $O
sed -i 's/90_evalt4d1c_9b/92_evalt4d1c_9b/' eval_t4d1c.sh
sed -i 's/stage 89 has not stopped/stage 91 has not stopped/' 92_evalt4d1c_9b.sh
for f in 91_t4d1c_9b.sh 92_evalt4d1c_9b.sh eval_t4d1c.sh; do bash -n $f; done
! grep -l $'\r' START_cs3.env 91_t4d1c_9b.sh 92_evalt4d1c_9b.sh eval_t4d1c.sh
for t in $P/START_cs3.env $P/eval_t4d1c.sh $P/MD5SUMS_stage_c $S/91_t4d1c_9b.sh $S/92_evalt4d1c_9b.sh $R9/t4d1c $R9/t4d1c_eval; do
  [ ! -e $t ] || { echo "ABORT: $t exists"; exit 2; }
done
[ -s $R9/merged_run3/MERGE.json ] || { echo "ABORT: merged_run3/MERGE.json missing"; exit 3; }
before=$(md5sum $S/87_rs1_9b.sh $S/88_evalrs1_9b.sh $S/89_t4d1_9b.sh $S/90_evalt4d1_9b.sh $P/eval_t4d1.sh $P/MD5SUMS_stage $P/START.env $P/SPEC.env | md5sum)
cp START_cs3.env $P/.START_cs3.env.tmp && mv $P/.START_cs3.env.tmp $P/START_cs3.env
cp eval_t4d1c.sh $P/.eval_t4d1c.sh.tmp && chmod 755 $P/.eval_t4d1c.sh.tmp && mv $P/.eval_t4d1c.sh.tmp $P/eval_t4d1c.sh
(cd $P && md5sum eval_t4d1c.sh score_t4d1.sh merge_start_t4d1.sh start_rule_t4d1.py SPEC.env kit/KIT.md5 START_cs3.env > .MD5SUMS_stage_c.tmp \
  && [ "$(wc -l < .MD5SUMS_stage_c.tmp)" -eq 7 ] && mv .MD5SUMS_stage_c.tmp MD5SUMS_stage_c && md5sum -c --quiet MD5SUMS_stage_c)
cp 92_evalt4d1c_9b.sh $S/.92_evalt4d1c_9b.tmp && chmod 755 $S/.92_evalt4d1c_9b.tmp && mv $S/.92_evalt4d1c_9b.tmp $S/92_evalt4d1c_9b.sh
cp 91_t4d1c_9b.sh $S/.91_t4d1c_9b.tmp && chmod 755 $S/.91_t4d1c_9b.tmp && mv $S/.91_t4d1c_9b.tmp $S/91_t4d1c_9b.sh
after=$(md5sum $S/87_rs1_9b.sh $S/88_evalrs1_9b.sh $S/89_t4d1_9b.sh $S/90_evalt4d1_9b.sh $P/eval_t4d1.sh $P/MD5SUMS_stage $P/START.env $P/SPEC.env | md5sum)
[ "$before" = "$after" ] && echo "existing files unchanged" || echo "WARNING: an existing file changed"
cmp $O/91_t4d1c_9b.sh $S/91_t4d1c_9b.sh && cmp $O/92_evalt4d1c_9b.sh $S/92_evalt4d1c_9b.sh && cmp $O/eval_t4d1c.sh $P/eval_t4d1c.sh && cmp $O/START_cs3.env $P/START_cs3.env && echo "installed copies equal the built files"
(cd $P && md5sum -c --quiet MD5SUMS_stage && echo "MD5SUMS_stage (stage 90) still passes" && md5sum -c --quiet MD5SUMS_stage_c && echo "MD5SUMS_stage_c passes")
echo "--- md5"; md5sum $S/91_t4d1c_9b.sh $S/92_evalt4d1c_9b.sh $P/eval_t4d1c.sh $P/START_cs3.env $P/MD5SUMS_stage_c; sha1sum $P/START_cs3.env
ls -la --time-style=long-iso $S | grep -E '8[7-9]_|9[0-2]_'
echo "installed $(date '+%F %T')"
