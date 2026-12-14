#!/bin/bash
# t4d1c2 install (coordinator's order 12-14 10:25): new files only, each by temp name + mv; nothing existing is changed.
set -euo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; P=$R9/t4d1_prep; S=$W/dopt_sft/stages; O=$P/up_c2/out
cd $O
# header text of stage 97: the generator's global replacement also hit the two header lines that name the file list
sed -i 's/file list MD5SUMS_stage_c22\. If the/file list MD5SUMS_stage_c2. If the/; s/(91_t4d1c_9b); file list MD5SUMS_stage_c2\.$/(91_t4d1c_9b); file list MD5SUMS_stage_c./' 97_evalt4d1c2_9b.sh
! grep -n 'MD5SUMS_stage_c22' 97_evalt4d1c2_9b.sh
for f in 96_t4d1c2_9b.sh 97_evalt4d1c2_9b.sh eval_t4d1c2.sh; do bash -n $f; done
! grep -l $'\r' 96_t4d1c2_9b.sh 97_evalt4d1c2_9b.sh eval_t4d1c2.sh
for t in $P/eval_t4d1c2.sh $P/MD5SUMS_stage_c2 $S/96_t4d1c2_9b.sh $S/97_evalt4d1c2_9b.sh $R9/t4d1c2_eval $R9/t4d1c/CONT_FROM $R9/t4d1c/DONE_step18; do
  [ ! -e $t ] || { echo "ABORT: $t exists"; exit 2; }
done
[ -z "$(ls $S | grep -E '^(9[6-9]|[1-9][0-9][0-9])_' || true)" ] || { echo "ABORT: a stage numbered 96 or later exists: $(ls $S | grep -E '^(9[6-9]|[1-9][0-9][0-9])_' | tr '\n' ' ')"; exit 2; }
[ -e $R9/t4d1c/DONE ] && [ "$(cat $R9/t4d1c/ckpt_gpg/latest_checkpointed_iteration.txt)" = 18 ] || { echo "ABORT: t4d1c is not at its step-18 stop"; exit 3; }
OLD="$S/87_rs1_9b.sh $S/88_evalrs1_9b.sh $S/89_t4d1_9b.sh $S/90_evalt4d1_9b.sh $S/91_t4d1c_9b.sh $S/92_evalt4d1c_9b.sh $S/93_lab27t1cx_9b.sh $S/94_lab27s7_train_9b.sh $S/95_evallab27s7_9b.sh $P/eval_t4d1.sh $P/eval_t4d1c.sh $P/MD5SUMS_stage $P/MD5SUMS_stage_c $P/START.env $P/START_cs3.env $P/SPEC.env $P/score_t4d1.sh $P/start_rule_t4d1.py"
before=$(md5sum $OLD | md5sum); ls $S > /tmp/c2_ls_before_$$
cp eval_t4d1c2.sh $P/.eval_t4d1c2.sh.tmp && chmod 755 $P/.eval_t4d1c2.sh.tmp && mv $P/.eval_t4d1c2.sh.tmp $P/eval_t4d1c2.sh
(cd $P && md5sum eval_t4d1c2.sh score_t4d1.sh merge_start_t4d1.sh start_rule_t4d1.py SPEC.env kit/KIT.md5 START_cs3.env > .MD5SUMS_stage_c2.tmp \
  && [ "$(wc -l < .MD5SUMS_stage_c2.tmp)" -eq 7 ] && mv .MD5SUMS_stage_c2.tmp MD5SUMS_stage_c2 && md5sum -c --quiet MD5SUMS_stage_c2)
cp 97_evalt4d1c2_9b.sh $S/.97_evalt4d1c2_9b.tmp && chmod 755 $S/.97_evalt4d1c2_9b.tmp && mv $S/.97_evalt4d1c2_9b.tmp $S/97_evalt4d1c2_9b.sh
cp 96_t4d1c2_9b.sh $S/.96_t4d1c2_9b.tmp && chmod 755 $S/.96_t4d1c2_9b.tmp && mv $S/.96_t4d1c2_9b.tmp $S/96_t4d1c2_9b.sh
after=$(md5sum $OLD | md5sum)
[ "$before" = "$after" ] && echo "existing files unchanged" || echo "WARNING: an existing file changed"
echo "--- stage directory, new entries:"; ls $S | diff /tmp/c2_ls_before_$$ - || true; rm -f /tmp/c2_ls_before_$$
cmp $O/96_t4d1c2_9b.sh $S/96_t4d1c2_9b.sh && cmp $O/97_evalt4d1c2_9b.sh $S/97_evalt4d1c2_9b.sh && cmp $O/eval_t4d1c2.sh $P/eval_t4d1c2.sh && echo "installed copies equal the built files"
(cd $P && md5sum -c --quiet MD5SUMS_stage_c && echo "MD5SUMS_stage_c (stage 92) still passes" && md5sum -c --quiet MD5SUMS_stage_c2 && echo "MD5SUMS_stage_c2 passes")
echo "--- md5"; md5sum $S/96_t4d1c2_9b.sh $S/97_evalt4d1c2_9b.sh $P/eval_t4d1c2.sh $P/MD5SUMS_stage_c2
ls -la --time-style=long-iso $S | grep -E ' 9[1-9]_'
echo "installed $(date '+%F %T')"
