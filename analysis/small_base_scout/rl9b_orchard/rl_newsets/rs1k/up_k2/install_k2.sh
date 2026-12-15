#!/bin/bash
# rs1k2 install (decision 12-14 evening): new files only, each by temp name + mv; nothing existing is changed.
# Order: the start's sha1 list, the start files, the eval files and their md5 list, stage 98a, stage 98b.
set -euo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; P=$R9/rs1_prep; S=$W/dopt_sft/stages; O=$P/up_k2/out
cd $O
for f in 98a_rs1k2_9b.sh 98b_evalrs1k2_9b.sh eval_rs1k2.sh readouts_rs1k2.sh; do bash -n $f; done
if grep -rl $'\r' $O; then echo "ABORT: CR characters in the files above"; exit 2; fi
for t in $R9/merged_t4d1c38.SHA1SUMS $P/START_rs1k2.env $P/REF2_rs1k2.env $P/eval_rs1k2.sh $P/readouts_rs1k2.sh $P/MD5SUMS_evalk2 \
         $S/98a_rs1k2_9b.sh $S/98b_evalrs1k2_9b.sh $R9/rs1k2 $R9/rs1k2_eval; do
  [ ! -e $t ] || { echo "ABORT: $t exists"; exit 2; }
done
[ -s $R9/merged_t4d1c38/MERGE.json ] || { echo "ABORT: merged_t4d1c38/MERGE.json missing"; exit 3; }
# the small files and the last shard are hashed here; shards 1-3 carry the sha1 merge_sft_adapter.py took when it wrote them
(cd $R9/merged_t4d1c38 && grep -v -e '0000[1-3]-of-00004' $O/merged_t4d1c38.SHA1SUMS | sha1sum -c --quiet && echo "merged_t4d1c38: 14 of 17 files hashed here, ok")
keep() { md5sum $S/9[3-9]_*.sh $S/93[rs]_*.sh $P/eval_rs1k.sh $P/readouts_rs1k.sh $P/measure_orch_rs1.sh $P/MD5SUMS_evalk $P/START_rs1k.env \
           $P/SPEC.env $P/HELDOUT.md5 $P/HARNESS_RS1.md5 $P/T1PUB_STACK.md5 $R9/impl_rs1k/MD5SUMS $R9/rs1k/START_USED.env \
           $R9/merged_run3/MERGE.json $R9/merged_run3.SHA1SUMS; (cd $R9/impl_rs1k && md5sum -c --quiet MD5SUMS && echo impl_rs1k ok); }
before=$(keep | md5sum)
cp merged_t4d1c38.SHA1SUMS $R9/.merged_t4d1c38.SHA1SUMS.tmp && mv $R9/.merged_t4d1c38.SHA1SUMS.tmp $R9/merged_t4d1c38.SHA1SUMS
cp START_rs1k2.env $P/.START_rs1k2.env.tmp && mv $P/.START_rs1k2.env.tmp $P/START_rs1k2.env
cp REF2_rs1k2.env $P/.REF2_rs1k2.env.tmp && mv $P/.REF2_rs1k2.env.tmp $P/REF2_rs1k2.env
cp eval_rs1k2.sh $P/.eval_rs1k2.sh.tmp && chmod 755 $P/.eval_rs1k2.sh.tmp && mv $P/.eval_rs1k2.sh.tmp $P/eval_rs1k2.sh
cp readouts_rs1k2.sh $P/.readouts_rs1k2.sh.tmp && chmod 755 $P/.readouts_rs1k2.sh.tmp && mv $P/.readouts_rs1k2.sh.tmp $P/readouts_rs1k2.sh
(cd $P && md5sum eval_rs1k2.sh readouts_rs1k2.sh measure_orch_rs1.sh REF2_rs1k2.env > .MD5SUMS_evalk2.tmp \
  && [ "$(wc -l < .MD5SUMS_evalk2.tmp)" -eq 4 ] && mv .MD5SUMS_evalk2.tmp MD5SUMS_evalk2 && md5sum -c --quiet MD5SUMS_evalk2)
cp 98a_rs1k2_9b.sh $S/.98a_rs1k2_9b.tmp && chmod 755 $S/.98a_rs1k2_9b.tmp && mv $S/.98a_rs1k2_9b.tmp $S/98a_rs1k2_9b.sh
cp 98b_evalrs1k2_9b.sh $S/.98b_evalrs1k2_9b.tmp && chmod 755 $S/.98b_evalrs1k2_9b.tmp && mv $S/.98b_evalrs1k2_9b.tmp $S/98b_evalrs1k2_9b.sh
after=$(keep | md5sum)
[ "$before" = "$after" ] && echo "existing files unchanged" || echo "WARNING: an existing file changed"
cmp $O/98a_rs1k2_9b.sh $S/98a_rs1k2_9b.sh && cmp $O/98b_evalrs1k2_9b.sh $S/98b_evalrs1k2_9b.sh && cmp $O/eval_rs1k2.sh $P/eval_rs1k2.sh \
  && cmp $O/readouts_rs1k2.sh $P/readouts_rs1k2.sh && cmp $O/START_rs1k2.env $P/START_rs1k2.env && cmp $O/REF2_rs1k2.env $P/REF2_rs1k2.env \
  && cmp $O/merged_t4d1c38.SHA1SUMS $R9/merged_t4d1c38.SHA1SUMS && echo "installed copies equal the built files"
(cd $P && md5sum -c --quiet MD5SUMS_evalk && echo "MD5SUMS_evalk (stage 99) still passes" && md5sum -c --quiet MD5SUMS_evalk2 && echo "MD5SUMS_evalk2 passes")
echo "--- chain order (ls | sort, as chain_v3.sh)"
ls $S/*.sh | sort | tail -n 5
echo "--- md5"
md5sum $S/98a_rs1k2_9b.sh $S/98b_evalrs1k2_9b.sh $P/eval_rs1k2.sh $P/readouts_rs1k2.sh $P/START_rs1k2.env $P/REF2_rs1k2.env $P/MD5SUMS_evalk2 \
  $R9/merged_t4d1c38.SHA1SUMS $R9/merged_t4d1c38/MERGE.json
sha1sum $P/START_rs1k2.env
echo "installed $(date '+%F %T')"
