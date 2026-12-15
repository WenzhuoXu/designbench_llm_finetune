#!/bin/bash
# rs1k2 with the start left open (coordinator 12-14 23:30). Two files of the 23:04 install, which no stage has read, are
# replaced: stage 98a (rename over, atomic) by the version that waits for the start file, and the fixed start file
# START_rs1k2.env is renamed to START_rs1k2.env.t4d1c38 (kept as the prepared candidate). Nothing else is touched.
set -euo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; P=$R9/rs1_prep; S=$W/dopt_sft/stages; O=$P/up_k2/out_b; L=$W/dopt_sft
bash -n $O/98a_rs1k2_9b.sh
if grep -rl $'\r' $O; then echo "ABORT: CR characters"; exit 2; fi
# stage 98a has never been started or read: no marker, no chain log, no run directory, stage 98 still the running stage
for t in $S/98a_rs1k2_9b.done $S/98a_rs1k2_9b.failed $S/98_rs1k_9b.done $S/98_rs1k_9b.failed $R9/rs1k2 $R9/rs1k2_eval $P/START_rs1k2.env.t4d1c38; do
  [ ! -e $t ] || { echo "ABORT: $t exists"; exit 2; }
done
[ "$(ls $L/logs | grep -c '^98[ab]_')" -eq 0 ] || { echo "ABORT: a chain log of 98a / 98b exists"; exit 2; }
tail -n 1 $L/LOG.txt | grep -q 'stage 98_rs1k_9b START' || { echo "ABORT: the chain log's last line is not stage 98's start"; exit 2; }
[ "$(md5sum < $S/98a_rs1k2_9b.sh | cut -c1-8)" = 9ee016bb ] && [ "$(md5sum < $P/START_rs1k2.env | cut -c1-8)" = 5ee40c11 ] \
  || { echo "ABORT: 98a or START_rs1k2.env is not the 23:04 install"; exit 2; }
keep() { md5sum $S/9[3-7]_*.sh $S/93[rs]_*.sh $S/98_rs1k_9b.sh $S/98b_evalrs1k2_9b.sh $S/99_evalrs1k_9b.sh $P/eval_rs1k.sh $P/readouts_rs1k.sh \
           $P/eval_rs1k2.sh $P/readouts_rs1k2.sh $P/REF2_rs1k2.env $P/MD5SUMS_evalk2 $P/measure_orch_rs1.sh $P/MD5SUMS_evalk $P/START_rs1k.env \
           $P/SPEC.env $R9/impl_rs1k/MD5SUMS $R9/rs1k/START_USED.env $R9/merged_t4d1c38.SHA1SUMS $R9/merged_t4d1c38/MERGE.json; }
before=$(keep | md5sum)
mkdir -p $P/up_k2/withdrawn && cp $S/98a_rs1k2_9b.sh $P/up_k2/withdrawn/98a_rs1k2_9b.sh.fixedstart
cp $O/98a_rs1k2_9b.sh $S/.98a_rs1k2_9b.tmp && chmod 755 $S/.98a_rs1k2_9b.tmp && mv $S/.98a_rs1k2_9b.tmp $S/98a_rs1k2_9b.sh
mv $P/START_rs1k2.env $P/START_rs1k2.env.t4d1c38
after=$(keep | md5sum)
[ "$before" = "$after" ] && echo "other files unchanged" || echo "WARNING: another file changed"
cmp $O/98a_rs1k2_9b.sh $S/98a_rs1k2_9b.sh && [ ! -e $P/START_rs1k2.env ] && echo "98a installed; START_rs1k2.env absent (the stage waits for it)"
(cd $P && md5sum -c --quiet MD5SUMS_evalk2 && echo "MD5SUMS_evalk2 passes")
diff $P/up_k2/withdrawn/98a_rs1k2_9b.sh.fixedstart $S/98a_rs1k2_9b.sh | grep -v '^[<>] #' || true
ls $S/*.sh | sort | tail -n 4
md5sum $S/98a_rs1k2_9b.sh $P/START_rs1k2.env.t4d1c38
tail -n 1 $L/LOG.txt
echo "installed $(date '+%F %T')"
