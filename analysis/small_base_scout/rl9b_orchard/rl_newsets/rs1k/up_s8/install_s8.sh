#!/bin/bash
# Path of 12-14 23:55, install: lab27 step 8 as the chain stage 98_0 (new directory lab27/step8, new stage file), and for
# stage 98b the eval script with its further references read from files. New files by temp name + mv. Three files of
# the rs1k2 install, which no stage has read, are replaced by rename-over: rs1_prep/eval_rs1k2.sh, MD5SUMS_evalk2,
# REF2_rs1k2.env ("98a / 98b stay as installed except what the new start needs").
set -euo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; P=$R9/rs1_prep; S=$W/dopt_sft/stages; O=$P/up_s8/out; L=$W/dopt_sft
S7=$R9/lab27/step7; S8=$R9/lab27/step8; NAME=98_0_lab27s8_train_9b
FLASH_SHA1=936081fba9afefa3c5c2e22169c791fac20ae24c; S7_SHA1=f803116ebff407c00af2d6d2a6860ba07ec9d32a
ROWS_SHA1=9b928884b89772cfd43575755d02625ede1bcf19
cd $O
for f in $NAME.sh eval_rs1k2.sh lab27s8_train.sh s8_ckpt_backup_loop.sh; do bash -n $f; done
if grep -rl $'\r' $O; then echo "ABORT: CR characters"; exit 2; fi
for t in $S8 $S/$NAME.sh $S/$NAME.done $S/$NAME.failed $R9/merged_lab27s8 $R9/merged_lab27s8.SHA1SUMS $P/START_rs1k2.env \
         $P/REF_PARENT_rs1k2.env $P/REF_PARENT_rs1k2.env.lab27s8 $R9/rs1k2 $R9/rs1k2_eval $S/98a_rs1k2_9b.done $S/98b_evalrs1k2_9b.done; do
  [ ! -e $t ] || { echo "ABORT: $t exists"; exit 2; }
done
[ "$(ls $L/logs | grep -c '^98[ab]_\|^98_0_')" -eq 0 ] || { echo "ABORT: a chain log of 98_0 / 98a / 98b exists"; exit 2; }
tail -n 1 $L/LOG.txt | grep -q 'stage 98_rs1k_9b START' || { echo "ABORT: the chain log's last line is not stage 98's start"; exit 2; }
(cd $R9/lab27/step2 && md5sum -c --quiet MD5SUMS_s2) && (cd $S7 && md5sum -c --quiet MD5SUMS_s7) && echo "MD5SUMS_s2, MD5SUMS_s7 pass"
[ "$(sha1sum < $R9/adapters/run3/final/adapter_model.safetensors | cut -d' ' -f1)" = 072eadbc1d5d2c8d522f425108648031b1445b63 ] && echo "init adapter = cs3's"
keep() { md5sum $S/9[4-7]_*.sh $S/98_rs1k_9b.sh $S/98a_rs1k2_9b.sh $S/98b_evalrs1k2_9b.sh $S/99_evalrs1k_9b.sh $P/eval_rs1k.sh $P/readouts_rs1k.sh \
           $P/readouts_rs1k2.sh $P/measure_orch_rs1.sh $P/MD5SUMS_evalk $P/START_rs1k.env $P/START_rs1k2.env.t4d1c38 $P/SPEC.env \
           $R9/impl_rs1k/MD5SUMS $R9/rs1k/START_USED.env $S7/MD5SUMS_s7 $S7/cfg_s7.yaml $S7/lab27s7_train.sh $S7/work/rows/SHA1SUMS; }
before=$(keep | md5sum)

# ---- step 8's directory, built beside its final place and renamed in
D=$R9/lab27/.step8.tmp; rm -rf $D; mkdir -p $D/work/rows/t1c_flash $D/logs
/usr/bin/rclone copy gdrive:dopt_backup/lab27/x2_flash/score_1214_2203/t1c/rows_t1c.jsonl $D/work/rows/t1c_flash --contimeout 30s --timeout 300s -q
F=$D/work/rows/t1c_flash/rows_t1c.jsonl
[ "$(wc -l < $F)" -eq 574 ] && [ "$(sha1sum < $F | cut -d' ' -f1)" = $FLASH_SHA1 ] || { echo "ABORT: the Flash rows file is not the 574-line file of sha1 $FLASH_SHA1"; exit 3; }
[ "$(sha1sum < $S7/work/rows/rows_s7.jsonl | cut -d' ' -f1)" = $S7_SHA1 ] || { echo "ABORT: rows_s7.jsonl sha1"; exit 3; }
NREP=4
{ cat $S7/work/rows/rows_s7.jsonl; for i in $(seq 1 $NREP); do cat $F; done; } > $D/work/rows/rows_s8.jsonl
N7=$(wc -l < $S7/work/rows/rows_s7.jsonl); NT=$(wc -l < $F); N8=$(wc -l < $D/work/rows/rows_s8.jsonl)
R8=$(sha1sum < $D/work/rows/rows_s8.jsonl | cut -d' ' -f1)
echo "rows_s8.jsonl: $N7 + $NT x $NREP = $N8 lines, $(stat -c %s $D/work/rows/rows_s8.jsonl) bytes, sha1 $R8"
[ "$N8" -eq 11416 ] && [ "$R8" = $ROWS_SHA1 ] || { echo "ABORT: rows_s8.jsonl is not the 11,416-line file of sha1 $ROWS_SHA1"; exit 3; }
(cd $D/work/rows && sha1sum rows_s8.jsonl t1c_flash/rows_t1c.jsonl > SHA1SUMS && awk '$2 == "rows_s7.jsonl"' $S7/work/rows/SHA1SUMS >> SHA1SUMS)
echo "rows_s8.jsonl = step-7 rows_s7.jsonl lines 1-$N7 (as built), then t1c_flash/rows_t1c.jsonl ($NT Flash T1pub rows, Drive lab27/x2_flash/score_1214_2203/t1c) $NREP times, lines $((N7 + 1))-$((N7 + NREP * NT))" > $D/work/rows/SHA1SUMS.note
mkdir -p $D/work/cache/home $D/work/cache/inductor
cp -r --preserve=timestamps $S7/work/cache/triton $S7/work/cache/tilelang $D/work/cache/ && touch $D/work/cache/.seeded
cp lab27s8_train.sh s8_ckpt_backup_loop.sh START_rs1k2.env.lab27s8 $D/ && chmod 755 $D/lab27s8_train.sh $D/s8_ckpt_backup_loop.sh
(cd $D && md5sum lab27s8_train.sh s8_ckpt_backup_loop.sh START_rs1k2.env.lab27s8 > MD5SUMS_s8 && md5sum -c --quiet MD5SUMS_s8)
mv $D $S8

# ---- stage 98b's files: eval script and file list (rename-over), the reference files
cp REF_PARENT_rs1k2.env.lab27s8 $P/.REF_PARENT.tmp && mv $P/.REF_PARENT.tmp $P/REF_PARENT_rs1k2.env.lab27s8
mkdir -p $P/up_s8/withdrawn && cp $P/eval_rs1k2.sh $P/up_s8/withdrawn/eval_rs1k2.sh.2304 && cp $P/MD5SUMS_evalk2 $P/up_s8/withdrawn/MD5SUMS_evalk2.2304 \
  && cp $P/REF2_rs1k2.env $P/up_s8/withdrawn/REF2_rs1k2.env.2304
cp REF2_rs1k2.env $P/.REF2_rs1k2.env.tmp && mv $P/.REF2_rs1k2.env.tmp $P/REF2_rs1k2.env
cp eval_rs1k2.sh $P/.eval_rs1k2.sh.tmp && chmod 755 $P/.eval_rs1k2.sh.tmp && mv $P/.eval_rs1k2.sh.tmp $P/eval_rs1k2.sh
(cd $P && md5sum eval_rs1k2.sh readouts_rs1k2.sh measure_orch_rs1.sh > .MD5SUMS_evalk2.tmp && [ "$(wc -l < .MD5SUMS_evalk2.tmp)" -eq 3 ] \
  && mv .MD5SUMS_evalk2.tmp MD5SUMS_evalk2 && md5sum -c --quiet MD5SUMS_evalk2 && echo "MD5SUMS_evalk2 passes")

# ---- the chain stage, last
cp $NAME.sh $S/.$NAME.tmp && chmod 755 $S/.$NAME.tmp && mv $S/.$NAME.tmp $S/$NAME.sh
after=$(keep | md5sum)
[ "$before" = "$after" ] && echo "other files unchanged" || echo "WARNING: another file changed"
cmp $O/$NAME.sh $S/$NAME.sh && cmp $O/lab27s8_train.sh $S8/lab27s8_train.sh && cmp $O/s8_ckpt_backup_loop.sh $S8/s8_ckpt_backup_loop.sh \
  && cmp $O/START_rs1k2.env.lab27s8 $S8/START_rs1k2.env.lab27s8 && cmp $O/eval_rs1k2.sh $P/eval_rs1k2.sh && cmp $O/REF2_rs1k2.env $P/REF2_rs1k2.env \
  && echo "installed copies equal the built files"
(cd $S8 && md5sum -c --quiet MD5SUMS_s8 && echo "MD5SUMS_s8 passes")
echo "--- chain order, C locale then en_US.UTF-8"
ls $S/*.sh | LC_ALL=C sort | tail -n 5 | xargs -n1 basename | tr '\n' ' '; echo
ls $S/*.sh | LC_ALL=en_US.UTF-8 sort | tail -n 5 | xargs -n1 basename | tr '\n' ' '; echo
echo "--- md5"
md5sum $S/$NAME.sh $S8/lab27s8_train.sh $S8/s8_ckpt_backup_loop.sh $S8/START_rs1k2.env.lab27s8 $S8/MD5SUMS_s8 $P/eval_rs1k2.sh $P/MD5SUMS_evalk2 \
  $P/REF2_rs1k2.env $P/REF_PARENT_rs1k2.env.lab27s8
cat $S8/work/rows/SHA1SUMS
tail -n 1 $L/LOG.txt
echo "installed $(date '+%F %T')"
