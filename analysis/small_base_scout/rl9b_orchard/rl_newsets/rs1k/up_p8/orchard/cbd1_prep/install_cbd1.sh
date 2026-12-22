#!/bin/bash
# install_cbd1.sh UPDIR: installs cbd1's data, training and eval stages (98v4_cbd1data, 98v5_cbd1_9b, 98w_evalcbd1_9b)
# from the upload dir UPDIR (the files of cbd1_prep as committed). New files and new directories only; every file goes
# in by temp name + mv; no CR; md5s recorded. Inputs from the build dir $R9/cbd1_build: lcap.json, s3/pairs_s3.jsonl.
set -euo pipefail
U=$(realpath $1)
W=/project/community/wxu2; R9=$W/dopt_b1_9b; S=$W/dopt_sft/stages; B=$R9/cbd1_build
D4=$R9/cbd1_s4; D5=$R9/cbd1_s5; IM=$R9/impl_cbd1
f() { local x; x=$(find $U -type f -path "*/$1" | head -1); [ -n "$x" ] || { echo "missing $1 in $U" >&2; exit 2; }; echo $x; }
put() { cp "$1" "$2.tmp.$$" && mv "$2.tmp.$$" "$2"; }      # SRC DST
for d in $D4 $D5 $IM; do [ ! -e $d ] || { echo "$d exists: not touched" >&2; exit 3; }; done
for s in 98v4_cbd1data.sh 98v5_cbd1_9b.sh 98w_evalcbd1_9b.sh; do [ ! -e $S/$s ] || { echo "$S/$s exists" >&2; exit 3; }; done
if grep -rlI $'\r' $U >/dev/null; then echo "CR in $(grep -rlI $'\r' $U | head -3)" >&2; exit 4; fi

# data stage
mkdir -p $D4.tmp/code $D4.tmp/s3
for x in cbd_common.py cbd_gates.py cbd_gen.py cbd_plan.py; do put $(f cbd1_prep/$x) $D4.tmp/code/$x; done
put $(f cbd1_prep/run_98v4_cbd1data.sh) $D4.tmp/run_98v4_cbd1data.sh
put $B/lcap.json $D4.tmp/lcap.json
put $B/s3/pairs_s3.jsonl $D4.tmp/s3/pairs_s3.jsonl
put $B/s3/counts_s3.json $D4.tmp/s3/counts_s3.json
( cd $D4.tmp/code && md5sum cbd_common.py cbd_gates.py cbd_gen.py cbd_plan.py > MD5SUMS_s4 )
( cd $D4.tmp && md5sum run_98v4_cbd1data.sh lcap.json s3/pairs_s3.jsonl > MD5_stage.txt )
mv $D4.tmp $D4

# training + eval stage files
mkdir -p $D5.tmp/data
put $(f cbd1_prep/run_98v5_cbd1.sh) $D5.tmp/run_98v5_cbd1.sh
for x in eval_cbd1.sh readouts_cbd1.sh REFS_cbd1.env; do put $(f cbd1_prep/$x) $D5.tmp/$x; done
sed 's/^# mfr1 (path stage 11) spec, read by mfr1_prep\/run_98t_mfr1.sh/# cbd1 spec (copy of mfr1_prep\/SPEC.env), read by cbd1_s5\/run_98v5_cbd1.sh/' $R9/mfr1_prep/SPEC.env > $D5.tmp/SPEC.env
grep -v '^START_REASON=' $R9/mfr1/START.env > $D5.tmp/START.env
echo 'START_REASON="coordinator 12-22 (SFT_GEMINI.md amendment 4: the start rule stands; cbd1 starts from merged_fcr1g17)"' >> $D5.tmp/START.env
( cd $D5.tmp && md5sum run_98v5_cbd1.sh SPEC.env START.env > MD5_stage.txt && md5sum eval_cbd1.sh readouts_cbd1.sh REFS_cbd1.env > MD5SUMS_evalcbd1 )
mv $D5.tmp $D5

# impl_cbd1 = impl_mfr1 + the overlay
cp -a $R9/impl_mfr1 $IM.tmp
rm -f $IM.tmp/MD5SUMS
for x in dopt_rl/trainer.py dopt_rl/losses.py dopt_rl/pool.py configs/b1_9b_cbd1.yaml scripts/cbd_stage_9b.sh scripts/phase_times_cbd.py; do
  put $(f impl_cbd1/$x) $IM.tmp/$x
done
find $IM.tmp -name __pycache__ -prune -exec rm -rf {} +
( cd $IM.tmp && find . -type f ! -name MD5SUMS | sort | xargs md5sum > MD5SUMS )
mv $IM.tmp $IM
( cd $IM && md5sum -c --quiet MD5SUMS )

# stages last (the chain reads them)
put $(f cbd1_prep/stage_98v4_cbd1data.sh) $S/98v4_cbd1data.sh
put $(f cbd1_prep/stage_98v5_cbd1_9b.sh) $S/98v5_cbd1_9b.sh
put $(f cbd1_prep/98w_evalcbd1_9b.sh) $S/98w_evalcbd1_9b.sh
if grep -lI $'\r' $S/98v4_cbd1data.sh $S/98v5_cbd1_9b.sh $S/98w_evalcbd1_9b.sh $D4/*.sh $D5/*.sh $IM/scripts/*.sh 2>/dev/null; then echo "CR found" >&2; exit 4; fi
md5sum $S/98v4_cbd1data.sh $S/98v5_cbd1_9b.sh $S/98w_evalcbd1_9b.sh $D4/MD5_stage.txt $D5/MD5_stage.txt $IM/MD5SUMS > $R9/cbd1_build/MD5_install_cbd1.txt
cat $R9/cbd1_build/MD5_install_cbd1.txt
echo "$(date '+%F %T') cbd1 stages installed: 98v4_cbd1data, 98v5_cbd1_9b, 98w_evalcbd1_9b"
