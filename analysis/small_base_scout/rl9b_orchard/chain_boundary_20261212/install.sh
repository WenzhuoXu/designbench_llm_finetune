#!/bin/bash
# Install of the chain USR1-boundary repair (coordinator 12-12, after the 06:41 boundary of job 184958). Run on the Orchard
# login node from the staging dir /project/community/wxu2/chain_boundary_20261212 (this directory's files).
# Every target is checked against its expected old md5 and written by temp name + mv. No target is read by a running job:
#   - dopt_sft/chain_v3.sh: the running chain 185083 (and the queued 185438) execute slurm's stored copy of the batch script;
#     this file is read only by the next `sbatch` of a successor (185438 at its start), so the job 185438 queues runs it;
#   - dopt_sft/stages/73_*.sh, 74_*.sh and their step2 copies: not running (stage 72 runs); the chain opens them when it
#     starts them;
#   - lab27/step2/MD5SUMS_s2: read at the start of stages 72 (started 07:09, already checked) and 73;
#   - dopt_sft/code/usr1_boundary.sh: new.
set -euo pipefail
W=/project/community/wxu2; D=$W/dopt_sft; S2=$W/dopt_b1_9b/lab27/step2; H=$(cd "$(dirname "$0")" && pwd)
for f in chain_v3.sh usr1_boundary.sh 73_evallab27s2_9b.sh 74_lab27r3_9b.sh; do sed -i 's/\r$//' $H/$f; done
(cd $H && md5sum -c --quiet MD5SUMS) || { echo "staging md5 mismatch"; exit 2; }
chk() { [ "$(md5sum < "$1" | cut -d' ' -f1)" = "$2" ] || { echo "ABORT: $1 is not the expected old version ($2)"; exit 3; }; }
chk $D/chain_v3.sh cfd0688564eb314a6ffa37c513e1382a
chk $D/stages/73_evallab27s2_9b.sh 67f1b3e540803b842ceceb26b165159c
chk $D/stages/74_lab27r3_9b.sh 38cc0864e58d47f8dc997e64c684091e
chk $S2/73_evallab27s2_9b.sh 67f1b3e540803b842ceceb26b165159c
chk $S2/74_lab27r3_9b.sh 38cc0864e58d47f8dc997e64c684091e
last=$(grep ' stage .* START$' $D/LOG.txt | tail -1)
case "$last" in *"stage 72_lab27s2_train_9b START") ;; *) echo "ABORT: the running stage is not 72 ($last)"; exit 4;; esac
put() { cp "$1" "$2.new_20261212"; chmod "$3" "$2.new_20261212"; mv -f "$2.new_20261212" "$2"; echo "installed $2 ($(md5sum < "$2" | cut -c1-12))"; }
cp -p $D/chain_v3.sh $D/chain_v3.sh.bak_20261212
put $H/usr1_boundary.sh $D/code/usr1_boundary.sh 644
put $H/73_evallab27s2_9b.sh $D/stages/73_evallab27s2_9b.sh 755
put $H/74_lab27r3_9b.sh $D/stages/74_lab27r3_9b.sh 755
put $H/73_evallab27s2_9b.sh $S2/73_evallab27s2_9b.sh 755
put $H/74_lab27r3_9b.sh $S2/74_lab27r3_9b.sh 755
NEW73=$(md5sum < $H/73_evallab27s2_9b.sh | cut -d' ' -f1)
sed "s/^67f1b3e540803b842ceceb26b165159c  73_evallab27s2_9b.sh\$/$NEW73  73_evallab27s2_9b.sh/" $S2/MD5SUMS_s2 > $S2/MD5SUMS_s2.new_20261212
[ "$(grep -c "^$NEW73  73_evallab27s2_9b.sh\$" $S2/MD5SUMS_s2.new_20261212)" = 1 ] || { echo "ABORT: MD5SUMS_s2 line not replaced"; rm -f $S2/MD5SUMS_s2.new_20261212; exit 5; }
cp -p $S2/MD5SUMS_s2 $S2/MD5SUMS_s2.bak_20261212
mv -f $S2/MD5SUMS_s2.new_20261212 $S2/MD5SUMS_s2
(cd $S2 && md5sum -c --quiet MD5SUMS_s2) && echo "MD5SUMS_s2 ok"
put $H/chain_v3.sh $D/chain_v3.sh 644
bash -n $D/chain_v3.sh && bash -n $D/stages/73_evallab27s2_9b.sh && bash -n $D/stages/74_lab27r3_9b.sh && bash -n $D/code/usr1_boundary.sh && echo "syntax ok"
