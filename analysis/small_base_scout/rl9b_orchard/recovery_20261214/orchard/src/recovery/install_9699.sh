#!/bin/bash
# Recovery 12-14: installs chain stages 96-99 (temp name + mv, highest number first) after restore4_9699.sh has ended.
# 97, 98, 99 are the git copies of the installed files (md5 of record). 96 is the git copy with ONE change for the
# continuation from global_step_17 (step 18's checkpoint was lost): FROM=18 -> FROM=17, plus a comment line.
set -euo pipefail
W=/project/community/wxu2; S=$W/dopt_sft/stages; HS=$HOME/dopt_stack; N=$HS/src/rl_newsets; K=$HS/src/rs1k
RL=$HS/RECOVERY_LOG.txt; B=$HS/stage_build
log() { echo "=== $(date '+%F %T') [install 96-99] $*" | tee -a $RL; }
[ -e $HS/markers/restore4 ] || { echo "ABORT: restore4_9699.sh has not ended"; exit 2; }
O=$N/t4d1/cont_run/up_c2/out; KS=$K/installed/stages
chk() { [ "$(md5sum < $1 | cut -d' ' -f1)" = "$2" ] || { echo "ABORT: $1 md5 is not $2"; exit 2; }; }
chk $O/96_t4d1c2_9b.sh 2d1eafd8fa0c82392a10eb93fec3b392
chk $O/97_evalt4d1c2_9b.sh 51b1a237d0dbf8b65943f32a309139f6
chk $KS/98_rs1k_9b.sh e9dac05bfc34a2cf419521963ef4d33f
chk $KS/99_evalrs1k_9b.sh a5790f47ca4bb4cd82668b0885d9eeb8
for t in 96_t4d1c2_9b 97_evalt4d1c2_9b 98_rs1k_9b 99_evalrs1k_9b; do
  for e in sh done failed; do [ ! -e $S/$t.$e ] || { echo "ABORT: $S/$t.$e exists"; exit 2; }; done
done
mkdir -p $B
sed -e '1a # recovery 12-14: continues from global_step_17, not 18 (step 18 was lost with /project/community on 12-14 and is not on Drive): FROM=18 -> FROM=17; where the header below says step 18, read step 17. Nothing else is changed.' \
    -e 's/^FROM=18; CM=\$RUN\/CONT_FROM /FROM=17; CM=$RUN\/CONT_FROM /' $O/96_t4d1c2_9b.sh > $B/96_t4d1c2_9b.sh
n=$(diff $O/96_t4d1c2_9b.sh $B/96_t4d1c2_9b.sh | grep -c '^>' || true)
[ "$n" -eq 2 ] && grep -q '^FROM=17; CM=' $B/96_t4d1c2_9b.sh && ! grep -q '^FROM=18' $B/96_t4d1c2_9b.sh || { echo "ABORT: stage 96 edit ($n changed lines, 2 expected)"; exit 3; }
cp $O/97_evalt4d1c2_9b.sh $KS/98_rs1k_9b.sh $KS/99_evalrs1k_9b.sh $B/
for f in $B/9[6-9]_*.sh; do bash -n $f; ! grep -q $'\r' $f; done
for t in 99_evalrs1k_9b 98_rs1k_9b 97_evalt4d1c2_9b 96_t4d1c2_9b; do
  cp $B/$t.sh $S/.$t.tmp && chmod 755 $S/.$t.tmp && mv $S/.$t.tmp $S/$t.sh
  cmp $B/$t.sh $S/$t.sh
  log "installed $t.sh md5 $(md5sum < $S/$t.sh | cut -c1-8)"
done
ls -la --time-style=long-iso $S | grep -E ' 9[3-9]' | tee -a $RL
