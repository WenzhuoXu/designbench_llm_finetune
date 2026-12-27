#!/bin/bash
# install_e6.sh: installs tlc17b_e6 (held-out measurement of tlc17b with T1pub on seeds 0-5) beside tlc17b_e from this folder. New files only.
# measure_orch_tlc17b.sh is made here from the installed tlc17b_e copy: SEEDS_<family> names a family's episodes per problem.
set -euo pipefail
R9=/project/community/wxu2/dopt_b1_9b; HERE=$(cd $(dirname $0) && pwd); D=$R9/tlc17b_e6; T=$R9/.tlc17b_e6.tmp.$$
[ ! -e $D ] || { echo "$D exists"; exit 1; }
cp -r $HERE/tlc17b_e6 $T; cp $R9/tlc17b_e/measure_orch_tlc17b.sh $T/
cd $T
perl -0pi -e '
  s{\nset -uo pipefail\n}{\n# tlc17b_e6 (12-27): SEEDS_<family> gives a family its own number of episodes per problem (T1pub 6: seeds 0-5); the others take the phase\x27s.\nset -uo pipefail\nnseed() { local v="SEEDS_\$1"; echo "\${!v:-\$2}"; }   # FAMILY PHASE_SEEDS\n} or die "1";
  s{--seeds \$NS --concurrency}{--seeds \$(nseed \$F \$NS) --concurrency} or die "2";
  s{seeds 0-\$\(\(NS - 1\)\) start}{seeds 0-\$((\$(nseed \$F \$NS) - 1)) start} or die "3";' measure_orch_tlc17b.sh
md5sum < measure_orch_tlc17b.sh | cut -d' ' -f1 > measure_orch_tlc17b.sh.md5
! grep -lq $'\r' * || { echo "CR in a file"; exit 1; }
for f in *.sh; do bash -n $f; done; chmod +x *.sh
md5sum $(ls | grep -v MD5_stage) > MD5_stage.txt
diff $R9/tlc17b_e/measure_orch_tlc17b.sh measure_orch_tlc17b.sh || true
for r in fcr1g17:$R9/fcr1_eval/meas/runs/sft/episodes_T1pub/fcr1_qwen35_9b_g17 cs3:$R9/rs1_prep/start_ref/cs3/T1pub; do
  mkdir -p $R9/tlc17b_refs6/T1pub/${r%%:*}; cp -n ${r#*:}/*__s[0-2].jsonl $R9/tlc17b_refs6/T1pub/${r%%:*}/
done
cd $R9; mv $T $D; cat $D/MD5_stage.txt; ls $R9/tlc17b_refs6/T1pub/*
