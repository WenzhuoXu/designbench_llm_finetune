#!/bin/bash
# install_ek.sh: installs tlc17b_ek (held-out measurement of tlc17b with T1pub on seeds 0..K-1, K in T1PUB_SEEDS) beside tlc17b_e from this folder. New files only.
# measure_orch_tlc17b.sh is made here from the installed tlc17b_e copy: SEEDS_<family> names a family's episodes per problem.
set -euo pipefail
R9=/project/community/wxu2/dopt_b1_9b; HERE=$(cd $(dirname $0) && pwd); D=$R9/tlc17b_ek; T=$R9/.tlc17b_ek.tmp.$$
[ ! -e $D ] || { echo "$D exists"; exit 1; }
cp -r $HERE/tlc17b_ek $T; cp $R9/tlc17b_e/measure_orch_tlc17b.sh $T/
cd $T
perl -0pi -e '
  s{\nset -uo pipefail\n}{\n# tlc17b_ek (12-27): SEEDS_<family> gives a family its own number of episodes per problem (T1pub: T1PUB_SEEDS), CONC_<family> its own concurrency; the others take the phase\x27s.\nset -uo pipefail\nnseed() { local v="SEEDS_\$1"; echo "\${!v:-\$2}"; }   # FAMILY PHASE_SEEDS\nnconc() { local v="CONC_\$1"; echo "\${!v:-\$CONC}"; }   # FAMILY\n} or die "1";
  s{--seeds \$NS --concurrency \$CONC}{--seeds \$(nseed \$F \$NS) --concurrency \$(nconc \$F)} or die "2";
  s{seeds 0-\$\(\(NS - 1\)\) start}{seeds 0-\$((\$(nseed \$F \$NS) - 1)) start} or die "3";
  s{--workers 16 }{--workers \$(nproc) } or die "4";      # the replay check: T1pub re-solves every design (13.5 min for 12 episodes at 12 workers)' measure_orch_tlc17b.sh
md5sum < measure_orch_tlc17b.sh | cut -d' ' -f1 > measure_orch_tlc17b.sh.md5
! grep -lq $'\r' * || { echo "CR in a file"; exit 1; }
for f in *.sh; do bash -n $f; done; chmod +x *.sh
md5sum $(ls | grep -v -e MD5_stage -e T1PUB_SEEDS) > MD5_stage.txt
diff $R9/tlc17b_e/measure_orch_tlc17b.sh measure_orch_tlc17b.sh || true
for r in fcr1g17:$R9/fcr1_eval/meas/runs/sft/episodes_T1pub/fcr1_qwen35_9b_g17 cs3:$R9/rs1_prep/start_ref/cs3/T1pub; do
  mkdir -p $R9/tlc17b_refs/T1pub/${r%%:*}; cp -n ${r#*:}/*__s[0-2].jsonl $R9/tlc17b_refs/T1pub/${r%%:*}/
done
cd $R9; mv $T $D; cat $D/MD5_stage.txt; ls $R9/tlc17b_refs/T1pub/*
