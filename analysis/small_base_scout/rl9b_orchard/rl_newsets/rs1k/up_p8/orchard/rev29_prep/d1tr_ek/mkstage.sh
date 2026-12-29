#!/bin/bash
# mkstage.sh: copies the unchanged reading scripts of d1u_ek into d1tr_ek and derives STAGE_98zz_zk3traind1_9b.sh from the held-out reading's stage file.
set -euo pipefail
R9=/project/community/wxu2/dopt_b1_9b; X=$R9/d1tr_ek; cd $X
cp $R9/d1u_ek/{measure_orch_d1.sh,measure_orch_d1.sh.md5,ep_state.py,pair3_fam_k.py,HARNESS_RS1.md5,STACK_t1w.md5} .
perl -0pe 's/98zz_zk2readd1u_9b/98zz_zk3traind1_9b/g; s/d1u_ek/d1tr_ek/g; s/d1u_eval/d1tr_eval/g; s/# 98zz_zk3traind1_9b:.*?\n# diag1_unpin_rl: T1pub.*?\n/# 98zz_zk3traind1_9b (review of 12-29, Task 8.2): the 9 T1pub training circuits x seeds 0-2 for diag1_unpin_rl and fcr1g17: d1tr_ek\/eval_tr.sh, output dopt_b1_9b\/d1tr_eval.\n# Runs directly after the held-out reading 98zz_zk2readd1u_9b.\n/s; s/start: eval_d1.sh, families \$2, output \$1/start: eval_tr.sh, output \$1/; s/D1_EVAL=\$1 FAMS="\$2" setsid bash \$X\/eval_d1.sh/D1TR_EVAL=\$1 setsid bash \$X\/eval_tr.sh/; s/eval_d1\.sh/eval_tr.sh/g; s/run_eval \$EVD "T1pub T4 T3 T2pub"/run_eval \$EVD "T1pub training circuits"/; s/if \[ d1u = d1p \].*?\nfi\n(?=rm -f \$START\nexit 0)//s' $R9/d1u_ek/STAGE_98zz_zk2readd1u_9b.sh > STAGE_98zz_zk3traind1_9b.sh
chmod +x *.sh post_tr.sbatch; for f in *.sh post_tr.sbatch; do bash -n $f; done
grep -lI $'\r' * && { echo "CR found"; exit 1; } || true
sha256sum T1pub_train.jsonl | cut -c1-8
md5sum $(ls | grep -v MD5_stage.txt) > MD5_stage.txt; cat MD5_stage.txt
cat STAGE_98zz_zk3traind1_9b.sh
