#!/bin/bash
# kit of Job 3 from Job 2's kit (string edits only)
set -euo pipefail
D=t1opc/kit
perl -0pe '
s/^# run_j2pub\.sh.*?\n(?=# A failed episode)/# run_t1pubc.sh (review 12-29, Job 3; from j2pub\/run_j2pub.sh): held-out T1pub, 4 circuits x seeds 0-20, fcr1g17 on the t1opc interface: problems\n# t1opc_prep\/heldout\/T1pub_t1opc.jsonl, harness harness_t1opc, solver stack lab27\/t1opw\/stack; everything else as in t1pubw_eval and t1pubo_eval\n# (vLLM 0.29.0 bf16, max-model-len 131072, max-num-seqs 64, B 40, think budget 8000, answer cap 1024, T 1.0, top-p .95, top-k 20, presence penalty 1.5,\n# k_recent 3); 84 episodes at once on four servers. Method name, and so episode ids and sampling seeds, are those of the stored fcr1g17 lines.\n/ms;
s/harness_rs1/harness_t1opc/g; s#lab27/t1w#lab27/t1opw#g; s/STACK_t1w/STACK_t1opw/g; s#rs1_prep/heldout/T1pub\.jsonl#t1opc_prep/heldout/T1pub_t1opc.jsonl#g;
s/1c4d2be3/\@SHA8\@/g; s/ALL="lab27s8 rs1k2"/ALL="fcr1c"/; 
s/declare -A NAME=.*?TRY=\(\)/declare -A NAME=([fcr1c]=fcr1_qwen35_9b_g17) SET=([fcr1c]=fcr1c) MN=([fcr1c]=fcr1g17) MD=([fcr1c]=\$R9\/merged_fcr1g17) EP=() SRV=() URLS=() CP=() TRY=()/s;
s/    lab27s8\) client.*?;;\n    rs1k2\) client.*?;;\n/    fcr1c) client fcr1c "Qwen\/Qwen3.5-9B\@c2022362+fcr1-step17-adapter\@67fe0ef47b02(merged on the fcr1 start \x27pkb1g18\x27, \$R9\/merged_pkb1g18)" \\\n      "fcr1 step 17 (fcr1\/ckpt_gpg\/global_step_17\/actor) (LoRA r\/alpha 64 128.0, merged bf16; \${MD[fcr1c]})" & ;;\n/s;
s/  declare -A G\n.*?\n  for L in \$LINES_; do serve \$L "\$\{G\[\$L\]\}" --model \$\{MD\[\$L\]\} --served-model-name \$L/  for L in \$LINES_; do serve \$L "0 1 2 3" --model \${MD[\$L]} --served-model-name \${MN[\$L]}/s;
s/\[ -f \$H\/dopt\/FORMAT_V2 \] \|\| \{ log "ABORT: harness \$H"; exit 3; \}/[ -f \$H\/dopt\/FORMAT_V2 ] && (cd \$H && md5sum -c --quiet \$X\/HARNESS_T1OPC.md5) > \$OUT\/logs\/harness_md5.log 2>&1 || { log "ABORT: harness \$H"; exit 3; }/;
s/j2pub/t1pubc/g; s/J2PUB/T1PUBC/g;' j2pub/run_j2pub.sh > $D/run_t1pubc.sh
perl -0pe '
s/98zz_zj2pub_9b/98zz_zn3pubc_9b/g; s/harness_rs1/harness_t1opc/g; s#lab27/t1w#lab27/t1opw#g; s/STACK_t1w/STACK_t1opw/g; s#rs1_prep/heldout/T1pub\.jsonl#t1opc_prep/heldout/T1pub_t1opc.jsonl#g;
s/\[lab27s8\]=lab27s8_qwen35_9b \[rs1k2\]=rs1k2_qwen35_9b_g17/[fcr1c]=fcr1_qwen35_9b_g17/;
s/\(cd \$R9\/lab27\/t1opw && md5sum -c --quiet \$X\/STACK_t1opw.md5\) \|\|/(cd \$R9\/lab27\/t1opw && md5sum -c --quiet \$X\/STACK_t1opw.md5) && (cd \$H && md5sum -c --quiet \$X\/HARNESS_T1OPC.md5) ||/;
s/j2pub/t1pubc/g; s/J2PUB/T1PUBC/g;' j2pub/verify_j2pub.sbatch > $D/verify_t1pubc.sbatch
perl -0pe '
s/# 98zz_zj2pub_9b: .*?\n/# 98zz_zn3pubc_9b: held-out T1pub, seeds 0-20, fcr1g17 on the t1opc interface (operating points in the latest reading only, evaluated m): t1pubc\/run_t1pubc.sh, output dopt_b1_9b\/t1pubc_eval. Review of 12-29, Job 3.\n/;
s/98zz_zj2pub_9b/98zz_zn3pubc_9b/g; s/j2pub/t1pubc/g;' j2pub/STAGE_98zz_zj2pub_9b.sh > $D/STAGE_98zz_zn3pubc_9b.sh
