"""rs1k2, start left open (coordinator 12-14 23:30): stage 98a again from the installed stage 98, with stage 87's wait
for the start file in place of stage 98's abort, written to rs1_prep/up_k2/out_b. install_k2b.sh installs it."""
import os
W = "/project/community/wxu2"; R9 = W + "/dopt_b1_9b"; P = R9 + "/rs1_prep"; ST = W + "/dopt_sft/stages"
OUT = P + "/up_k2/out_b"
assert not os.path.exists(OUT), OUT + " exists"
os.makedirs(OUT)


def rd(p):
    s = open(p, newline="").read()
    assert "\r" not in s, p
    return s


def rep(s, a, b, n=1):
    assert s.count(a) == n, (a, s.count(a), n)
    return s.replace(a, b)


s = rd(ST + "/98_rs1k_9b.sh")
s = rep(s, "#!/bin/bash\n", "#!/bin/bash\n"
        "# 98a_rs1k2_9b = stage 98 (rs1k, header below) run again from a start that is decided after the install (coordinator\n"
        "# 12-14 23:30: which checkpoint each stage starts from is settled first). Differences from 98, nothing else:\n"
        "#   start    ONE file, $P/START_rs1k2.env, written last (temp name + mv). The stage waits for it as stage 87 waited\n"
        "#            for START.env (stage 87's seven lines: GPUs idle until the file is there, exit 75 at a chain USR1).\n"
        "#            Contents as START_rs1k.env: START_MODEL = a stored merged directory with MERGE.json (its\n"
        "#            <dir>.SHA1SUMS checked when present), or START_ADAPTER + START_ADAPTER_SHA1 with a node-local\n"
        "#            START_MODEL (an adapter on the Qwen3.5-9B snapshot, merged on the node); START_NAME, REF_NAME and\n"
        "#            START_REF_<F> for stage 98b. The fresh LoRA sits on START_MODEL, so the KL 0.05 reference pass is the\n"
        "#            start. Prepared candidate: $P/START_rs1k2.env.t4d1c38 (t4d1c step 38 merged on cs3 =\n"
        "#            $R9/merged_t4d1c38, adapter sha1 2df093e33c65, merged_t4d1c38.SHA1SUMS).\n"
        "#   run dir  $R9/rs1k2 (fresh LoRA, optimizer and sampler; adv_scale.json seeded from the same seed file); Drive\n"
        "#            gdrive:dopt_backup/orchard/project/dopt_b1_9b/rs1k2\n"
        "# Same code tree impl_rs1k, pool_rs1, harness_rs1, T1pub stack, SPEC.env, draw (T1pub 103 / T3 14 / T4 11), 2-call\n"
        "# window, estimator c, lr 1e-5, LoRA r64 / a128, KL 0.05 low_var_kl, progress rule (window 6), STOP_REQUEST stop,\n"
        "# checkpoint every update with its Drive backup. Held-out: 98b_evalrs1k2_9b.\n"
        "# Stop: the progress rule, or touch dopt_b1_9b/rs1k2/STOP_REQUEST.\n")
s = rep(s, "\nRUN=$R9/rs1k\n", "\nRUN=$R9/rs1k2\n")
s = rep(s, "\nME=98_rs1k_9b\n", "\nME=98a_rs1k2_9b\n")
s = rep(s, "\nST=$P/START_rs1k.env\n", "\nST=$P/START_rs1k2.env\n")
s = rep(s, '[ -s $ST ] || { log "ABORT: $ST missing (the cs3 start file, written at install)"; exit 2; }\n',
        'if [ ! -s $ST ]; then\n'
        '  log "waiting for $ST (the start-model decision); GPUs idle until it is written"\n'
        '  while [ ! -s $ST ]; do\n'
        '    if [ -e $CHAIN_DIR/USR1 ] && [ $CHAIN_DIR/USR1 -nt $START ]; then log "chain USR1 while waiting for $ST"; rm -f $START; exit 75; fi\n'
        '    sleep 20\n'
        '  done\n'
        'fi\n')
code = s.split("set -uo pipefail", 1)[1]
assert "$R9/rs1k\n" not in code and "98_rs1k" not in code and "START_rs1k.env" not in code and "IMPL=$R9/impl_rs1k\n" in code
assert code.index("START=/tmp/${ME}_start_") < code.index("if [ ! -s $ST ]; then") < code.index("source $ST")
open(OUT + "/98a_rs1k2_9b.sh", "w", newline="").write(s)
print("wrote 98a_rs1k2_9b.sh", len(s))
