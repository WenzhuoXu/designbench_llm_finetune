"""Writes fcr1_prep/run_98p_fcr1.sh (the body of stage 98p_fcr1_9b) from exr1_prep/run_98n_exr1.sh (read, never changed):
impl_fcr1, pool_pkb1, run dir fcr1, config b1_9b_fcr1, mode gpg_mix1_fcr1, draw fcr1_prep/QUOTAS_fcr1.json, start
merged_pkb1g18 (fcr1/START.env). Usage: python make_stage_fcr1.py SRC OUT"""
import sys
t = open(sys.argv[1], encoding="utf-8").read().replace("\r", "")


def rep(a, b, n=1):
    global t
    assert t.count(a) == n, (a[:80], t.count(a))
    t = t.replace(a, b)


i0 = t.index("set -uo pipefail\n")
t = """#!/bin/bash
# run_98p_fcr1.sh: the body of stage 98p_fcr1_9b (path stage 9 = fcr1; coordinator 12-20 09:20; STAGE9_GEMINI.md sections 3
# and 5), started by stages/98p_fcr1_9b.sh once fcr1_prep/GO exists. Built by fcr1_prep/make_stage_fcr1.py from
# exr1_prep/run_98n_exr1.sh.
#   code     $R9/impl_fcr1 (= impl_exr1b with: flat windows everywhere (no trees); T3|improve leak-free class-basin return
#            (pkval.fcr1_t3_value: gate C(root) != C_0, converged fin_t3f only, 2e-4 tolerance, starts without a converged
#            C_0 finish skipped); T1pub|repair (H 6, early stop) and T3|repair pay only the feasibility crossing
#            w(c) (0.5 + 0.5 q_join) (reward fcr1x); T1pub|repair trains every turn with row weight 1 / L_i on PG and KL
#            (loss dopt_gpg_fcr1); violated-spec-set archive on T1pub|repair; E_c replay (LUFFY) on T3|improve and
#            T1pub|repair; symmetric S_cell / S_ref scale; DAPO drop of groups without return contrast; mini-batch 256;
#            q_table_fcr1.json; impl_fcr1/MD5SUMS)
#   draw     64 starts x 8 sessions an update by fcr1/QUOTAS.json (= fcr1_prep/QUOTAS_fcr1.json: T3|improve 24, T1pub|repair
#            20, T3|repair 7, T4|improve 8, T4|repair 5; no T1pub|improve, no T2pub)
#   pool     $R9/pool_pkb1 (sha1 in fcr1_prep/SPEC.env)
#   run dir  $R9/fcr1 (fresh LoRA r64 / a128 on START_MODEL, KL .05 low_var_kl to START_MODEL, lr 1e-5, token-mean)
#   start    fcr1/START.env (merged_pkb1g18)
# Stop: the progress rule (mode gpg_mix1_fcr1, window 6, v_hat of the members' first rows of fixed-pool starts, replay
# starts excluded), the think line (two updates above .15), or touch dopt_b1_9b/fcr1/STOP_REQUEST.
# Held-out: 98q_evalfcr1_9b. Phase times of update 1 in fcr1/phase_times_fcr1.txt.
""" + t[i0:]
rep("X=$R9/exr1_prep\n", "X=$R9/fcr1_prep\n")
rep("IMPL=$R9/impl_exr1\n", "IMPL=$R9/impl_fcr1\n")
rep("POOL=$R9/pool_exr1\n", "POOL=$R9/pool_pkb1\n")
rep("RUN=$R9/exr1\n", "RUN=$R9/fcr1\n")
rep("ME=98n_exr1_9b\n", "ME=98p_fcr1_9b\n")
rep('[ -f $RUN/DONE ] && { log "$RUN/DONE exists (exr1 ended by its own rule): nothing to do"; exit 0; }\n',
    '[ -f $RUN/DONE ] && { log "$RUN/DONE exists (fcr1 ended by its own rule): nothing to do"; exit 0; }\n')
rep('[ -s $X/CONFIRMED ] || { log "ABORT: $X/CONFIRMED missing (the coordinator\'s confirmation of the variant line)"; exit 3; }\n',
    '[ -s $X/QUOTAS_fcr1.json ] || { log "ABORT: $X/QUOTAS_fcr1.json missing"; exit 3; }\n')
rep("Y=$IMPL/configs/b1_9b_exr1.yaml\n", "Y=$IMPL/configs/b1_9b_fcr1.yaml\n")
rep("grep -q '^  adv_version: txr1' $Y", "grep -q '^  adv_version: fcr1' $Y")
rep("grep -q '^  dopt_cell_tree:' $Y && grep -q '^    ppo_mini_batch_size: 288 ' $Y",
    "grep -q '^  dopt_flat_replay:' $Y && ! grep -q '^  dopt_cell_tree:' $Y && grep -q '^    ppo_mini_batch_size: 256 ' $Y")
rep("grep -q '^      loss_mode: dopt_gpg_luffy ' $Y && grep -q '^  dopt_families: \\[T1pub, T2pub, T3, T4\\]' $Y",
    "grep -q '^  fcr1_all_turns:' $Y && grep -q '^      loss_mode: dopt_gpg_fcr1 ' $Y && grep -q '^  dopt_families: \\[T1pub, T3, T4\\]' $Y")
rep("[ -s $IMPL/configs/q_table_exr1.json ] && [ -s $IMPL/configs/s_table_exr1.json ]",
    "[ -s $IMPL/configs/q_table_fcr1.json ] && [ -s $IMPL/configs/s_table_exr1.json ]")
rep("adv_version txr1 / dopt_cell_tree / mini-batch 288 / exr1 / dopt_gpg_luffy / T2pub, or a table is missing",
    "adv_version fcr1 / flat replay without trees / mini-batch 256 / exr1 / fcr1_all_turns / dopt_gpg_fcr1 / [T1pub, T3, T4], or a table is missing")
rep("mkdir -p $RUN/checks $RUN/logs $RUN/fin_cache $RUN/fin_cache_t3 $RUN/op1p_cache $RUN/t2cd_cache\n",
    "mkdir -p $RUN/checks $RUN/logs $RUN/fin_cache $RUN/fin_cache_t3 $RUN/op1p_cache\n")
rep("find $RUN/fin_cache $RUN/fin_cache_t3 $RUN/op1p_cache $RUN/t2cd_cache -name", "find $RUN/fin_cache $RUN/fin_cache_t3 $RUN/op1p_cache -name")
rep('[ -s $ST ] && [ -s $RUN/START_RULE.json ] || { log "ABORT: $ST / START_RULE.json missing (exr1_prep/start_rule_exr1.py, confirmed)"; exit 3; }\n',
    '[ -s $ST ] || { log "ABORT: $ST missing (written at the build: merged_pkb1g18)"; exit 3; }\n')
rep("""if [ ! -s $Q ]; then
  python3 $IMPL/scripts/quotas_exr1.py --report $POOL/pool_report.json --rule $RUN/START_RULE.json --out $Q > $RUN/logs/quotas.log 2>&1 \\
    || { log "ABORT: quotas_exr1.py failed ($(tail -1 $RUN/logs/quotas.log | cut -c1-300))"; exit 3; }
fi
""", """if [ ! -s $Q ]; then
  cp $X/QUOTAS_fcr1.json $Q.tmp && mv $Q.tmp $Q || { log "ABORT: could not place $Q"; exit 3; }
fi
""")
rep("DOPT_B1_9B_CONFIG_NAME=b1_9b_exr1 DOPT_B1_PR_WINDOW=6 DOPT_B1_PR_MODE=gpg_mix1_exr1 POOL_WAIT_MIN=0 POOL_DREL=orchard/project/dopt_b1_9b/pool_exr1",
    "DOPT_B1_9B_CONFIG_NAME=b1_9b_fcr1 DOPT_B1_PR_WINDOW=6 DOPT_B1_PR_MODE=gpg_mix1_fcr1 POOL_WAIT_MIN=0 POOL_DREL=orchard/project/dopt_b1_9b/pool_pkb1")
rep("x.get('mode') == 'gpg_mix1_exr1' and", "x.get('mode') == 'gpg_mix1_fcr1' and")
rep("(progress.jsonl, mode gpg_mix1_exr1, one per step)", "(progress.jsonl, mode gpg_mix1_fcr1, one per step)")
rep("$RUN/phase_times_exr1.txt", "$RUN/phase_times_fcr1.txt", t.count("$RUN/phase_times_exr1.txt"))
rep("$RUN/phase_times_exr1.tmp", "$RUN/phase_times_fcr1.tmp", t.count("$RUN/phase_times_exr1.tmp"))
rep("(first of exr1)", "(first of fcr1)")
left = [l for l in t.splitlines() if "exr1" in l and "s_table_exr1" not in l and "exr1_prep/run_98n" not in l]
open(sys.argv[2], "w", encoding="utf-8", newline="\n").write(t)
print("ok", len(t.splitlines()), "lines; exr1 left:", left)
