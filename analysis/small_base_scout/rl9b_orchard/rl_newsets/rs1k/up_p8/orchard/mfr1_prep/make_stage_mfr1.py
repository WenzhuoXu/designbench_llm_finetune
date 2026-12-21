"""Writes mfr1_prep/run_98t_mfr1.sh (the body of stage 98t_mfr1_9b) from cbr1_prep/run_98r_cbr1.sh (read, never changed):
impl_mfr1, pool_pkb1 plus the T2pub anchor starts (mfr1_prep/anchor_t2pub/pool.jsonl), run dir mfr1, config b1_9b_mfr1, mode
gpg_mix1_mfr1, draw mfr1_prep/QUOTAS_mfr1.json, start merged_fcr1g17 (mfr1/START.env), the T3 finish cache seeded from
mfr1_prep/fin_cache_t3, the archive warm seed mfr1_prep/arch_seed/arch_seed.jsonl. Usage: python make_stage_mfr1.py SRC OUT"""
import sys
t = open(sys.argv[1], encoding="utf-8").read().replace("\r", "")


def rep(a, b, n=1):
    global t
    assert t.count(a) == n, (a[:80], t.count(a))
    t = t.replace(a, b)


i0 = t.index("set -uo pipefail\n")
t = """#!/bin/bash
# run_98t_mfr1.sh: the body of stage 98t_mfr1_9b (path stage 11 = mfr1; coordinator 12-21; STAGE11_GEMINI.md sections 3
# and 5 with its "Coordinator gate (12-21)"). Built by mfr1_prep/make_stage_mfr1.py from cbr1_prep/run_98r_cbr1.sh.
#   code     $R9/impl_mfr1 (= impl_cbr1 with: budget-closed groups (model-caused failures stay members at G+ = 0,
#            D = min(0, D)), unclipped per-cell RMS scale to sigma_ref = the cells' median, trajectory-level DAPO term
#            -sigma_ref x ramp centred over the members; T3|improve full H = 4 on gate-open windows, trained turns
#            j <= j_end at w_row = 1 / (j_end + 1); frontier-first archive draws (T3|improve, T1pub|repair); E_c draws by
#            G+(tau*); T2pub|anchor KL-only rows; impl_mfr1/MD5SUMS)
#   draw     64 starts x 8 sessions an update by mfr1/QUOTAS.json (= mfr1_prep/QUOTAS_mfr1.json: T3|improve 24, T1pub|repair
#            16, T3|repair 7, T4|improve 8, T4|repair 5, T2pub|anchor 4)
#   pool     $R9/pool_pkb1 (sha1 in mfr1_prep/SPEC.env); anchor starts mfr1_prep/anchor_t2pub/pool.jsonl (ANCHOR.md5)
#   run dir  $R9/mfr1 (fresh LoRA r64 / a128 on START_MODEL, KL .05 low_var_kl to START_MODEL, lr 1e-5, token-mean)
#   start    mfr1/START.env (merged_fcr1g17)
# Stop: the progress rule (mode gpg_mix1_mfr1, window 6, v_hat of the members' first rows of fixed-pool RL starts, replay,
# archive and anchor starts excluded), the think line (two updates above .15 over the 5 RL cells), or touch
# dopt_b1_9b/mfr1/STOP_REQUEST. Held-out: 98u_evalmfr1_9b. Phase times of update 1 in mfr1/phase_times_mfr1.txt.
""" + t[i0:]
rep("X=$R9/cbr1_prep\n", "X=$R9/mfr1_prep\n")
rep("IMPL=$R9/impl_cbr1\n", "IMPL=$R9/impl_mfr1\n")
rep("RUN=$R9/cbr1\n", "RUN=$R9/mfr1\n")
rep("ME=98r_cbr1_9b\n", "ME=98t_mfr1_9b\n")
rep('[ -f $RUN/DONE ] && { log "$RUN/DONE exists (cbr1 ended by its own rule): nothing to do"; exit 0; }\n',
    '[ -f $RUN/DONE ] && { log "$RUN/DONE exists (mfr1 ended by its own rule): nothing to do"; exit 0; }\n')
rep('[ -s $X/QUOTAS_cbr1.json ] || { log "ABORT: $X/QUOTAS_cbr1.json missing"; exit 3; }\n',
    '[ -s $X/QUOTAS_mfr1.json ] || { log "ABORT: $X/QUOTAS_mfr1.json missing"; exit 3; }\n'
    'ANCH=$X/anchor_t2pub/pool.jsonl\n'
    '[ -s $ANCH ] && (cd / && md5sum -c --quiet $X/ANCHOR.md5) || { log "ABORT: $ANCH missing or fails $X/ANCHOR.md5"; exit 3; }\n')
rep("Y=$IMPL/configs/b1_9b_cbr1.yaml\n", "Y=$IMPL/configs/b1_9b_mfr1.yaml\n")
rep("grep -q '^  adv_version: fcr1' $Y", "grep -q '^  adv_version: mfr1' $Y")
rep("grep -q '^  dopt_cell_value: {T3: {improve: cbr1}}' $Y", "grep -q '^  dopt_cell_value: {T3: {improve: mfr1}}' $Y && grep -q '^  dopt_arch_frontier:' $Y && grep -q '^  dopt_anchor_pool:' $Y")
rep("/ adv_version fcr1 /", "/ adv_version mfr1 /")
rep("/ cbr1 / cell value cbr1 /", "/ cbr1 / cell value mfr1 / arch frontier / anchor pool /")
rep('[ -s $ST ] || { log "ABORT: $ST missing (written at the build: merged_fcr1g17)"; exit 3; }\n',
    '[ -s $ST ] || { log "ABORT: $ST missing (written at the build: merged_fcr1g17)"; exit 3; }\n')
rep("  cp $X/QUOTAS_cbr1.json $Q.tmp && mv $Q.tmp $Q", "  cp $X/QUOTAS_mfr1.json $Q.tmp && mv $Q.tmp $Q")
rep("# cbr1: the T3 finish cache starts from the merged stored finishes (cbr1_prep/fin_cache_t3; entries never overwritten)",
    "# mfr1: the T3 finish cache starts from the merged stored finishes (mfr1_prep/fin_cache_t3, cbr1's included; never overwritten)")
rep("DOPT_B1_9B_CONFIG_NAME=b1_9b_cbr1 DOPT_B1_PR_WINDOW=6 DOPT_B1_PR_MODE=gpg_mix1_cbr1",
    "DOPT_B1_9B_CONFIG_NAME=b1_9b_mfr1 DOPT_B1_PR_WINDOW=6 DOPT_B1_PR_MODE=gpg_mix1_mfr1")
rep("export DOPT_CBR1_ARCH_SEED=$ASEED\n", "export DOPT_MFR1_ARCH_SEED=$ASEED DOPT_MFR1_ANCHOR_POOL=$ANCH\n")
rep("x.get('mode') == 'gpg_mix1_cbr1' and", "x.get('mode') == 'gpg_mix1_mfr1' and")
rep("(progress.jsonl, mode gpg_mix1_cbr1, one per step)", "(progress.jsonl, mode gpg_mix1_mfr1, one per step; T2pub|anchor rows out)")
rep("$RUN/phase_times_cbr1.txt", "$RUN/phase_times_mfr1.txt", t.count("$RUN/phase_times_cbr1.txt"))
rep("$RUN/phase_times_cbr1.tmp", "$RUN/phase_times_mfr1.tmp", t.count("$RUN/phase_times_cbr1.tmp"))
rep("(first of cbr1)", "(first of mfr1)")
left = [l for l in t.splitlines() if "cbr1" in l]
open(sys.argv[2], "w", encoding="utf-8", newline="\n").write(t)
print("ok", len(t.splitlines()), "lines; cbr1 left:", left)
