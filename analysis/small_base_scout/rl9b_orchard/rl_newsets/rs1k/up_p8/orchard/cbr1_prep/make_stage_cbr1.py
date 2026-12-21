"""Writes cbr1_prep/run_98r_cbr1.sh (the body of stage 98r_cbr1_9b) from fcr1_prep/run_98p_fcr1.sh (read, never changed):
impl_cbr1, pool_pkb1, run dir cbr1, config b1_9b_cbr1, mode gpg_mix1_cbr1, draw cbr1_prep/QUOTAS_cbr1.json, start
merged_fcr1g17 (cbr1/START.env), the T3 finish cache seeded from cbr1_prep/fin_cache_t3, the archive warm seed
cbr1_prep/arch_seed/arch_seed.jsonl. Usage: python make_stage_cbr1.py SRC OUT"""
import sys
t = open(sys.argv[1], encoding="utf-8").read().replace("\r", "")


def rep(a, b, n=1):
    global t
    assert t.count(a) == n, (a[:80], t.count(a))
    t = t.replace(a, b)


i0 = t.index("set -uo pipefail\n")
t = """#!/bin/bash
# run_98r_cbr1.sh: the body of stage 98r_cbr1_9b (path stage 10 = cbr1; coordinator 12-21; STAGE10_GEMINI.md sections 3
# and 5 with its "Coordinator gate (12-21)"). Built by cbr1_prep/make_stage_cbr1.py from fcr1_prep/run_98p_fcr1.sh.
#   code     $R9/impl_cbr1 (= impl_fcr1d with: T3|improve valued on one continuous footing B(C) = -min(raw_min(C),
#            m_cont(C)) / s_P for C_0 and every new class (pkval.cbr1_t3_value, m_cont = fin_t3f's unrounded end point),
#            H = 4 with the spec's early stop, every executed turn trained at w_row = 1 / L_i, multi-turn E_c replay;
#            7-regime T3 archive (feas: lowest m_cont, post: lowest V per (pid, signature)) warm-seeded from stored train
#            sessions; T1pub|repair K = 1, j = 0 only, UCB over the vs archive keys, hard-start E_c rule; K_T3|improve
#            calibrated at update 1 into cbr1/k_table_cbr1.json; impl_cbr1/MD5SUMS)
#   draw     64 starts x 8 sessions an update by cbr1/QUOTAS.json (= cbr1_prep/QUOTAS_cbr1.json: T3|improve 24, T1pub|repair
#            20, T3|repair 7, T4|improve 8, T4|repair 5; no T1pub|improve, no T2pub)
#   pool     $R9/pool_pkb1 (sha1 in cbr1_prep/SPEC.env)
#   run dir  $R9/cbr1 (fresh LoRA r64 / a128 on START_MODEL, KL .05 low_var_kl to START_MODEL, lr 1e-5, token-mean)
#   start    cbr1/START.env (merged_fcr1g17)
# Stop: the progress rule (mode gpg_mix1_cbr1, window 6, v_hat of the members' first rows of fixed-pool starts, replay
# starts excluded), the think line (two updates above .15), or touch dopt_b1_9b/cbr1/STOP_REQUEST.
# Held-out: 98s_evalcbr1_9b. Phase times of update 1 in cbr1/phase_times_cbr1.txt.
""" + t[i0:]
rep("X=$R9/fcr1_prep\n", "X=$R9/cbr1_prep\n")
rep("IMPL=$R9/impl_fcr1\n", "IMPL=$R9/impl_cbr1\n")
rep("RUN=$R9/fcr1\n", "RUN=$R9/cbr1\n")
rep("ME=98p_fcr1_9b\n", "ME=98r_cbr1_9b\n")
rep('[ -f $RUN/DONE ] && { log "$RUN/DONE exists (fcr1 ended by its own rule): nothing to do"; exit 0; }\n',
    '[ -f $RUN/DONE ] && { log "$RUN/DONE exists (cbr1 ended by its own rule): nothing to do"; exit 0; }\n')
rep('[ -s $X/QUOTAS_fcr1.json ] || { log "ABORT: $X/QUOTAS_fcr1.json missing"; exit 3; }\n',
    '[ -s $X/QUOTAS_cbr1.json ] || { log "ABORT: $X/QUOTAS_cbr1.json missing"; exit 3; }\n'
    'ASEED=$X/arch_seed/arch_seed.jsonl\n'
    '[ -s $ASEED ] && (cd / && md5sum -c --quiet $X/ARCH_SEED.md5) || { log "ABORT: $ASEED missing or fails $X/ARCH_SEED.md5"; exit 3; }\n')
rep("Y=$IMPL/configs/b1_9b_fcr1.yaml\n", "Y=$IMPL/configs/b1_9b_cbr1.yaml\n")
rep("grep -q '^  fcr1_all_turns:' $Y", "grep -q '^  fcr1_all_turns: \\[\"T3|improve\"\\]' $Y && grep -q '^  cbr1: true' $Y")
rep("[ -s $IMPL/configs/q_table_fcr1.json ]", "grep -q '^  dopt_cell_value: {T3: {improve: cbr1}}' $Y && [ -s $IMPL/configs/q_table_fcr1.json ]")
rep("/ fcr1_all_turns /", "/ fcr1_all_turns T3|improve / cbr1 / cell value cbr1 /")
rep('[ -s $ST ] || { log "ABORT: $ST missing (written at the build: merged_pkb1g18)"; exit 3; }\n',
    '[ -s $ST ] || { log "ABORT: $ST missing (written at the build: merged_fcr1g17)"; exit 3; }\n')
rep("""if [ ! -s $Q ]; then
  cp $X/QUOTAS_fcr1.json $Q.tmp && mv $Q.tmp $Q || { log "ABORT: could not place $Q"; exit 3; }
fi
""", """if [ ! -s $Q ]; then
  cp $X/QUOTAS_cbr1.json $Q.tmp && mv $Q.tmp $Q || { log "ABORT: could not place $Q"; exit 3; }
fi
# cbr1: the T3 finish cache starts from the merged stored finishes (cbr1_prep/fin_cache_t3; entries never overwritten)
if [ ! -e $RUN/fin_cache_t3/.seeded ]; then
  (cd $X/fin_cache_t3 && find . -name '*.json' ! -name '*.tmp*' -print0 | while IFS= read -r -d '' f; do
     [ -e "$RUN/fin_cache_t3/$f" ] || { mkdir -p "$RUN/fin_cache_t3/$(dirname "$f")"; cp "$f" "$RUN/fin_cache_t3/$f.cp$$" && mv "$RUN/fin_cache_t3/$f.cp$$" "$RUN/fin_cache_t3/$f"; }
   done) && date > $RUN/fin_cache_t3/.seeded || { log "ABORT: could not seed $RUN/fin_cache_t3"; exit 3; }
  log "fin_cache_t3 seeded: $(find $RUN/fin_cache_t3 -name '*.json' | wc -l) stored finishes"
fi
""")
rep("DOPT_B1_9B_CONFIG_NAME=b1_9b_fcr1 DOPT_B1_PR_WINDOW=6 DOPT_B1_PR_MODE=gpg_mix1_fcr1",
    "DOPT_B1_9B_CONFIG_NAME=b1_9b_cbr1 DOPT_B1_PR_WINDOW=6 DOPT_B1_PR_MODE=gpg_mix1_cbr1")
rep("export DOPT_PKB1_T3_KIT=$KIT3 DOPT_PKB1_T3_FIN_CACHE=$RUN/fin_cache_t3 DOPT_PKB1_QUOTAS=$Q\n",
    "export DOPT_PKB1_T3_KIT=$KIT3 DOPT_PKB1_T3_FIN_CACHE=$RUN/fin_cache_t3 DOPT_PKB1_QUOTAS=$Q\n"
    "export DOPT_CBR1_ARCH_SEED=$ASEED\n")
rep("x.get('mode') == 'gpg_mix1_fcr1' and", "x.get('mode') == 'gpg_mix1_cbr1' and")
rep("(progress.jsonl, mode gpg_mix1_fcr1, one per step)", "(progress.jsonl, mode gpg_mix1_cbr1, one per step)")
rep("$RUN/phase_times_fcr1.txt", "$RUN/phase_times_cbr1.txt", t.count("$RUN/phase_times_fcr1.txt"))
rep("$RUN/phase_times_fcr1.tmp", "$RUN/phase_times_cbr1.tmp", t.count("$RUN/phase_times_fcr1.tmp"))
rep("(first of fcr1)", "(first of cbr1)")
left = [l for l in t.splitlines() if "fcr1" in l and "q_table_fcr1" not in l and "fcr1_prep/run_98p" not in l
        and "fcr1_all_turns" not in l and "merged_fcr1g17" not in l]
open(sys.argv[2], "w", encoding="utf-8", newline="\n").write(t)
print("ok", len(t.splitlines()), "lines; fcr1 left:", left)
