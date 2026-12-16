"""Path stage 4 (coordinator 12-15 19:20: the rs1k repair RL, second pass = rs1k3) and its evaluation. Builds into ./out,
by asserted replacements from installed files:
  98f_rs1k3_9b.sh      from stages/98a_rs1k2_9b.sh (the start file is decided by the stage: decide_start_rs1k3.sh)
  98g_evalrs1k3_9b.sh  from stages/98b_evalrs1k2_9b.sh
  eval_rs1k3.sh        from rs1_prep/eval_rs1k2.sh
  readouts_rs1k3.sh    from rs1_prep/readouts_rs1k2.sh
Nothing installed is written here (install_p5.sh installs)."""
import os

W = "/project/community/wxu2"
R9 = W + "/dopt_b1_9b"
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
os.makedirs(OUT, exist_ok=True)


def rep(s, a, b, n=1):
    assert s.count(a) == n, (a[:70], s.count(a), n)
    return s.replace(a, b)


def body_of(path):
    s = open(path).read()
    assert "\r" not in s, path
    return s[s.index("set -uo pipefail\n"):]


def write(name, text):
    open(os.path.join(OUT, name), "w", newline="\n").write(text)


# ------------------------------------------------------------------ 98f: training
b = body_of(W + "/dopt_sft/stages/98a_rs1k2_9b.sh")
b = rep(b, "RUN=$R9/rs1k2\n", "RUN=$R9/rs1k3\nK3=$R9/rs1k3_prep\n")
b = rep(b, "ME=98a_rs1k2_9b", "ME=98f_rs1k3_9b")
a = "source $P/SPEC.env\n"
b = rep(b, a, a + """(cd $K3 && md5sum -c --quiet MD5SUMS_stage_k3) || { log "ABORT: $K3 fails MD5SUMS_stage_k3"; exit 4; }
[ -e $R9/t4d1p/DONE ] || [ -e $CHAIN_DIR/stages/98c_t4d1p_9b.failed ] \\
  || { log "ABORT: stage 98c (t4d1p) has neither stopped ($R9/t4d1p/DONE) nor failed"; exit 3; }
""")
i = b.index("ST=$P/START_rs1k2.env\n")
j = b.index("unset START_MODEL START_ADAPTER START_ADAPTER_SHA1\nsource $ST\n")
assert b.count("ST=$P/START_rs1k2.env\n") == 1 and i < j
b = b[:i] + "@@D@@" + b[j:]
assert "rs1k2" not in b, [l for l in b.splitlines() if "rs1k2" in l]
DEC = r"""# first start: the second pass's start rule (CPU, this node; rs1k3_prep/decide_start_rs1k3.sh) writes $RUN/START.env
mkdir -p $RUN/logs
ST=$RUN/START.env
if [ ! -s $ST ]; then
  log "start rule: decide_start_rs1k3.sh (t4d1p's stop line, stage 98d's table, 98d's and 98e's episodes; a checkpoint start is merged into $R9/merged_t4d1pg<N>)"
  setsid bash $K3/decide_start_rs1k3.sh $RUN > $RUN/logs/decide_start_${SLURM_JOB_ID:-x}.log 2>&1 &
  DP=$!
  while kill -0 $DP 2>/dev/null; do
    if [ -e $CHAIN_DIR/USR1 ] && [ $CHAIN_DIR/USR1 -nt $START ]; then
      log "chain USR1 during the start rule: stopped (the rerun decides again)"; kill -TERM -- -$DP 2>/dev/null; rm -f $START; exit 75
    fi
    sleep 10
  done
  wait $DP || { log "ABORT: the start rule failed ($(tail -n 1 $RUN/logs/decide_start_${SLURM_JOB_ID:-x}.log | cut -c1-300))"; exit 3; }
fi
[ -s $ST ] || { log "ABORT: $ST missing after the start rule"; exit 3; }
log "start file: $(grep -E '^START_(NAME|MODEL|RULE|REASON)=' $ST | tr '\n' ' ' | cut -c1-700)"
"""
b = rep(b, "@@D@@", DEC)
H98F = r"""#!/bin/bash
# 98f_rs1k3_9b: path stage 4 = the rs1k repair RL, second pass (coordinator 12-15 19:20; PATH.md "Second pass, settled
# 12-15 19:20"). = stage 98a_rs1k2_9b.sh (built from it by up_p5/gen_p5.py; its header describes the recipe) with:
#   run dir  $R9/rs1k3 (fresh LoRA r64 / a128, optimizer and sampler; adv_scale.json seeded from the same seed file);
#            Drive gdrive:dopt_backup/orchard/project/dopt_b1_9b/rs1k3
#   start    decided by the stage itself from files at its first start, no waiting: rs1k3_prep/decide_start_rs1k3.sh
#            writes $RUN/START.env (copied to START_USED.env; START_RULE.json; lines in $RUN/LOG.txt):
#            t4d1p's stop checkpoint merged on merged_rs1k2g17 into $R9/merged_t4d1pg<N> (MERGE.json, SHA1SUMS),
#            unless stage 98d's table shows T4 (b) of t4d1p - its start below 0, a held-out think-budget rate of
#            t4d1p is above .15 in a family measured (98d T4; 98e T1pub, T3, T2pub), t4d1p ended otherwise than by its
#            progress rule, or 98d did not complete; then $R9/merged_rs1k2g17. The fresh LoRA sits on START_MODEL,
#            so the KL 0.05 reference pass is the start.
# Same code tree impl_rs1k, pool_rs1, harness_rs1, T1pub stack, SPEC.env, draw (T1pub 103 / T3 14 / T4 11), 2-call
# window, reward.py, estimator c, lr 1e-5, KL 0.05 low_var_kl, progress rule (window 6), STOP_REQUEST stop (the think
# line), checkpoint every update with its Drive backup; resumes across a chain boundary (USR1 -> 75). File list of the
# start rule: rs1k3_prep/MD5SUMS_stage_k3. Held-out: 98g_evalrs1k3_9b.
# Stop: the progress rule, or touch dopt_b1_9b/rs1k3/STOP_REQUEST.
# Exit codes as 98a; 3 also: stage 98c neither stopped nor failed, or the start rule failed; 4 also: MD5SUMS_stage_k3.
"""
write("98f_rs1k3_9b.sh", H98F + b)

# ------------------------------------------------------------------ 98g: evaluation stage
b = body_of(W + "/dopt_sft/stages/98b_evalrs1k2_9b.sh")
b = rep(b, "EVD=$R9/rs1k2_eval;", "EVD=$R9/rs1k3_eval; K3=$R9/rs1k3_prep;")
b = rep(b, "ME=98b_evalrs1k2_9b", "ME=98g_evalrs1k3_9b")
b = rep(b, '(cd $P && md5sum -c --quiet MD5SUMS_evalk2) || { log "ABORT: MD5SUMS_evalk2 check failed"; exit 2; }',
        '(cd $K3 && md5sum -c --quiet MD5SUMS_evalk3) || { log "ABORT: MD5SUMS_evalk3 check failed"; exit 2; }')
b = rep(b, "stage 98a has not stopped", "stage 98f has not stopped")
b = rep(b, "setsid bash $P/eval_rs1k2.sh &", "setsid bash $K3/eval_rs1k3.sh &")
b = b.replace("rs1k2", "rs1k3")
H98G = r"""#!/bin/bash
# 98g_evalrs1k3_9b: held-out evaluation of path stage 4 (rs1k3, 98f_rs1k3_9b), the stage-98b form unchanged
# (coordinator 12-15 19:20): the checkpoint the run stops at, held-out T1pub (4 x 3), T4 v4.2 (10 x 3), T3 (10 x 3),
# B 40, by dopt_b1_9b/rs1k3_prep/eval_rs1k3.sh (= rs1_prep/eval_rs1k2.sh for this run), output dopt_b1_9b/rs1k3_eval.
# Tables (rs1k3_eval/tables, readouts_rs1k3.sh = readouts_rs1k2.sh): paired with the stage's actual start's stored
# episodes, named in rs1k3/START_USED.env (t4d1p's: T1pub and T3 from stage 98e, T4 from stage 98d; on the fallback
# rs1k2 step 17's from rs1k2_eval; a family without a stored set is measured on the start by this stage), and with
# cs3's (rs1k3_prep/REF_cs3_rs1k3.env). The stage's reading is T1pub (a); T4 and T3 stand beside it.
# = stage 98b_evalrs1k2_9b.sh with these names (up_p5/gen_p5.py); file list rs1k3_prep/MD5SUMS_evalk3.
# Stop: touch dopt_b1_9b/rs1k3_eval/STOP (measurement stopped, per-decision checkpoints kept, exit 0).
# Exit codes: 0 measured (+ tables), or STOP; 2 files changed (MD5SUMS_evalk3) / usr1_boundary.sh missing; 3 rs1k3
# not stopped (rs1k3/DONE missing) / GPUs not free; 75 chain USR1 (resumable); other = eval_rs1k3.sh's rc.
"""
write("98g_evalrs1k3_9b.sh", H98G + b)

# ------------------------------------------------------------------ eval_rs1k3.sh
b = body_of(R9 + "/rs1_prep/eval_rs1k2.sh")
b = rep(b, "RUN=$R9/rs1k2; EVD=${RS1K2_EVAL:-$R9/rs1k2_eval}", "RUN=$R9/rs1k3; EVD=${RS1K3_EVAL:-$R9/rs1k3_eval}; K3=$R9/rs1k3_prep")
b = rep(b, '"rs1k2 step $N (RL stage 1 on T1pub, T4 v4.2, T3 from $START_NAME)"',
        '"rs1k3 step $N (repair RL, second pass, from $START_NAME)"')
b = rep(b, "bash $P/readouts_rs1k2.sh", "bash $K3/readouts_rs1k3.sh", 2)
b = rep(b, "for RF in $P/REF_PARENT_rs1k2.env $P/REF2_rs1k2.env; do", "for RF in $K3/REF_cs3_rs1k3.env; do")
b = b.replace("rs1k2", "rs1k3")
HEV = r"""#!/bin/bash
# eval_rs1k3.sh = rs1_prep/eval_rs1k2.sh (stage 98b's measurement; built from it by up_p5/gen_p5.py; its header
# describes the steps) for rs1k3, path stage 4 (the rs1k repair RL, second pass): run dir dopt_b1_9b/rs1k3, output
# dopt_b1_9b/rs1k3_eval, arm rs1k3_qwen35_9b_g<N>, merged on the run's start (START_MODEL of rs1k3/START_USED.env).
# Main tables: against the reference named in the start file = the run's actual start (REF_NAME, START_REF_<F>: its
# stored held-out episodes; a family without a line there is measured on the start model here, rs1k3_eval/meas_start).
# Second reference: rs1k3_prep/REF_cs3_rs1k3.env = cs3's stored episodes (tables pair3_rs1k3_vs_cs3_<F>).
# Same measurement script (rs1_prep/measure_orch_rs1.sh), held-out files (rs1_prep/heldout), readouts by
# rs1k3_prep/readouts_rs1k3.sh. Drive: orchard/project/dopt_b1_9b/rs1k3_eval.
# TERM (the stage on chain USR1 or STOP): client and servers stopped, rc 75.
"""
write("eval_rs1k3.sh", HEV + b)

# ------------------------------------------------------------------ readouts_rs1k3.sh
b = body_of(R9 + "/rs1_prep/readouts_rs1k2.sh")
b = rep(b, "RUN=$R9/rs1k2; EVD=${RS1K2_EVAL:-$R9/rs1k2_eval}", "RUN=$R9/rs1k3; EVD=${RS1K3_EVAL:-$R9/rs1k3_eval}")
b = b.replace("rs1k2", "rs1k3")
HRO = r"""#!/bin/bash
# readouts_rs1k3.sh = rs1_prep/readouts_rs1k2.sh (stage 98b's readouts; built from it by up_p5/gen_p5.py) for rs1k3:
# episodes of dopt_b1_9b/rs1k3_eval, tables rs1k3_eval/tables/{readout_rs1k3_<F>, readout_<REF>_<F>,
# pair_rs1k3_<REF>_<F>, pair3_rs1k3_vs_<REF>_<F>} (three-seed paired S_B, total d, (a) before both feasible, (b)
# after, se over problems and over seeds; T4 by lab27 step 4's t4pair3.py, T1pub and T3 by step 5's pair3_fam.py).
# The reference is named by REF_NAME of the start file (rs1k3/START_USED.env: the run's actual start and its stored
# episodes, else the ones stage 98g measured in rs1k3_eval/meas_start); START_ENV=<file> gives another reference
# (rs1k3_prep/REF_cs3_rs1k3.env: cs3).
"""
write("readouts_rs1k3.sh", HRO + b)
for n in sorted(os.listdir(OUT)):
    t = open(os.path.join(OUT, n)).read()
    assert "\r" not in t and "RS1K2" not in t, n
print("built:", sorted(os.listdir(OUT)))
