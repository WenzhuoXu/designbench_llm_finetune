"""gen_p6.py: builds the stage files of path stage 5 (imp1; coordinator 12-16 00:30) from the installed stage-4 files
by exact, asserted replacements. Run on Orchard in rs1_prep/up_p6 (reads installed files, writes ./out only).

  out/98h_imp1_9b.sh       from dopt_sft/stages/98f_rs1k3_9b.sh
  out/98i_evalimp1_9b.sh   from dopt_sft/stages/98g_evalrs1k3_9b.sh
  out/eval_imp1.sh         from rs1k3_prep/eval_rs1k3.sh (+ T2pub as stage 98e, + the T4 v4.2 scorer as stage 98d)
Definition of the cell: coordinator 12-16 01:40 (PATH.md "Stage 5, reward revised 12-16 01:40"); the owner's decision of
12-16 05:40: no hand-off (item 4 dropped), episodes run to the call cap in training and in 98i; 98i's T1pub reading is
raw S_40, (b) against the actual start with (a) beside it, paired per circuit and seed, se over circuits and over seeds.
"""
import os

W = "/project/community/wxu2"
R9 = W + "/dopt_b1_9b"
OUT = "out"
os.makedirs(OUT, exist_ok=True)


def rd(p):
    s = open(p, newline="").read()
    assert "\r" not in s, p
    return s


def rep(s, a, b, n=1):
    assert s.count(a) == n, (a[:70], s.count(a), n)
    return s.replace(a, b)


def write(name, s):
    assert "\r" not in s
    open(os.path.join(OUT, name), "w", newline="\n").write(s)
    print("built", name, len(s.splitlines()), "lines")


# ------------------------------------------------------------------ 98h (training)
s = rd(W + "/dopt_sft/stages/98f_rs1k3_9b.sh")
k = s.index("set -uo pipefail\n")
body = s[k:]
head = '''#!/bin/bash
# 98h_imp1_9b: path stage 5 = imp1, circuits after feasibility (coordinator 12-16 00:30; PATH.md "Stage 5, settled
# 12-16 00:30"; roundtable 20261215-232346-edbb P4). The rs1k trainer with one new cell and a per-cell draw:
#   code     $R9/impl_imp1 (= impl_rs1k + the improve cell, its reward and the per-cell draw; impl_imp1/MD5SUMS;
#            diff against impl_rs1k in imp1_prep/impl_imp1_vs_rs1k.diff). impl_rs1k is not touched.
#   cells    T1pub after feasibility (starts with a feasible incumbent on the training circuits), reward revised
#            12-16 01:40: H(after) - H(before), H(c, d) = [0.3 + 0.7 (41 - c) / 40] V(d), V(d) = max(0, L(d) - L(d0)) / s,
#            L = best feasible objective of one training-only local search from d (continuous edit menu, multipliers
#            fixed, at most 20 uncounted ngspice calls, common randomness by problem and d0, cached), d0 = the
#            episode's first raw-feasible design, s = the circuit's median first-feasible objective (imp1_prep/
#            s_table.json, frozen before RL: impl_imp1/configs/s_table_imp1.json); gamma 1 in this cell; -0.1 on
#            refused / malformed / unfinished rows (impl_imp1 dopt_rl/reward.py lsv1, dopt_rl/lsearch.py).
#            No hand-off (owner 12-16 05:40): episodes run to the call cap as before.
#            Repair on T1pub, T3, T4 with rs1k's reward unchanged. No T2pub cell.
#   draw     128 starts an update: T1pub after feasibility 87, T1pub repair 16, T3 repair 14, T4 repair 11; fixed and
#            learner slots half and half; window 2 counted calls (impl_imp1/configs/b1_9b.yaml, per cell).
#   harness  $R9/harness_rs1 (rs1_prep/HARNESS_RS1.md5), as rs1k
#   pool     $R9/pool_imp1b (new; pool_rs1 is not edited), sha1 in imp1_prep/SPEC.env: T1pub improve starts from the
#            lab27 step-4 training episodes behind lab27/t1c/pool2, the drc shards (gdrive:dopt_backup/imp1/
#            drc_train_episodes, complete shards only) and the stored Flash continuations (where they restore); repair
#            starts of T1pub, T3, T4 from pool_rs1. Local-search results of the pool's starts: $POOL/lsearch_seed.
#   run dir  $R9/imp1 (fresh LoRA r64 / a128, optimizer and sampler; adv_scale.json seeded from the impl's seed file);
#            Drive gdrive:dopt_backup/orchard/project/dopt_b1_9b/imp1
#   start    decided by the stage itself from files at its first start, no waiting: imp1_prep/decide_start_imp1.sh
#            (rule d in imp1_prep/start_rule_imp1.py) writes $RUN/START.env, START_RULE.json and a LOG.txt line:
#            rs1k3's stop checkpoint merged on its start (merged_t4d1pg36) into $R9/merged_rs1k3g<N> (MERGE.json,
#            SHA1SUMS), if rs1k3 ended by its progress rule, stage 98g completed, T1pub (a) of rs1k3 - its start
#            (98g's table) is not below 0, and no held-out think-budget rate of rs1k3 is above .15 in a family 98g
#            measured; otherwise $R9/merged_t4d1pg36.
# Everything else as rs1k: 4 siblings, 2 counted calls, KL .05 low_var_kl to START_MODEL, lr 1e-5, estimator c, one
# optimizer step an update, progress window 6, think line .15, T1pub stack; resumes across chain
# boundaries from the last checkpoint.
# = stage 98f_rs1k3_9b.sh with these names (up_p6/gen_p6.py). Files of the start rule and the spec:
# imp1_prep/MD5SUMS_stage_i5. Held-out: 98i_evalimp1_9b.
# Stop: the progress rule, or touch dopt_b1_9b/imp1/STOP_REQUEST.
# Exit codes as 98f; 3 also: stage 98f neither stopped nor failed, or the start rule failed; 4 also: MD5SUMS_stage_i5.
'''
b = body
b = rep(b, "IMPL=$R9/impl_rs1k\n", "IMPL=$R9/impl_imp1\n")
b = rep(b, "POOL=$R9/pool_rs1\n", "POOL=$R9/pool_imp1b\n")
b = rep(b, "RUN=$R9/rs1k3\nK3=$R9/rs1k3_prep\n", "RUN=$R9/imp1\nI5=$R9/imp1_prep\n")
b = rep(b, "ME=98f_rs1k3_9b\n", "ME=98h_imp1_9b\n")
b = rep(b, '[ -s $P/SPEC.env ] || { log "ABORT: $P/SPEC.env missing (written at install from the coordinator\'s specification)"; exit 2; }\nsource $P/SPEC.env\n',
        '[ -s $I5/SPEC.env ] || { log "ABORT: $I5/SPEC.env missing (the pool and families of imp1)"; exit 2; }\nsource $I5/SPEC.env\n')
b = rep(b, '(cd $K3 && md5sum -c --quiet MD5SUMS_stage_k3) || { log "ABORT: $K3 fails MD5SUMS_stage_k3"; exit 4; }\n',
        '(cd $I5 && md5sum -c --quiet MD5SUMS_stage_i5) || { log "ABORT: $I5 fails MD5SUMS_stage_i5"; exit 4; }\n')
b = rep(b, '[ -e $R9/t4d1p/DONE ] || [ -e $CHAIN_DIR/stages/98c_t4d1p_9b.failed ] \\\n  || { log "ABORT: stage 98c (t4d1p) has neither stopped ($R9/t4d1p/DONE) nor failed"; exit 3; }\n',
        '[ -e $R9/rs1k3/DONE ] || [ -e $CHAIN_DIR/stages/98f_rs1k3_9b.failed ] \\\n  || { log "ABORT: stage 98f (rs1k3) has neither stopped ($R9/rs1k3/DONE) nor failed"; exit 3; }\n')
b = rep(b, "# first start: the second pass's start rule (CPU, this node; rs1k3_prep/decide_start_rs1k3.sh) writes $RUN/START.env\n",
        "# first start: stage 5's start rule (CPU, this node; imp1_prep/decide_start_imp1.sh) writes $RUN/START.env\n")
b = rep(b, '  log "start rule: decide_start_rs1k3.sh (t4d1p\'s stop line, stage 98d\'s table, 98d\'s and 98e\'s episodes; a checkpoint start is merged into $R9/merged_t4d1pg<N>)"\n',
        '  log "start rule: decide_start_imp1.sh (rs1k3\'s stop line, stage 98g\'s T1pub table and episodes; a checkpoint start is merged into $R9/merged_rs1k3g<N>)"\n')
b = rep(b, "  setsid bash $K3/decide_start_rs1k3.sh $RUN >", "  setsid bash $I5/decide_start_imp1.sh $RUN >")
b = rep(b, "POOL_DREL=orchard/project/dopt_b1_9b/pool_rs1\n", "POOL_DREL=orchard/project/dopt_b1_9b/pool_imp1b\n")
assert "rs1k3_prep" not in b and "K3" not in b and "t4d1p" not in b, [l for l in b.splitlines() if "K3" in l or "t4d1p" in l]
left = [l for l in b.splitlines() if "rs1k3" in l]
assert len(left) == 3 and all("98f" in l or "98g" in l for l in left), left
write("98h_imp1_9b.sh", head + b)

# ------------------------------------------------------------------ 98i (evaluation stage)
s = rd(W + "/dopt_sft/stages/98g_evalrs1k3_9b.sh")
k = s.index("set -uo pipefail\n")
b = s[k:]
head = '''#!/bin/bash
# 98i_evalimp1_9b: the one held-out evaluation of path stage 5 (imp1, 98h_imp1_9b; coordinator 12-16 00:30 and
# 01:40): the checkpoint the run stops at, held-out T1pub (4 x 3), T2pub (10 x 3), T3 (10 x 3), T4 v4.2 (10 x 3),
# seeds 0-2, B 40, by dopt_b1_9b/imp1_prep/eval_imp1.sh, output dopt_b1_9b/imp1_eval, every family with harness_rs1
# as stages 98d / 98e (no hand-off, owner 12-16 05:40; no local search in the evaluation).
# The stage's reading: T1pub raw S_40, (b) against the actual start with (a) beside it, paired per circuit and seed, se
# over circuits and over seeds (imp1_eval/tables/pair3_imp1_vs_<start>_T1pub). T2pub / T3 / T4 raw as before.
# Raw tables (imp1_prep/readouts_imp1.sh): each family paired with the stage's actual start's stored episodes, named
# in imp1/START_USED.env (rs1k3's T1pub / T4 / T3 from stage 98g; on the fallback t4d1p's from stages 98e / 98d;
# T2pub: stage 98e's t4d1p T2pub episodes, the comparator named in the table when that is not the start), and with
# cs3's; every pair3 table prints total, (a) and (b). T4 also by the v4.2 scorer (stage 98d's form).
# = stage 98g_evalrs1k3_9b.sh with these names (up_p6/gen_p6.py); file list imp1_prep/MD5SUMS_evali5.
# Stop: touch dopt_b1_9b/imp1_eval/STOP (measurement stopped, per-decision checkpoints kept, exit 0).
# Exit codes: 0 measured (+ tables), or STOP; 2 files changed (MD5SUMS_evali5) / usr1_boundary.sh missing; 3 imp1
# not stopped (imp1/DONE missing) / GPUs not free; 75 chain USR1 (resumable); other = eval_imp1.sh's rc.
'''
b = rep(b, "EVD=$R9/rs1k3_eval; K3=$R9/rs1k3_prep;", "EVD=$R9/imp1_eval; I5=$R9/imp1_prep;")
b = rep(b, "ME=98g_evalrs1k3_9b\n", "ME=98i_evalimp1_9b\n")
b = rep(b, "(cd $K3 && md5sum -c --quiet MD5SUMS_evalk3) || { log \"ABORT: MD5SUMS_evalk3 check failed\"; exit 2; }\n",
        "(cd $I5 && md5sum -c --quiet MD5SUMS_evali5) || { log \"ABORT: MD5SUMS_evali5 check failed\"; exit 2; }\n")
b = rep(b, '[ -e $R9/rs1k3/DONE ] || { log "ABORT: $R9/rs1k3/DONE missing; stage 98f has not stopped"; exit 3; }\n',
        '[ -e $R9/imp1/DONE ] || { log "ABORT: $R9/imp1/DONE missing; stage 98h has not stopped"; exit 3; }\n')
b = rep(b, "setsid bash $K3/eval_rs1k3.sh &\n", "setsid bash $I5/eval_imp1.sh &\n")
b = b.replace("rs1k3_eval/STOP", "imp1_eval/STOP").replace("eval_rs1k3.sh", "eval_imp1.sh")
assert "rs1k3" not in b and "K3" not in b, [l for l in b.splitlines() if "rs1k3" in l or "K3" in l]
write("98i_evalimp1_9b.sh", head + b)

# ------------------------------------------------------------------ eval_imp1.sh
s = rd(R9 + "/rs1k3_prep/eval_rs1k3.sh")
k = s.index("set -uo pipefail\n")
b = s[k:]
head = '''#!/bin/bash
# eval_imp1.sh: the measurement of stage 98i_evalimp1_9b = rs1k3_prep/eval_rs1k3.sh (stage 98g's, itself stage 98b's
# rs1_prep/eval_rs1k2.sh, whose header describes the steps; built by up_p6/gen_p6.py) for imp1, path stage 5: run dir
# dopt_b1_9b/imp1, output dopt_b1_9b/imp1_eval, arm imp1_qwen35_9b_g<N>, merged on the run's start (START_MODEL of
# imp1/START_USED.env). One measurement of T1pub, T4, T3, T2pub with rs1_prep/measure_orch_rs1.sh (harness_rs1, as
# stages 98d / 98e), episodes in imp1_eval/meas; T2pub's held-out file is lab27/step5/data/T2pub_v1_heldout_lab.jsonl.
# References: the run's actual start (REF_NAME, START_REF_<F> of the start file: its stored held-out episodes; T2pub:
# START_REF_T2pub / T2PUB_REF_NAME; a family without a line is measured on the start model here with harness_rs1,
# imp1_eval/meas_start) and cs3's stored episodes.
# Tables: imp1_prep/readouts_imp1.sh (raw S_40: total, (a), (b), every family, both references); T4 also in the
# stage-98d form (t4d1_prep/score_t4d1.sh, the v4.2 scorer, shared directory dopt_b1_9b/t4d1_score, scorer arm
# imp1g<N>, with start_rule_t4d1.py's target line). The stage's reading: pair3_imp1_vs_<start>_T1pub ((b), (a) beside).
# A failure of the scorer is a log line, not a stage failure; a rerun of the stage's files on the stored episodes writes
# the tables.
# Drive: orchard/project/dopt_b1_9b/imp1_eval. TERM (the stage on chain USR1 or STOP): client and servers stopped, rc 75.
'''
b = rep(b, "RUN=$R9/rs1k3; EVD=${RS1K3_EVAL:-$R9/rs1k3_eval}; K3=$R9/rs1k3_prep\n",
        "RUN=$R9/@@RUN@@; EVD=${IMP1_EVAL:-$R9/@@RUN@@_eval}; I5=$R9/@@RUN@@_prep\n"
        "T2PF=$R9/lab27/step5/data/T2pub_v1_heldout_lab.jsonl; T4P=$R9/t4d1_prep\n")
b = rep(b, 'FAMS=${FAMS:-"T1pub T4 T3"}\n', 'FAMS=${FAMS:-"T1pub T4 T3 T2pub"}\n')
b = rep(b, '"rs1k3 step $N (repair RL, second pass, from $START_NAME)"', '"rs1k3 step $N (path stage 5: circuits after feasibility, from $START_NAME)"')
b = rep(b, '(cd $P/heldout && md5sum -c --quiet $P/HELDOUT.md5) || { log "ABORT: $P/heldout fails $P/HELDOUT.md5"; exit 5; }\n',
        '(cd $P/heldout && md5sum -c --quiet $P/HELDOUT.md5) || { log "ABORT: $P/heldout fails $P/HELDOUT.md5"; exit 5; }\n'
        '[ "$(md5sum < $T2PF | cut -d\' \' -f1)" = d74694f2d9a4860b7d93d4d8d2d93956 ] || { log "ABORT: $T2PF changed"; exit 5; }\n')
b = rep(b, "unset START_MODEL START_ADAPTER START_ADAPTER_SHA1 START_NAME REF_NAME START_REF_T1pub START_REF_T4 START_REF_T3\n",
        "unset START_MODEL START_ADAPTER START_ADAPTER_SHA1 START_NAME REF_NAME START_REF_T1pub START_REF_T4 START_REF_T3 START_REF_T2pub T2PUB_REF_NAME\n")
b = rep(b, "    PF_T1pub=$P/heldout/T1pub.jsonl PF_T4=$P/heldout/T4.jsonl PF_T3=$P/heldout/T3.jsonl \\\n",
        "    PF_T1pub=$P/heldout/T1pub.jsonl PF_T4=$P/heldout/T4.jsonl PF_T3=$P/heldout/T3.jsonl PF_T2pub=$T2PF \\\n")
i = b.index('N=$N ARM=$ARM SARM=$SARM FAMS="$FAMS" bash $K3/readouts_rs1k3.sh')
j = b.index("~/bin/gbk.sh $EVD orchard/project/dopt_b1_9b/rs1k3_eval keep >> $EVD/logs/backup.log 2>&1 && log \"tables backed up\"")
new = r'''N=$N ARM=$ARM SARM=$SARM FAMS="$FAMS" bash $I5/readouts_rs1k3.sh > $EVD/logs/readouts_rs1k3.log 2>&1
log "readouts_rs1k3.sh rc=$? ($(grep -c '^TABLE' $EVD/logs/readouts_rs1k3.log) tables in $EVD/tables; $(grep -E 'not written|skipped' $EVD/logs/readouts_rs1k3.log | tr '\n' ' ' | cut -c1-400))"
# T4 in the stage-98d form: the v4.2 scorer on the stage's 30 episodes, paired with cs3's and with the start's
X=$MS/runs/sft/episodes_T4/$ARM; SA=rs1k3g$N; CS3_T4=$P/start_ref/cs3/T4
X2=${START_REF_T4:-$MSS/runs/sft/episodes_T4/$SARM}
t4score() {   # REFARM REFGLOB: scores the reference when it has no score file, then the stage's arm against it
  local ref=$1 rg=$2 L=$SCD/t4rev/finn/t4d1
  if [ ! -s $L/score_$ref.json ]; then
    run_bg $EVD/logs/score_$ref.log bash $T4P/score_t4d1.sh $ref "$rg" || { log "T4 scorer: $ref not scored ($(tail -1 $EVD/logs/score_$ref.log | cut -c1-300)); no v4.2 table against it"; return 1; }
  fi
  run_bg $EVD/logs/score_rs1k3_vs_$ref.log bash $T4P/score_t4d1.sh $SA "$X/*.jsonl" $ref || { log "T4 scorer: $SA against $ref failed ($(tail -1 $EVD/logs/score_rs1k3_vs_$ref.log | cut -c1-300))"; return 1; }
  cp $SCD/tables/score_${SA}_vs_$ref.md $L/score_$ref.json $L/score_$SA.json $L/pair_${SA}_$ref.json $EVD/tables/ \
    && python3 $T4P/start_rule_t4d1.py $L $SA $ref > $EVD/tables/target_${SA}_vs_$ref.json 2> $EVD/logs/target_$ref.err \
    && log "TABLE $EVD/tables/score_${SA}_vs_$ref.md; target line: $(cut -c1-400 $EVD/tables/target_${SA}_vs_$ref.json)" \
    || log "T4 scorer: tables of $SA against $ref not copied"
}
case " $FAMS " in *" T4 "*)
  export SCD=$R9/t4d1_score; mkdir -p $EVD/tables
  if [ "$(ls $X/*.jsonl 2>/dev/null | wc -l)" -eq 30 ]; then
    t4score cs3 "$CS3_T4/*.jsonl"
    if [ "$REF_NAME" != cs3 ] && [ "$(ls $X2/*.jsonl 2>/dev/null | wc -l)" -eq 30 ]; then t4score $REF_NAME "$X2/*.jsonl"
    else log "T4 scorer: no v4.2 table against the start: '$REF_NAME' has no 30 held-out T4 episodes in '$X2'"; fi
  else log "T4 scorer: $X does not hold 30 episodes; no v4.2 table"; fi ;;
esac
# the stage's reading: T1pub raw S_40, pair3_imp1_vs_<start>_T1pub ((b) against the actual start, (a) beside it)
log "stage reading: $EVD/tables/pair3_rs1k3_vs_${REF_NAME}_T1pub.md"
'''
b = b[:i] + new + b[j:]
b = b.replace("rs1k3", "imp1").replace("$K3", "$I5").replace("@@RUN@@", "imp1")
assert "K3" not in b and "REF_cs3" not in b and "second pass" not in b and "handoff" not in b.lower()
write("eval_imp1.sh", head + b)

