"""Path stage 3 (coordinator 12-15 09:30): chain stages 98c (t4d1p = stage 96's method as a new run from the path's
start) and 98d (its held-out T4 measurement) and eval_t4d1p.sh, each from the installed t4d1c file by exact
replacements. Written to rs1_prep/up_p3/out; install_p3.sh installs."""
import os
W = "/project/community/wxu2"; R9 = W + "/dopt_b1_9b"; P = R9 + "/t4d1_prep"; ST = W + "/dopt_sft/stages"
HERE = R9 + "/rs1_prep/up_p3"; OUT = HERE + "/out"
assert not os.path.exists(OUT), OUT + " exists"
os.makedirs(OUT)


def rd(p):
    s = open(p, newline="").read()
    assert "\r" not in s, p
    return s


def rep(s, a, b, n=1):
    assert (s.count(a) >= 1) if n is None else (s.count(a) == n), (a, s.count(a), n)
    return s.replace(a, b)


def cut(s, a, b):
    """remove the text from the line starting with a through the first line equal to b after it"""
    i = s.index(a); j = s.index(b, i) + len(b)
    assert s.count(a) == 1
    return s[:i] + s[j:], s[i:j]


def wr(name, s):
    assert "\r" not in s
    open(OUT + "/" + name, "w", newline="").write(s)
    print("wrote", name, len(s))


# ---------------------------------------------------------------- stage 98c from stage 96
s = rd(ST + "/96_t4d1c2_9b.sh")
i = s.index("set -uo pipefail")
old_head, c = s[:i], s[i:]
c = rep(c, "P=$R9/t4d1_prep\n", "P=$R9/t4d1_prep\nPP=$R9/t4d1p_prep\n")
c = rep(c, "RUN=$R9/t4d1c\n", "RUN=$R9/t4d1p\n")
c = rep(c, "ME=96_t4d1c2_9b\n", "ME=98c_t4d1p_9b\n")
c = rep(c, "FROM=17; CM=$RUN/CONT_FROM   # the continuation's marker (written at its first start): the step it continues from\n"
           "[ -s $CM ] && [ -f $RUN/DONE ] && { log \"$RUN/DONE exists: nothing to do\"; exit 0; }\n",
        "[ -f $RUN/DONE ] && { log \"$RUN/DONE exists: nothing to do\"; exit 0; }\n")
c = rep(c, "[ -e $R9/rs1/DONE ] || { log \"ABORT: $R9/rs1/DONE missing; rs1 has not stopped\"; exit 3; }\n",
        "(cd $PP && md5sum -c --quiet MD5SUMS_stage_p) || { log \"ABORT: $PP fails MD5SUMS_stage_p\"; exit 4; }\n"
        "[ -e $R9/rs1k2/DONE ] || [ -e $CHAIN_DIR/stages/98a_rs1k2_9b.failed ] \\\n"
        "  || { log \"ABORT: stage 98a (rs1k2) has neither stopped ($R9/rs1k2/DONE) nor failed\"; exit 3; }\n")
# the finisher cache of the stopped T4 run (keyed by problem and design)
assert c.count("$R9/t4d1/") == 5, c.count("$R9/t4d1/")
c = c.replace("$R9/t4d1/", "$R9/t4d1c/")
# the start: decided by the stage from files
c = rep(c, "# first start: the start rule (CPU, this node) writes t4d1_prep/START.env\n"
           "ST=$P/START_cs3.env\n"
           "[ -s $ST ] || { log \"ABORT: $ST missing (the cs3 start file, written at install)\"; exit 3; }\n",
        "# first start: the path's start rule (CPU, this node; t4d1p_prep/decide_start_t4d1p.sh) writes $RUN/START.env\n"
        "ST=$RUN/START.env\n"
        "if [ ! -s $ST ]; then\n"
        "  log \"start rule: decide_start_t4d1p.sh (rs1k2's stop line, stage 98b's files; a checkpoint start is merged into $R9/merged_rs1k2g<N>)\"\n"
        "  setsid bash $PP/decide_start_t4d1p.sh $RUN > $RUN/logs/decide_start_${SLURM_JOB_ID:-x}.log 2>&1 &\n"
        "  DP=$!\n"
        "  while kill -0 $DP 2>/dev/null; do\n"
        "    if [ -e $CHAIN_DIR/USR1 ] && [ $CHAIN_DIR/USR1 -nt $START ]; then\n"
        "      log \"chain USR1 during the start rule: stopped (the rerun decides again)\"; kill -TERM -- -$DP 2>/dev/null; rm -f $START; exit 75\n"
        "    fi\n"
        "    sleep 10\n"
        "  done\n"
        "  wait $DP || { log \"ABORT: the start rule failed ($(tail -n 1 $RUN/logs/decide_start_${SLURM_JOB_ID:-x}.log | cut -c1-300))\"; exit 3; }\n"
        "fi\n"
        "[ -s $ST ] || { log \"ABORT: $ST missing after the start rule\"; exit 3; }\n"
        "log \"start file: $(grep -E '^START_(NAME|MODEL|RULE|REASON)=' $ST | tr '\\n' ' ' | cut -c1-700)\"\n")
# quotas: t4d1c's file (same pool; the file of record since the storage loss, rs1's log lines are gone)
c, q = cut(c, "if [ ! -s $Q ]; then\n", "fi\n")
assert "quotas_t4d1.py" in q and q.count("\n") == 4, q
c = rep(c, "Q=$RUN/QUOTAS.json\n",
        "Q=$RUN/QUOTAS.json\n"
        "if [ ! -s $Q ]; then   # t4d1c's quotas: the same pool, the counts of record (rs1's contrast lines went with the storage loss)\n"
        "  python3 -c \"import json,sys; q=json.load(open(sys.argv[1])); assert q['inputs']['pool_sha1'] == sys.argv[2], q['inputs']['pool_sha1']\" \\\n"
        "    $R9/t4d1c/QUOTAS.json $POOL_SHA1 > $RUN/logs/quotas.log 2>&1 && cp $R9/t4d1c/QUOTAS.json $Q.tmp && mv $Q.tmp $Q \\\n"
        "    || { log \"ABORT: $R9/t4d1c/QUOTAS.json missing or not of pool $POOL_SHA1 ($(tail -1 $RUN/logs/quotas.log | cut -c1-300))\"; exit 3; }\n"
        "fi\n")
# no continuation: a new run from step 0
c, k = cut(c, "if [ ! -s $CM ]; then   # first start of the continuation", "\nfi\n")
assert "CONT_FROM" not in c and "$CM" not in c and "$FROM" not in c and k.count("\n") == 9, k
assert "DOPT_B1_PR_WINDOW=12" in c and "t4d1c2" not in c and "96_" not in c
assert c.count("t4d1c") == 9, c.count("t4d1c")   # five fin_cache lines, four in the quotas block
head = """#!/bin/bash
# 98c_t4d1p_9b = path stage 3 (analysis/training_path_20261215/PATH.md; coordinator 12-15 09:30): t4d1 as a new run from
# the path's start, behind rs1k2 (98a) and its measurement (98b). Stage 96's method unchanged (header below): impl_t4d1,
# harness_rs1, kit, pool_t4d1, SPEC.env, KL 0.05 to the run's own merged start, fresh LoRA r64, the flat-progress rule
# with stage 96's window (DOPT_B1_PR_WINDOW=12: first decision at update 36), stop file t4d1p/STOP_REQUEST (the think
# line is applied through it, as for t4d1c). Differences from 96, nothing else:
#   run dir    dopt_b1_9b/t4d1p, a new run from update 0 (no continuation marker, no DONE rename)
#   start      decided by the stage from files at its first start: t4d1p_prep/decide_start_t4d1p.sh writes
#              t4d1p/START.env = the rs1k2 checkpoint its flat-progress rule stopped at, merged into
#              dopt_b1_9b/merged_rs1k2g<N> (MERGE.json, SHA1SUMS); or dopt_b1_9b/merged_lab27s8 when rs1k2 was ended
#              otherwise, stage 98b did not complete, T1pub (a) of rs1k2 - lab27 step 8 is below 0, or a held-out
#              think-budget rate of rs1k2 is above .15. Which start and why: the stage log, t4d1p/LOG.txt,
#              t4d1p/START_USED.env (START_RULE, START_REASON), t4d1p/START_RULE.json.
#   quotas     t4d1c/QUOTAS.json copied (same pool sha1; the counts of record)
#   fin_cache  seeded from t4d1c/fin_cache (finishes keyed by problem and design), as 91 seeded from t4d1
#   files      t4d1p_prep/MD5SUMS_stage_p checked at start
# Held-out: 98d_evalt4d1p_9b. Stop: the progress rule, or touch dopt_b1_9b/t4d1p/STOP_REQUEST.
# Boundary: chain USR1 -> exit 75 at any point (during the start rule too); the rerun resumes from the last checkpoint.
# Further exit codes: 3 stage 98a neither stopped nor failed, or the start rule failed (4 / 5 of decide_start_t4d1p.sh
# in its log); 4 MD5SUMS_stage_p.
"""
wr("98c_t4d1p_9b.sh", head + old_head[old_head.index("\n") + 1:] + c)

# ---------------------------------------------------------------- eval_t4d1p.sh from eval_t4d1c2.sh
e = rd(P + "/eval_t4d1c2.sh")
i = e.index("set -uo pipefail")
old_head, c = e[:i], e[i:]
c, k = cut(c, "FROM=$(tr -dc 0-9 < $RUN/CONT_FROM 2>/dev/null)\n", "(stage 92)\"; exit 3; }\n")
assert k.count("\n") == 5 and "REF2=t4d1cg18" in k, k
c = rep(c, "[ -s $RUN/START_USED.env ] || { log \"ABORT: $RUN/START_USED.env missing\"; exit 3; }\n",
        "[ -s $RUN/START_USED.env ] || { log \"ABORT: $RUN/START_USED.env missing\"; exit 3; }\n"
        "# the second table's reference = the run's actual start: its name and its stored held-out T4 episodes\n"
        "REF2=$(unset START_NAME; source $RUN/START_USED.env; echo \"${START_NAME:-start}\")\n"
        "X2=$(unset START_REF_T4; source $RUN/START_USED.env; echo \"${START_REF_T4:-}\")\n")
a = c.index("# the same table against t4d1c step $FROM")
b = c.index("~/bin/gbk.sh $EVD orchard/project/dopt_b1_9b/t4d1c2_eval keep >> $EVD/logs/backup.log 2>&1 && log \"tables backed up\"\n")
blk = c[a:b]
assert blk.count("\n") == 7 and blk.count("$REF2") + blk.count("${REF2}") >= 8, blk
blk = blk[blk.index("\n") + 1:]
c = (c[:a]
     + "# the same table against the run's actual start (START_USED.env: START_NAME, START_REF_T4)\n"
     + "if [ \"$REF2\" != cs3 ] && [ -n \"$X2\" ] && [ \"$(ls $X2/*.jsonl 2>/dev/null | wc -l)\" -eq 30 ]; then\n"
     + blk
     + "else\n"
     + "  log \"no table against the start: '$REF2' has no 30 stored held-out T4 episodes in '${X2:-START_REF_T4 unset}'\"\n"
     + "fi\n"
     + c[b:])
c = c.replace("t4d1c2_eval", "t4d1p_eval").replace("t4d1c2 eval", "t4d1p eval")
assert "t4d1c2" not in c
c = c.replace("t4d1c", "t4d1p")
assert "t4d1c" not in c and "CONT_FROM" not in c and "$FROM" not in c and "RUN=$R9/t4d1p;" in c and "P=$R9/t4d1_prep;" in c
head = """#!/bin/bash
# eval_t4d1p.sh = eval_t4d1c2.sh (header below) for path stage 3 (98c_t4d1p_9b): run dir dopt_b1_9b/t4d1p, its last
# checkpoint N, eval dir dopt_b1_9b/t4d1p_eval, arm t4d1p_qwen35_9b_g<N> (scorer arm t4d1pg<N>), merged on the run's
# start (t4d1p/START_USED.env). Two paired tables with the same three readings and the before / after-both-feasible
# split: against cs3's stored episodes, and against the run's actual start = START_NAME / START_REF_T4 of
# t4d1p/START_USED.env (rs1k2g<M>: stage 98b's 30 T4 episodes of rs1k2; lab27s8: step 8's 30 T4 episodes from drc,
# rs1_prep/start_ref/lab27s8/T4). Without the start's 30 episodes the second table is left out with a log line.
# Scorer, held-out file, measurement script and the cs3 side: unchanged (t4d1_prep, rs1_prep, dopt_b1_9b/t4d1_score).
"""
wr("eval_t4d1p.sh", head + old_head[old_head.index("\n") + 1:] + c)

# ---------------------------------------------------------------- stage 98d from stage 97
s = rd(ST + "/97_evalt4d1c2_9b.sh")
i = s.index("set -uo pipefail")
old_head, c = s[:i], s[i:]
c = rep(c, "P=$R9/t4d1_prep; EVD=$R9/t4d1c2_eval;", "P=$R9/t4d1p_prep; EVD=$R9/t4d1p_eval;")
c = rep(c, "ME=97_evalt4d1c2_9b\n", "ME=98d_evalt4d1p_9b\n")
c = rep(c, "MD5SUMS_stage_c2", "MD5SUMS_stage_p", 2)
c = rep(c, "[ -s $R9/t4d1c/CONT_FROM ] || { log \"ABORT: $R9/t4d1c/CONT_FROM missing; stage 96 has not started the continuation\"; exit 3; }\n", "")
c = rep(c, "[ -e $R9/t4d1c/DONE ] || { log \"ABORT: $R9/t4d1c/DONE missing; stage 96 has not stopped\"; exit 3; }\n",
        "[ -e $R9/t4d1p/DONE ] || { log \"ABORT: $R9/t4d1p/DONE missing; stage 98c has not stopped\"; exit 3; }\n")
c, k = cut(c, "FROM=$(tr -dc 0-9 < $R9/t4d1c/CONT_FROM);", "nothing to do\"; exit 0; }\n")
assert k.count("\n") == 2, k
c = rep(c, "t4d1c2_eval/STOP", "t4d1p_eval/STOP", 2)
c = rep(c, "eval_t4d1c2.sh", "eval_t4d1p.sh", 3)
assert "t4d1c" not in c and "FROM" not in c and "97_" not in c
head = """#!/bin/bash
# 98d_evalt4d1p_9b = stage 97 (header below) for path stage 3 (98c_t4d1p_9b): the checkpoint t4d1p stopped at, on
# held-out T4 (10 problems x 3 seeds), paired with cs3's stored episodes and with the stored episodes of the run's
# actual start (t4d1p/START_USED.env). Runs t4d1p_prep/eval_t4d1p.sh; tables in dopt_b1_9b/t4d1p_eval/tables; file list
# t4d1p_prep/MD5SUMS_stage_p. Stop: touch dopt_b1_9b/t4d1p_eval/STOP. Exit 3: t4d1p/DONE missing / GPUs not free.
"""
wr("98d_evalt4d1p_9b.sh", head + old_head[old_head.index("\n") + 1:] + c)
for f in ("decide_start_t4d1p.sh", "start_rule_t4d1p.py", "REF_PARENT_rs1k2.env"):
    wr(f, rd(HERE + "/" + f))
print("built in", OUT)
