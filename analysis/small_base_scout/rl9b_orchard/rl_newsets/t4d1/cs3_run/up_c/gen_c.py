"""t4d1c = t4d1 from cs3 (coordinator's decision 12-14 07:05): the second run's files, made from the installed t4d1
files by exact replacements (each asserted), written to up_c/out. Nothing installed here; install_c.sh does that."""
import os, sys
W = "/project/community/wxu2"; R9 = W + "/dopt_b1_9b"; P = R9 + "/t4d1_prep"; ST = W + "/dopt_sft/stages"
OUT = P + "/up_c/out"
os.makedirs(OUT, exist_ok=True)
def rd(p):
    s = open(p).read()
    assert "\r" not in s, p
    return s
def rep(s, a, b, n=1):
    assert (s.count(a) >= 1) if n is None else (s.count(a) == n), (a, s.count(a), n)
    return s.replace(a, b)
def wr(name, s):
    assert "\r" not in s
    open(os.path.join(OUT, name), "w", newline="\n").write(s)
    print("wrote", name, len(s))

# --- the start file (the lines write_start_t4d1.sh writes for cs3)
wr("START_cs3.env", "# t4d1c start = cs3 (merged_run3) + fresh LoRA (coordinator 12-14: t4d1 runs from cs3; no start rule)\n"
   "START_NAME=cs3\nSTART_MODEL=%s/merged_run3\n" % R9)

# --- stage 91 = stage 89 with its own run directory and the cs3 start file
s = rd(ST + "/89_t4d1_9b.sh")
s = rep(s, "#!/bin/bash\n", "#!/bin/bash\n"
        "# 91_t4d1c_9b = stage 89 (t4d1, header below) started from cs3 instead of rs1 step 8 (coordinator 12-14 07:05: rs1\n"
        "# step 8 reaches the think budget on .194 of held-out T4 decisions, cs3 .077; a start beyond the .15 stop line is not a\n"
        "# start). Differences from 89, nothing else: run dir dopt_b1_9b/t4d1c; start file t4d1_prep/START_cs3.env (written at\n"
        "# install: START_NAME=cs3, START_MODEL=merged_run3), so the start rule is not run; the stopped rs1-start run's\n"
        "# finisher cache (t4d1/fin_cache, keyed by problem and design) is copied into the new run directory at the first\n"
        "# start. Same impl_t4d1, harness_rs1, kit, pool_t4d1, SPEC.env, quota formulas and stop rule. Held-out: 92_evalt4d1c_9b.\n"
        "# Stop: the progress rule, or touch dopt_b1_9b/t4d1c/STOP_REQUEST.\n")
s = rep(s, "\nRUN=$R9/t4d1\n", "\nRUN=$R9/t4d1c\n")
s = rep(s, "\nME=89_t4d1_9b\n", "\nME=91_t4d1c_9b\n")
s = rep(s, "\nST=$P/START.env\n", "\nST=$P/START_cs3.env\n")
a = s.index("if [ ! -s $ST ]; then\n")
endm = '  log "$(tail -1 $RUN/logs/write_start_${SLURM_JOB_ID:-x}.log | cut -c1-600)"\nfi\n'
b = s.index(endm, a) + len(endm)
assert "write_start_t4d1.sh" in s[a:b] and s[a:b].count("\nfi\n") == 1, s[a:b]
s = s[:a] + '[ -s $ST ] || { log "ABORT: $ST missing (the cs3 start file, written at install)"; exit 3; }\n' + s[b:]
assert "write_start" not in s.split("set -uo pipefail", 1)[1]
s = rep(s, "mkdir -p $RUN/checks $RUN/logs $RUN/fin_cache\n",
        "mkdir -p $RUN\n"
        "if [ ! -d $RUN/fin_cache ] && [ -e $R9/t4d1/DONE ] && [ -d $R9/t4d1/fin_cache ]; then   # first start: the stopped run's finishes\n"
        "  rm -rf $RUN/fin_cache.tmp\n"
        "  cp -r $R9/t4d1/fin_cache $RUN/fin_cache.tmp && find $RUN/fin_cache.tmp \\( -name '*.lock' -o -name '*.tmp*' \\) -delete \\\n"
        "    && mv $RUN/fin_cache.tmp $RUN/fin_cache && log \"fin_cache: $(find $RUN/fin_cache -type f | wc -l) finishes copied from $R9/t4d1/fin_cache\" \\\n"
        "    || { rm -rf $RUN/fin_cache.tmp; log \"fin_cache: copy from $R9/t4d1/fin_cache failed; the run starts with an empty cache\"; }\n"
        "fi\n"
        "mkdir -p $RUN/checks $RUN/logs $RUN/fin_cache\n")
wr("91_t4d1c_9b.sh", s)

# --- the eval script: run dir, eval dir, arm names
s = rd(P + "/eval_t4d1.sh")
n0 = s.count("t4d1")
s = s.replace("t4d1", "t4d1c")
for a_, b_ in (("t4d1c_prep", "t4d1_prep"), ("score_t4d1c.sh", "score_t4d1.sh"), ("merge_start_t4d1c.sh", "merge_start_t4d1.sh"),
               ("start_rule_t4d1c.py", "start_rule_t4d1.py"), ("t4d1c_score", "t4d1_score"), ("finn/t4d1c", "finn/t4d1")):
    assert a_ in s, a_
    s = s.replace(a_, b_)
s = rep(s, "#!/bin/bash\n", "#!/bin/bash\n"
        "# eval_t4d1c.sh = eval_t4d1.sh (header below) for the cs3-start run: run dir dopt_b1_9b/t4d1c, tables in\n"
        "# dopt_b1_9b/t4d1c_eval, arm t4d1c_qwen35_9b_g<N> (scorer arm t4d1cg<N>). Paired with cs3's stored episodes, which is\n"
        "# both the run's start and the project's reference. Same scorer directory (dopt_b1_9b/t4d1_score).\n")
wr("eval_t4d1c.sh", s)

# --- stage 92 = stage 90 on the new run
s = rd(ST + "/90_evalt4d1_9b.sh")
s = rep(s, "eval_t4d1.sh", "eval_t4d1c.sh", None)
s = rep(s, "t4d1_eval", "t4d1c_eval", None)
s = rep(s, "$R9/t4d1/DONE", "$R9/t4d1c/DONE", None)
s = rep(s, "90_evalt4d1_9b", "92_evalt4d1c_9b", 1)
s = rep(s, "MD5SUMS_stage", "MD5SUMS_stage_c", None)
s = rep(s, "89_t4d1_9b", "91_t4d1c_9b", 1)
s = rep(s, "#!/bin/bash\n", "#!/bin/bash\n# 92_evalt4d1c_9b = stage 90 (header below) for the cs3-start run t4d1c (91_t4d1c_9b); file list MD5SUMS_stage_c.\n")
wr("92_evalt4d1c_9b.sh", s)
