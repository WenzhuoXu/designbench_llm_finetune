"""Path of 12-14 23:55: the chain stage of lab27 step 8 from the installed stage 94 by exact replacements, and
eval_rs1k2.sh with its further references read from files. Written to rs1_prep/up_s8/out; install_s8.sh installs."""
import os
W = "/project/community/wxu2"; R9 = W + "/dopt_b1_9b"; P = R9 + "/rs1_prep"; ST = W + "/dopt_sft/stages"
HERE = P + "/up_s8"; OUT = HERE + "/out"
assert not os.path.exists(OUT), OUT + " exists"
os.makedirs(OUT)
NAME = "98_0_lab27s8_train_9b"


def rd(p):
    s = open(p, newline="").read()
    assert "\r" not in s, p
    return s


def rep(s, a, b, n=1):
    assert (s.count(a) >= 1) if n is None else (s.count(a) == n), (a, s.count(a), n)
    return s.replace(a, b)


def wr(name, s):
    assert "\r" not in s
    open(OUT + "/" + name, "w", newline="").write(s)
    print("wrote", name, len(s))


# ---- the chain stage = stage 94's wrapper on step 8's directory and script
s = rd(ST + "/94_lab27s7_train_9b.sh")
head_end = s.index("set -uo pipefail")
code = s[head_end:]
code = rep(code, "94_lab27s7_train_9b", NAME, None)
code = rep(code, "S7=$W/dopt_b1_9b/lab27/step7;", "S8=$W/dopt_b1_9b/lab27/step8;")
code = rep(code, "$S7", "$S8", None)
code = rep(code, "MD5SUMS_s7", "MD5SUMS_s8", None)
code = rep(code, "lab27s7_train.sh", "lab27s8_train.sh", None)
code = rep(code, "lab27/step7/STOP", "lab27/step8/STOP", None)
code = rep(code, "/tmp/94_lab27s7_start_", "/tmp/98_0_lab27s8_start_")
assert "s7" not in code and "S7" not in code and "step7" not in code and "94_" not in code, code
head = ("#!/bin/bash\n"
        "# Chain stage (dopt_sft/chain_v3.sh): lab27 step 8 training on the four H100 (training path of 12-14 23:55: cs3 -> lab27\n"
        "# step 8 (SFT) -> rs1k (RL, start = step 8) -> t4d1). Stage 94's wrapper with the step-8 paths. Runs\n"
        "# dopt_b1_9b/lab27/step8/lab27s8_train.sh: step 7's training step on the 11,416 step-8 rows (sha1 9b928884, built at\n"
        "# install; no collection wait, no scoring, no row build, no held-out measurement), init cs3's adapter from step 0, 714\n"
        "# steps of 16; a checkpoint every 10 steps, resumed from the newest COMPLETE one; every 50th to Drive. At its end: the\n"
        "# final adapter and reports to Drive (lab27/step8/orchard_keep), the stored merged directory dopt_b1_9b/merged_lab27s8\n"
        "# (MERGE.json, SHA1SUMS), and last rs1_prep/START_rs1k2.env, the file stage 98a waits for.\n"
        "# Name: 98_0 sorts before 98a in the C locale and in a dictionary-order locale alike, so it is the first stage without\n"
        "# a marker once stage 98 has ended.\n"
        "# Stop: touch lab27/step8/STOP; within 30 s the running step is stopped (TERM; checkpoints kept) and the stage exits 0.\n"
        "# Exit codes: 0 done (start file written), or STOP; 2 files changed (MD5SUMS_s2 / MD5SUMS_s8 / rows sha1); 3 GPUs not\n"
        "# free after 10 min; 75 chain USR1 (resumable); other = lab27s8_train.sh's rc (4 init adapter, 5 merge or start file,\n"
        "# 24 training).\n")
wr(NAME + ".sh", head + code)

# ---- eval_rs1k2.sh: the further references are files (REF_PARENT_rs1k2.env, REF2_rs1k2.env), each read when it exists
e = rd(P + "/eval_rs1k2.sh")
old_head = e[e.index("# eval_rs1k2.sh = eval_rs1k.sh (header below)"):e.index("# eval_rs1k2.sh = eval_rs1.sh (header below)")]
assert old_head.count("\n") == 5, old_head
e = rep(e, old_head,
        "# eval_rs1k2.sh = eval_rs1k.sh (header below) for rs1k2: run dir dopt_b1_9b/rs1k2, output dopt_b1_9b/rs1k2_eval, arm\n"
        "# rs1k2_qwen35_9b_g<N>, merged on the run's start (START_MODEL of rs1k2/START_USED.env; path of 12-14 23:55: lab27 step 8,\n"
        "# merged_lab27s8). Main tables: against the stored reference episodes named in the start file (REF_NAME cs3, tables\n"
        "# pair3_rs1k2_vs_cs3_<F>). Further references, one file each, read when the file exists at the readout (written\n"
        "# before stage 98b runs; not in MD5SUMS_evalk2): rs1_prep/REF_PARENT_rs1k2.env = the held-out episodes of the run's\n"
        "# start (lab27 step 8, measured on drc; tables pair3_rs1k2_vs_lab27s8_<F>) and rs1_prep/REF2_rs1k2.env = t4d1c step\n"
        "# 38's T4 episodes (secondary table pair3_rs1k2_vs_t4d1cg38_T4). A reference file carries REF_NAME, START_REF_<F>\n"
        "# and REF_FAMS (the families it has; default T4).\n")
a = e.index("if [ -s $P/REF2_rs1k2.env ]; then")
b = e.index("fi\n", a) + 3
assert e[a:b].count("\n") == 4 and "readouts_rs1k2_ref2.log" in e[a:b], e[a:b]
e = e[:a] + (
    'for RF in $P/REF_PARENT_rs1k2.env $P/REF2_rs1k2.env; do   # further references, one file each\n'
    '  [ -s $RF ] || continue\n'
    '  RT=$(basename $RF .env); RFAMS=$(unset REF_FAMS; source $RF; echo "${REF_FAMS:-T4}")\n'
    '  N=$N ARM=$ARM SARM=$SARM FAMS="$RFAMS" START_ENV=$RF bash $P/readouts_rs1k2.sh > $EVD/logs/readouts_rs1k2_$RT.log 2>&1\n'
    '  log "readouts_rs1k2.sh ($RT, families $RFAMS) rc=$? ($(grep -E "TABLE" $EVD/logs/readouts_rs1k2_$RT.log | tail -4 | tr "\\n" " " | cut -c1-400))"\n'
    'done\n') + e[b:]
assert "ref2.log" not in e and e.count("REF_PARENT_rs1k2.env") == 2
wr("eval_rs1k2.sh", e)
for f in ("lab27s8_train.sh", "s8_ckpt_backup_loop.sh", "START_rs1k2.env.lab27s8", "REF_PARENT_rs1k2.env.lab27s8", "REF2_rs1k2.env"):
    wr(f, rd(HERE + "/" + f))
print("built in", OUT)
