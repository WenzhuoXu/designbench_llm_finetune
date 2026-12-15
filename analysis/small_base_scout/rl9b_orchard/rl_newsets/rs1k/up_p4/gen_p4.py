"""Path end-of-line reading (coordinator 12-15 18:30): builds stage 98e_evalpath_9b.sh from the installed stage
98b_evalrs1k2_9b.sh and t4d1p_prep/eval_path.sh from the installed rs1_prep/eval_rs1k2.sh, by asserted replacements,
into ./out. Nothing installed is written here (install_p4.sh installs)."""
import os
import re
import sys

W = "/project/community/wxu2"
R9 = W + "/dopt_b1_9b"
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
os.makedirs(OUT, exist_ok=True)


def rep(s, a, b, n=1):
    assert s.count(a) == n, (a[:70], s.count(a), n)
    return s.replace(a, b)


def cut(s, start, end, ph, include_end=False):
    """Replace the text from marker `start` up to (not including, unless include_end) marker `end` by ph."""
    i = s.index(start)
    assert s.count(start) == 1, start[:60]
    j = s.index(end, i + len(start))
    if include_end:
        j += len(end)
    return s[:i] + ph + s[j:]


# ------------------------------------------------------------------ eval_path.sh
src = open(R9 + "/rs1_prep/eval_rs1k2.sh").read()
assert "\r" not in src
k = src.index("set -uo pipefail\n")
body = src[k:]

HEAD = r"""#!/bin/bash
# eval_path.sh: the path's end-of-line reading (coordinator 12-15 18:30), run by the chain stage 98e_evalpath_9b.sh on
# the chain job's 4 H100s after t4d1p/DONE. The path is cs3 -> lab27 step 8 (SFT) -> rs1k2 (RL) -> t4d1p (RL on T4);
# this reads its last checkpoint on the held-out families stage 3 did not train on: T1pub (4 circuits), T3 (10
# problems), T2pub (10 problems), seeds 0-2, B 40. T4 is stage 98d's and is not measured here.
# = rs1_prep/eval_rs1k2.sh (stage 98b's measurement; built from it by up_p4/gen_p4.py) with: run dir dopt_b1_9b/t4d1p,
# output dopt_b1_9b/path_eval, arm t4d1p_qwen35_9b_g<N> (stage 98d's arm name), families T1pub T3 T2pub (PF_T2pub =
# lab27/step5/data/T2pub_v1_heldout_lab.jsonl, md5 d74694f2, the file lab27 step 5 and cs3 were measured on; harness_rs1
# carries the T2pub family, env.py equal to harness_r5's, XFOIL of dopt/solvers), and:
#   1. the t4d1p adapter of the last checkpoint converted and merged on the run's start (START_MODEL of
#      t4d1p/START_USED.env) into the node's /tmp, 4 TP1 vLLM servers, rs1_prep/measure_orch_rs1.sh with cs3's
#      settings (format v2, B 40, think force-closed at 8,000, answer cap 1,024, model-card sampling, solver check,
#      verify), CONC 30 per family, per-decision checkpoints (a rerun resumes);
#   2. T2pub has stored episodes of cs3 only (lab27/step5/cs3_ref/T2pub). The other two references of the reading
#      are measured here on T2pub the same way, from their merged weights on disk: rs1k2 step 17 (merged_rs1k2g17,
#      t4d1p's start; path_eval/meas_ref_rs1k2g17) and lab27 step 8 (merged_lab27s8; path_eval/meas_ref_lab27s8).
#      touch path_eval/SKIP_T2PUB_REFS leaves out the ones not yet started; a failed one is logged and the stage goes
#      on to the readouts;
#   3. t4d1p_prep/readouts_path.sh: tables against cs3, lab27 step 8 and rs1k2 step 17 (total, (a), (b), standard
#      errors, feasible counts, think-budget rate) into path_eval/tables; episodes and tables to Drive
#      (orchard/project/dopt_b1_9b/path_eval).
# TERM (the stage on chain USR1 or STOP): client and servers stopped, rc 75.
"""

body = rep(body, "RUN=$R9/rs1k2; EVD=${RS1K2_EVAL:-$R9/rs1k2_eval}",
           "RUN=$R9/t4d1p; EVD=${PATH_EVAL:-$R9/path_eval}; TP=$R9/t4d1p_prep; T2PF=$R9/lab27/step5/data/T2pub_v1_heldout_lab.jsonl")
body = rep(body, 'FAMS=${FAMS:-"T1pub T4 T3"}', 'FAMS=${FAMS:-"T1pub T3 T2pub"}; REFS=${REFS-"@@R@@"}')
body = rep(body, "export ORCH_TMP=/tmp/rs1k2_eval_${SLURM_JOB_ID:-$$}", "export ORCH_TMP=/tmp/path_eval_${SLURM_JOB_ID:-$$}")
body = rep(body, "MS=$EVD/meas; MSS=$EVD/meas_start\n", "MS=$EVD/meas\n")
body = rep(body, "[rs1k2 eval]", "[path eval]")
a = '(cd $P/heldout && md5sum -c --quiet $P/HELDOUT.md5) || { log "ABORT: $P/heldout fails $P/HELDOUT.md5"; exit 5; }\n'
body = rep(body, a, a + '[ "$(md5sum < $T2PF | cut -d\' \' -f1)" = d74694f2d9a4860b7d93d4d8d2d93956 ] || { log "ABORT: $T2PF changed"; exit 5; }\n')
body = rep(body, "ARM=rs1k2_qwen35_9b_g$N; SARM=rs1k2start_qwen35_9b\n", "ARM=t4d1p_qwen35_9b_g$N\n")
body = rep(body, "  N=rs1k2 M=$m MERGED=$model", "  N=t4d1p M=$m MERGED=$model")
body = rep(body, "PF_T1pub=$P/heldout/T1pub.jsonl PF_T4=$P/heldout/T4.jsonl PF_T3=$P/heldout/T3.jsonl",
           "PF_T1pub=$P/heldout/T1pub.jsonl PF_T3=$P/heldout/T3.jsonl PF_T2pub=$T2PF")
body = rep(body, 'if [ ! -e $MS/EVAL_DONE ] || { [ -n "$SFAMS" ] && [ ! -e $MSS/EVAL_DONE ]; }; then',
           "if [ ! -e $MS/EVAL_DONE ]; then")
body = rep(body, '"rs1k2 step $N (RL stage 1 on T1pub, T4 v4.2, T3 from $START_NAME)"',
           '"t4d1p step $N (path stage 3: RL on T4 from $START_NAME)"')
body = cut(body, "# families whose start-model episodes are measured here (no stored ones)\n", "\nrun_bg() {", "@@I@@")
body = cut(body, 'if [ -n "$SFAMS" ] && [ ! -e $MSS/EVAL_DONE ]; then\n', "trap 'rm -rf $ORCH_TMP' EXIT\n~/bin/gbk.sh", "@@M@@")
i = body.index("~/bin/gbk.sh $EVD orchard/project/dopt_b1_9b/rs1k2_eval keep")
body = body[:i] + "@@N@@"
body = body.replace("rs1k2", "t4d1p")
assert "t4d1pg17" not in body
assert "SFAMS" not in body and "MSS" not in body and "SARM" not in body, "start-measurement leftovers"

BLOCK_I = r"""ref_model() { case $1 in rs1k2g17) echo $R9/merged_rs1k2g17;; lab27s8) echo $R9/merged_lab27s8;; esac; }
ref_arm() { case $1 in rs1k2g17) echo rs1k2_qwen35_9b_g17;; lab27s8) echo lab27s8_qwen35_9b;; esac; }
case " $FAMS " in *" T2pub "*) :;; *) REFS="";; esac
log "t4d1p step $N on start '$START_NAME' ($START_MODEL); families $FAMS; T2pub also measured on '${REFS:-none}' (no stored episodes of them)"
"""
BLOCK_M = r"""for RN in $REFS; do   # T2pub on the references that have no stored T2pub episodes
  MR=$EVD/meas_ref_$RN
  [ -e $MR/EVAL_DONE ] && continue
  [ -e $EVD/SKIP_T2PUB_REFS ] && { log "path_eval/SKIP_T2PUB_REFS: T2pub not measured on '$RN'"; continue; }
  RM=$(ref_model $RN)
  [ -n "$RM" ] && [ -s $RM/MERGE.json ] || { log "reference '$RN': merged weights '$RM' missing; T2pub not measured on it"; continue; }
  serve $RM ref_$RN
  measure $MR $RM "T2pub" $(ref_arm $RN) "$RN-merged" "the merged weights $RM" "$RN ($RM)" "$RN (reference of the path reading, T2pub)"; RC=$?
  stop_all
  [ $RC -eq 0 ] && touch $MR/EVAL_DONE || log "reference '$RN' on T2pub: measurement rc=$RC; no table against it on T2pub"
done
"""
BLOCK_N = r"""~/bin/gbk.sh $EVD orchard/project/dopt_b1_9b/path_eval keep >> $EVD/logs/backup.log 2>&1 && log "episodes backed up (orchard/project/dopt_b1_9b/path_eval)"
N=$N ARM=$ARM FAMS="$FAMS" bash $TP/readouts_path.sh > $EVD/logs/readouts_path.log 2>&1
log "readouts_path.sh rc=$? ($(grep -c '^TABLE' $EVD/logs/readouts_path.log) tables in $EVD/tables; $(grep -E 'not written|skipped' $EVD/logs/readouts_path.log | tr '\n' ' ' | cut -c1-400))"
~/bin/gbk.sh $EVD orchard/project/dopt_b1_9b/path_eval keep >> $EVD/logs/backup.log 2>&1 && log "tables backed up"
rm -rf $ORCH_TMP
exit 0
"""
for ph, blk in (("@@I@@", BLOCK_I), ("@@M@@", BLOCK_M), ("@@N@@", BLOCK_N), ("@@R@@", "rs1k2g17 lab27s8")):
    assert body.count(ph) == 1, ph
    body = body.replace(ph, blk)
open(os.path.join(OUT, "eval_path.sh"), "w", newline="\n").write(HEAD + body)

# ------------------------------------------------------------------ stage 98e
st = open(W + "/dopt_sft/stages/98b_evalrs1k2_9b.sh").read()
assert "\r" not in st
k = st.index("set -uo pipefail\n")
sb = st[k:]
SHEAD = r"""#!/bin/bash
# 98e_evalpath_9b: the path's end-of-line reading (coordinator 12-15 18:30), behind 98d. The checkpoint path stage 3
# (98c_t4d1p_9b) stopped at, on the held-out families stage 3 did not train on: T1pub (4 x 3), T3 (10 x 3), T2pub
# (10 x 3), 3 seeds, B 40, by dopt_b1_9b/t4d1p_prep/eval_path.sh (= stage 98b's eval_rs1k2.sh for this run and these
# families; T2pub also measured on rs1k2 step 17 and lab27 step 8, which have no stored T2pub episodes), tables paired
# with cs3, lab27 step 8 and rs1k2 step 17 by t4d1p_prep/readouts_path.sh into dopt_b1_9b/path_eval/tables; episodes
# and tables to Drive. T4 is stage 98d's. = stage 98b_evalrs1k2_9b.sh with these names (up_p4/gen_p4.py); file list
# t4d1p_prep/MD5SUMS_path.
# Stop: touch dopt_b1_9b/path_eval/STOP (measurement stopped, per-decision checkpoints kept, exit 0).
# Exit codes: 0 measured (+ tables), or STOP; 2 files changed (MD5SUMS_path) / usr1_boundary.sh missing; 3 t4d1p not
# stopped (t4d1p/DONE missing) / GPUs not free; 75 chain USR1 (resumable: the rerun resumes the measurement from its
# checkpoints); other = eval_path.sh's rc.
"""
sb = rep(sb, "EVD=$R9/rs1k2_eval;", "EVD=$R9/path_eval; TP=$R9/t4d1p_prep;")
sb = rep(sb, "ME=98b_evalrs1k2_9b", "ME=98e_evalpath_9b")
sb = rep(sb, '(cd $P && md5sum -c --quiet MD5SUMS_evalk2) || { log "ABORT: MD5SUMS_evalk2 check failed"; exit 2; }',
         '(cd $TP && md5sum -c --quiet MD5SUMS_path) || { log "ABORT: MD5SUMS_path check failed"; exit 2; }')
sb = rep(sb, '[ -e $R9/rs1k2/DONE ] || { log "ABORT: $R9/rs1k2/DONE missing; stage 98a has not stopped"; exit 3; }',
         '[ -e $R9/t4d1p/DONE ] || { log "ABORT: $R9/t4d1p/DONE missing; stage 98c has not stopped"; exit 3; }')
sb = rep(sb, "setsid bash $P/eval_rs1k2.sh &", "setsid bash $TP/eval_path.sh &")
sb = rep(sb, "eval_rs1k2.sh", "eval_path.sh", 2)
sb = rep(sb, "rs1k2_eval/STOP", "path_eval/STOP", 2)
assert "rs1k2" not in sb, [l for l in sb.splitlines() if "rs1k2" in l]
open(os.path.join(OUT, "98e_evalpath_9b.sh"), "w", newline="\n").write(SHEAD + sb)
print("built:", sorted(os.listdir(OUT)))
