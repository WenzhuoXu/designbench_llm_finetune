"""Builds txr1_prep/eval_txr1.sh, readouts_txr1.sh and the stage 98m_evaltxr1_9b.sh from stage 98k's three files (new files
only; the pkb1 ones are read, never changed)."""
import re
R9 = "/project/community/wxu2/dopt_b1_9b"
S = "/project/community/wxu2/dopt_sft/stages"


def sub(t):
    t = t.replace("pkb1_prep", "txr1_prep").replace("PKB1_EVAL", "TXR1_EVAL").replace("pkb1", "txr1")
    t = t.replace("98k_evalpkb1_9b", "98m_evaltxr1_9b").replace("98k", "98m").replace("98j", "98l")
    return t


def rep(t, a, b):
    assert t.count(a) == 1, (a, t.count(a))
    return t.replace(a, b)


# ── eval ──
e = sub(open(f"{R9}/pkb1_prep/eval_pkb1.sh").read())
e = rep(e, "# eval_txr1.sh: the measurement of stage 98m_evaltxr1_9b", "# eval_txr1.sh (built by txr1_prep/make_eval_txr1.py from pkb1_prep/eval_pkb1.sh, coordinator 12-17 23:00, STAGE7_GEMINI.md\n# 2.6): references pkb1g18 (stage 98k's episodes, txr1_prep/REFS_txr1.env), imp1g17 (stage 98i's) and cs3; the start weights\n# merged_pkb1g18 are on project storage (START_ADAPTER unset). Primary reading: T1pub raw (b) against pkb1g18.\n# the measurement of stage 98m_evaltxr1_9b")
e = rep(e, 'source $RUN/START_USED.env\n', 'source $RUN/START_USED.env\nsource $I5/REFS_txr1.env      # txr1: the stored references (pkb1g18, imp1g17); START_ADAPTER unset\n')
i0 = e.index("# the stage's reading by the variant")
i1 = e.index("~/bin/gbk.sh $EVD orchard/project/dopt_b1_9b/txr1_eval keep >> $EVD/logs/backup.log 2>&1 && log \"tables backed up\"")
e = e[:i0] + ('# the stage\'s reading (STAGE7_GEMINI.md 2.6): T1pub raw (b) against pkb1g18 with se over circuits and seeds, (a) per\n'
              '# circuit; T4 stage reading, T3 and T2pub beside it; the same tables against imp1g17 and cs3\n'
              'log "stage reading: T1pub raw (b), $EVD/tables/pair3_txr1_vs_${REF_NAME}_T1pub.md ((a) per circuit in it); beside it '
              'score_${SA}_vs_${REF_NAME} (T4), pair3_txr1_vs_${REF_NAME}_T3, pair3_txr1_vs_${REF_NAME}_T2pub; also *_vs_imp1g17_* and *_vs_cs3_*"\n') + e[i1:]
open(f"{R9}/txr1_prep/eval_txr1.sh", "w").write(e)

# ── readouts: a third reference, imp1g17 ──
r = sub(open(f"{R9}/pkb1_prep/readouts_pkb1.sh").read())
r = rep(r, "#   cs3         rs1_prep/start_ref/cs3/{T1pub,T4,T3}, lab27/step5/cs3_ref/T2pub\n",
        "#   cs3         rs1_prep/start_ref/cs3/{T1pub,T4,T3}, lab27/step5/cs3_ref/T2pub\n#   imp1g17     txr1: stage 98i's episodes (IMP1_REF_<F> of txr1_prep/REFS_txr1.env)\n")
r = rep(r, "source ${START_ENV:-$RUN/START_USED.env}\n", "source ${START_ENV:-$RUN/START_USED.env}\nsource $R9/txr1_prep/REFS_txr1.env\n")
r = rep(r, "  for k in 1 2; do\n    if [ $k = 1 ]; then REF=$SNAME; CR=$SDIR; NT=$NOTE; else REF=cs3; CR=$(cs3dir $F); NT=\"\"; fi\n",
        "  for k in 1 2 3; do\n    if [ $k = 1 ]; then REF=$SNAME; CR=$SDIR; NT=$NOTE; elif [ $k = 2 ]; then REF=cs3; CR=$(cs3dir $F); NT=\"\"\n"
        "    else v=\"IMP1_REF_$F\"; REF=imp1g17; CR=\"${!v:-}\"; NT=\"\"; fi\n")
open(f"{R9}/txr1_prep/readouts_txr1.sh", "w").write(r)

# ── stage ──
s = sub(open(f"{S}/98k_evalpkb1_9b.sh").read())
s = rep(s, "# 98m_evaltxr1_9b: held-out measurement of path stage 6 (txr1; coordinator 12-17 00:30, STAGE6_GEMINI.md section 2.5)",
        "# 98m_evaltxr1_9b: held-out measurement of path stage 7 (txr1; coordinator 12-17 23:00, STAGE7_GEMINI.md section 2.6),\n"
        "# built from 98k_evalpkb1_9b by txr1_prep/make_eval_txr1.py. References pkb1g18 (primary: T1pub raw (b)), imp1g17, cs3.\n"
        "# (98k's header, names written txr1:)")
open(f"{R9}/txr1_prep/98m_evaltxr1_9b.sh.staged", "w").write(s)
print("ok")
