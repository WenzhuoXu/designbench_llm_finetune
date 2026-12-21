"""Builds cbr1_prep/eval_cbr1.sh, readouts_cbr1.sh, 98s_evalcbr1_9b.sh and REFS_cbr1.env from stage 98q's files (fcr1_prep/
eval_fcr1.sh, readouts_fcr1.sh, 98q_evalfcr1_9b.sh; read, never changed): the 98q form (40 counted calls, 3 seeds,
T1pub / T4 / T3 / T2pub, harness_rs1), names fcr1 -> cbr1, 98q -> 98s, 98p -> 98r; references the run's start fcr1g17
(stage 98q's stored episodes), pkb1g18 (stage 98k's) and cs3; the stage's own target T3 (b) raw S_40 against fcr1g17
(coordinator 12-21). Usage: python make_eval_cbr1.py SRC_DIR OUT_DIR"""
import os
import sys

src, out = sys.argv[1], sys.argv[2]
R9 = "/project/community/wxu2/dopt_b1_9b"
EP = "meas/runs/sft/episodes_{F}"


def rd(n):
    return open(os.path.join(src, n), encoding="utf-8").read().replace("\r", "")


def sub(t):
    t = t.replace("fcr1_prep", "cbr1_prep").replace("FCR1_EVAL", "CBR1_EVAL").replace("fcr1", "cbr1")
    return t.replace("98q_evalcbr1_9b", "98s_evalcbr1_9b").replace("98q", "98s").replace("98p", "98r")


def rep(t, a, b):
    assert t.count(a) == 1, (a[:90], t.count(a))
    return t.replace(a, b)


e = sub(rd("eval_fcr1.sh"))
e = rep(e, "# eval_cbr1.sh (built by cbr1_prep/make_eval_cbr1.py from exr1_prep/eval_exr1.sh, coordinator 12-20 09:20, STAGE9_GEMINI.md\n",
        "# eval_cbr1.sh (built by cbr1_prep/make_eval_cbr1.py from fcr1_prep/eval_fcr1.sh, coordinator 12-21, STAGE10_GEMINI.md\n"
        "# section 3.6: references fcr1g17 (the run's start, stage 98q's episodes), pkb1g18 (stage 98k's) and cs3; start weights\n"
        "# merged_fcr1g17 on project storage. fcr1's header, names written cbr1:)\n"
        "# eval_fcr1.sh (built by fcr1_prep/make_eval_fcr1.py from exr1_prep/eval_exr1.sh, coordinator 12-20 09:20, STAGE9_GEMINI.md\n")
e = rep(e, "Primary reading: T3 raw (b) S_40 against pkb1g18.", "Primary reading (cbr1): T3 raw (b) S_40 against fcr1g17.")
e = rep(e, "source $I5/REFS_cbr1.env      # cbr1: the stored references (pkb1g18, pkb1g18); START_ADAPTER unset",
        "source $I5/REFS_cbr1.env      # cbr1: the stored references (fcr1g17 = the start, pkb1g18); START_ADAPTER unset")
e = rep(e, "# the stage's reading (STAGE9_GEMINI.md 5): the primary target of cbr1/VARIANT.yaml (T3 (b) raw S_40) against the start, with se over",
        "# the stage's reading (STAGE10_GEMINI.md 3.6): the primary target of cbr1/VARIANT.yaml (T3 (b) raw S_40) against the start, with se over")
e = rep(e, """# the stage's reading (STAGE7_GEMINI.md 2.6): T1pub raw (b) against pkb1g18 with se over circuits and seeds, (a) per
# circuit; T4 stage reading, T3 and T2pub beside it; the same tables against pkb1g18 and cs3
log "stage reading: T1pub raw (b), $EVD/tables/pair3_cbr1_vs_${REF_NAME}_T1pub.md ((a) per circuit in it); beside it""",
        """# the stage's reading (STAGE10_GEMINI.md 3.6): T3 raw (b) S_40 against fcr1g17 with se over problems and seeds; every
# family beside it against fcr1g17, pkb1g18 and cs3 (T1pub (a) per circuit in its tables)
log "stage reading: T3 raw (b), $EVD/tables/pair3_cbr1_vs_${REF_NAME}_T3.md; beside it pair3_cbr1_vs_${REF_NAME}_T1pub ((a) per circuit),""")
r = sub(rd("readouts_fcr1.sh"))
s = sub(rd("98q_evalfcr1_9b.sh"))
s = rep(s, "# 98s_evalcbr1_9b: held-out measurement of path stage 9 (cbr1; coordinator 12-20 09:20, STAGE9_GEMINI.md section 5),\n",
        "# 98s_evalcbr1_9b: held-out measurement of path stage 10 (cbr1; coordinator 12-21, STAGE10_GEMINI.md section 3.6),\n"
        "# built from 98q_evalfcr1_9b by cbr1_prep/make_eval_cbr1.py (names fcr1 -> cbr1, 98q -> 98s, 98p -> 98r); own target\n"
        "# T3 (b) raw S_40 against fcr1g17 (the run's start), every family beside it against fcr1g17, pkb1g18 and cs3. (98q's:)\n"
        "# 98q_evalfcr1_9b: held-out measurement of path stage 9 (fcr1; coordinator 12-20 09:20, STAGE9_GEMINI.md section 5),\n")
refs = ["# cbr1 (stage 98s): stored held-out references. Primary = the run's start (fcr1g17, stage 98q's episodes); pkb1g18",
        "# (stage 98k's episodes, the third reference of readouts_cbr1.sh) and cs3 beside it",
        "unset START_ADAPTER START_ADAPTER_SHA1", "REF_NAME=fcr1g17"]
for F in ("T1pub", "T4", "T3", "T2pub"):
    refs.append(f"START_REF_{F}={R9}/fcr1_eval/" + EP.format(F=F) + "/fcr1_qwen35_9b_g17")
for F in ("T1pub", "T4", "T3", "T2pub"):
    refs.append(f"PKB1_REF_{F}={R9}/pkb1_eval/" + EP.format(F=F) + "/pkb1_qwen35_9b_g18")
refs.append("T2PUB_REF_NAME=fcr1g17")
files = {"eval_cbr1.sh": e, "readouts_cbr1.sh": r, "98s_evalcbr1_9b.sh": s, "REFS_cbr1.env": "\n".join(refs) + "\n"}
for n, t in files.items():
    open(os.path.join(out, n), "w", encoding="utf-8", newline="\n").write(t)
    left = [l for l in t.splitlines() if "fcr1" in l]
    print(n, "lines naming fcr1:", len(left))
