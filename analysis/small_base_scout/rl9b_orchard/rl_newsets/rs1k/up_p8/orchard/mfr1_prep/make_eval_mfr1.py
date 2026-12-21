"""Builds mfr1_prep/eval_mfr1.sh, readouts_mfr1.sh, 98u_evalmfr1_9b.sh and REFS_mfr1.env from stage 98s's files (cbr1_prep/
eval_cbr1.sh, readouts_cbr1.sh, 98s_evalcbr1_9b.sh; read, never changed): the 98q / 98s form (40 counted calls, 3 seeds,
T1pub / T4 / T3 / T2pub, harness_rs1), names cbr1 -> mfr1, 98s -> 98u, 98r -> 98t; references the run's start fcr1g17
(stage 98q's stored episodes), cbr1g7 (stage 98s's), pkb1g18 (stage 98k's) and cs3; the stage's own target T3 (b) raw S_40
against fcr1g17 (coordinator 12-21, STAGE11_GEMINI.md 3.6 and its gate). Usage: python make_eval_mfr1.py SRC_DIR OUT_DIR"""
import os
import sys

src, out = sys.argv[1], sys.argv[2]
R9 = "/project/community/wxu2/dopt_b1_9b"
EP = "meas/runs/sft/episodes_{F}"


def rd(n):
    return open(os.path.join(src, n), encoding="utf-8").read().replace("\r", "")


def sub(t):
    t = t.replace("cbr1_prep", "mfr1_prep").replace("CBR1_EVAL", "MFR1_EVAL").replace("cbr1", "mfr1")
    return t.replace("98s_evalmfr1_9b", "98u_evalmfr1_9b").replace("98s", "98u").replace("98r", "98t")


def rep(t, a, b):
    assert t.count(a) == 1, (a[:90], t.count(a))
    return t.replace(a, b)


e = sub(rd("eval_cbr1.sh"))
e = rep(e, "# eval_mfr1.sh (built by mfr1_prep/make_eval_mfr1.py from fcr1_prep/eval_fcr1.sh, coordinator 12-21, STAGE10_GEMINI.md\n",
        "# eval_mfr1.sh (built by mfr1_prep/make_eval_mfr1.py from cbr1_prep/eval_cbr1.sh, coordinator 12-21, STAGE11_GEMINI.md\n"
        "# section 3.6 and its gate: references fcr1g17 (the run's start, stage 98q's episodes), cbr1g7 (stage 98s's), pkb1g18\n"
        "# (stage 98k's) and cs3; start weights merged_fcr1g17 on project storage. cbr1's header, names written mfr1:)\n"
        "# eval_cbr1.sh (built by cbr1_prep/make_eval_cbr1.py from fcr1_prep/eval_fcr1.sh, coordinator 12-21, STAGE10_GEMINI.md\n")
e = rep(e, "source $I5/REFS_mfr1.env      # mfr1: the stored references (fcr1g17 = the start, pkb1g18); START_ADAPTER unset",
        "source $I5/REFS_mfr1.env      # mfr1: the stored references (fcr1g17 = the start, cbr1g7, pkb1g18); START_ADAPTER unset")
e = rep(e, "# the stage's reading (STAGE10_GEMINI.md 3.6): T3 raw (b) S_40 against fcr1g17 with se over problems and seeds; every\n"
           "# family beside it against fcr1g17, pkb1g18 and cs3 (T1pub (a) per circuit in its tables)\n",
        "# the stage's reading (STAGE11_GEMINI.md 3.6): T3 raw (b) S_40 against fcr1g17 with se over problems and seeds; every\n"
        "# family beside it against fcr1g17, cbr1g7, pkb1g18 and cs3 (T1pub (a) per circuit in its tables); think_<F>.txt\n")
e = e.replace("also *_vs_pkb1g18_* and *_vs_cs3_*", "also *_vs_cbr1g7_*, *_vs_pkb1g18_* and *_vs_cs3_*")
r = sub(rd("readouts_cbr1.sh"))
r = rep(r, "#   pkb1g18     mfr1: stage 98i's episodes (PKB1_REF_<F> of mfr1_prep/REFS_mfr1.env)\n",
        "#   pkb1g18     mfr1: stage 98k's episodes (PKB1_REF_<F> of mfr1_prep/REFS_mfr1.env)\n"
        "#   cbr1g7      mfr1: stage 98s's episodes (CBR1_REF_<F> of mfr1_prep/REFS_mfr1.env)\n")
r = rep(r, "  for k in 1 2 3; do\n", "  for k in 1 2 3 4; do\n")
r = rep(r, """    else v="PKB1_REF_$F"; REF=pkb1g18; CR="${!v:-}"; NT=""; fi\n""",
        """    elif [ $k = 3 ]; then v="PKB1_REF_$F"; REF=pkb1g18; CR="${!v:-}"; NT=""\n"""
        """    else v="CBR1_REF_$F"; REF=cbr1g7; CR="${!v:-}"; NT=""; fi\n""")
s = sub(rd("98s_evalcbr1_9b.sh"))
s = rep(s, "# 98u_evalmfr1_9b: held-out measurement of path stage 10 (mfr1; coordinator 12-21, STAGE10_GEMINI.md section 3.6),\n",
        "# 98u_evalmfr1_9b: held-out measurement of path stage 11 (mfr1; coordinator 12-21, STAGE11_GEMINI.md section 3.6),\n"
        "# built from 98s_evalcbr1_9b by mfr1_prep/make_eval_mfr1.py (names cbr1 -> mfr1, 98s -> 98u, 98r -> 98t); own target\n"
        "# T3 (b) raw S_40 against fcr1g17 (the run's start), every family beside it against fcr1g17, cbr1g7, pkb1g18 and cs3,\n"
        "# held-out think-budget rate per family. (98s's:)\n"
        "# 98s_evalcbr1_9b: held-out measurement of path stage 10 (cbr1; coordinator 12-21, STAGE10_GEMINI.md section 3.6),\n")
refs = ["# mfr1 (stage 98u): stored held-out references. Primary = the run's start (fcr1g17, stage 98q's episodes); cbr1g7",
        "# (stage 98s's), pkb1g18 (stage 98k's) and cs3 beside it",
        "unset START_ADAPTER START_ADAPTER_SHA1", "REF_NAME=fcr1g17"]
for F in ("T1pub", "T4", "T3", "T2pub"):
    refs.append(f"START_REF_{F}={R9}/fcr1_eval/" + EP.format(F=F) + "/fcr1_qwen35_9b_g17")
for F in ("T1pub", "T4", "T3", "T2pub"):
    refs.append(f"PKB1_REF_{F}={R9}/pkb1_eval/" + EP.format(F=F) + "/pkb1_qwen35_9b_g18")
for F in ("T1pub", "T4", "T3", "T2pub"):
    refs.append(f"CBR1_REF_{F}={R9}/cbr1_eval/" + EP.format(F=F) + "/cbr1_qwen35_9b_g7")
refs.append("T2PUB_REF_NAME=fcr1g17")
files = {"eval_mfr1.sh": e, "readouts_mfr1.sh": r, "98u_evalmfr1_9b.sh": s, "REFS_mfr1.env": "\n".join(refs) + "\n"}
for n, t in files.items():
    open(os.path.join(out, n), "w", encoding="utf-8", newline="\n").write(t)
    print(n, "lines naming cbr1:", [l for l in t.splitlines() if "cbr1" in l][:6])
