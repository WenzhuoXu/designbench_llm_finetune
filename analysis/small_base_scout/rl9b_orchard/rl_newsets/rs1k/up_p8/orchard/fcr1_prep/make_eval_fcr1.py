"""Builds fcr1_prep/eval_fcr1.sh, readouts_fcr1.sh, 98q_evalfcr1_9b.sh and REFS_fcr1.env from stage 98o's files (exr1_prep/
eval_exr1.sh, readouts_exr1.sh, stages/98o_evalexr1_9b.sh; read, never changed): the 98o form (40 counted calls, 3 seeds,
T1pub / T4 / T3 / T2pub, harness_rs1), names exr1 -> fcr1, 98o -> 98q, 98n -> 98p; references the run's start pkb1g18
(stage 98k's stored episodes) and cs3; the stage's own target T3 (b) raw S_40 against pkb1g18 (coordinator 12-20 09:20).
Usage: python make_eval_fcr1.py SRC_DIR OUT_DIR"""
import os
import sys

src, out = sys.argv[1], sys.argv[2]
R9 = "/project/community/wxu2/dopt_b1_9b"
EP = "meas/runs/sft/episodes_{F}"


def rd(n):
    return open(os.path.join(src, n), encoding="utf-8").read().replace("\r", "")


def sub(t):
    t = t.replace("exr1_prep", "fcr1_prep").replace("EXR1_EVAL", "FCR1_EVAL").replace("exr1", "fcr1")
    return t.replace("98o_evalfcr1_9b", "98q_evalfcr1_9b").replace("98o", "98q").replace("98n", "98p")


def rep(t, a, b):
    assert t.count(a) == 1, (a[:90], t.count(a))
    return t.replace(a, b)


e = sub(rd("eval_exr1.sh"))
e = rep(e, "# eval_fcr1.sh (built by fcr1_prep/make_eval_fcr1.py from txr1_prep/eval_txr1.sh, coordinator 12-19 05:45, STAGE8_GEMINI.md 2.6;",
        "# eval_fcr1.sh (built by fcr1_prep/make_eval_fcr1.py from exr1_prep/eval_exr1.sh, coordinator 12-20 09:20, STAGE9_GEMINI.md\n"
        "# section 5; exr1's: from txr1_prep/eval_txr1.sh, coordinator 12-19 05:45, STAGE8_GEMINI.md 2.6;")
e = rep(e, "Primary reading: T1pub raw (b) against pkb1g18.", "Primary reading: T3 raw (b) S_40 against pkb1g18.")
e = rep(e, "# the stage's reading (STAGE8_GEMINI.md 2.6): the primary target of fcr1/VARIANT.yaml against the start,",
        "# the stage's reading (STAGE9_GEMINI.md 5): the primary target of fcr1/VARIANT.yaml (T3 (b) raw S_40) against the start,")
r = sub(rd("readouts_exr1.sh"))
r = rep(r, "The stage's reading is pair3_fcr1_vs_<start>_T1pub: raw S_40, (b) against",
        "The stage's reading is pair3_fcr1_vs_<start>_T3: raw S_40, (b) against")
s = sub(rd("98o_evalexr1_9b.sh"))
s = rep(s, "# 98q_evalfcr1_9b: held-out measurement of path stage 8 (fcr1; coordinator 12-19 05:45, STAGE8_GEMINI.md section 2.6),\n",
        "# 98q_evalfcr1_9b: held-out measurement of path stage 9 (fcr1; coordinator 12-20 09:20, STAGE9_GEMINI.md section 5),\n"
        "# built from 98o_evalexr1_9b by fcr1_prep/make_eval_fcr1.py (names exr1 -> fcr1, 98o -> 98q, 98n -> 98p); own target\n"
        "# T3 (b) raw S_40 against pkb1g18 (the run's start), every other family beside it against pkb1g18 and cs3. (98o's header:)\n"
        "# 98o_evalexr1_9b: held-out measurement of path stage 8 (exr1; coordinator 12-19 05:45, STAGE8_GEMINI.md section 2.6),\n")
refs = ["# fcr1 (stage 98q): stored held-out references. Primary = the run's start (pkb1g18, stage 98k's episodes); cs3 beside it",
        "unset START_ADAPTER START_ADAPTER_SHA1", "REF_NAME=pkb1g18"]
for F in ("T1pub", "T4", "T3", "T2pub"):
    refs.append(f"START_REF_{F}={R9}/pkb1_eval/" + EP.format(F=F) + "/pkb1_qwen35_9b_g18")
refs.append("T2PUB_REF_NAME=pkb1g18")
files = {"eval_fcr1.sh": e, "readouts_fcr1.sh": r, "98q_evalfcr1_9b.sh": s, "REFS_fcr1.env": "\n".join(refs) + "\n"}
for n, t in files.items():
    open(os.path.join(out, n), "w", encoding="utf-8", newline="\n").write(t)
    left = [l for l in t.splitlines() if "exr1" in l]
    print(n, "lines naming exr1:", len(left), [l[:120] for l in left[:4]])
