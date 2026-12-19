"""Builds exr1_prep/eval_exr1.sh, readouts_exr1.sh and the stage 98o_evalexr1_9b.sh from stage 98m's three files (new files
only; the txr1 ones are read, never changed), STAGE8_GEMINI.md 2.6: the same evaluation form (40 counted calls, 3 seeds, all
four families, harness_rs1), references the run's start (exr1/START_USED.env), cs3 and pkb1g18 (in the third slot that
98m gave imp1g17; left out when the start is pkb1g18), primary target named by exr1/VARIANT.yaml.
  python3 make_eval_exr1.py          writes eval_exr1.sh, readouts_exr1.sh, 98o_evalexr1_9b.sh.staged into exr1_prep
  python3 make_eval_exr1.py refs     writes exr1_prep/REFS_exr1.env from exr1/START.env (after the start is fixed)
"""
import os
import sys

R9 = "/project/community/wxu2/dopt_b1_9b"
S = "/project/community/wxu2/dopt_sft/stages"
X = f"{R9}/exr1_prep"
EP = "meas/runs/sft/episodes_{F}"


def sub(t):
    t = t.replace("txr1_prep", "exr1_prep").replace("TXR1_EVAL", "EXR1_EVAL").replace("txr1", "exr1")
    t = t.replace("98m_evalexr1_9b", "98o_evalexr1_9b").replace("98m", "98o").replace("98l", "98n")
    t = t.replace("IMP1_REF_", "PKB1_REF_").replace("imp1g17", "pkb1g18")
    return t


def rep(t, a, b):
    assert t.count(a) == 1, (a, t.count(a))
    return t.replace(a, b)


def refs():
    env = dict(l.strip().split("=", 1) for l in open(f"{R9}/exr1/START.env") if "=" in l)
    start = env["START_NAME"]
    d = {"txr1g19": f"{R9}/txr1_eval/{EP}/txr1_qwen35_9b_g19", "pkb1g18": f"{R9}/pkb1_eval/{EP}/pkb1_qwen35_9b_g18"}
    lines = ["# exr1 (stage 98o): stored held-out references. Primary = the run's start (%s, %s); cs3 and pkb1g18 beside it" % (
        start, "stage 98m's episodes" if start == "txr1g19" else "stage 98k's episodes"),
        "unset START_ADAPTER START_ADAPTER_SHA1", f"REF_NAME={start}"]
    for F in ("T1pub", "T4", "T3", "T2pub"):
        lines.append(f"START_REF_{F}=" + d[start].format(F=F))
    lines.append(f"T2PUB_REF_NAME={start}")
    if start != "pkb1g18":
        for F in ("T1pub", "T4", "T3", "T2pub"):
            lines.append(f"PKB1_REF_{F}=" + d["pkb1g18"].format(F=F))
    open(f"{X}/REFS_exr1.env", "w").write("\n".join(lines) + "\n")
    print(open(f"{X}/REFS_exr1.env").read())


def build():
    e = sub(open(f"{R9}/txr1_prep/eval_txr1.sh").read())
    e = rep(e, "# eval_exr1.sh (built by exr1_prep/make_eval_exr1.py from pkb1_prep/eval_pkb1.sh",
            "# eval_exr1.sh (built by exr1_prep/make_eval_exr1.py from txr1_prep/eval_txr1.sh, coordinator 12-19 05:45, "
            "STAGE8_GEMINI.md 2.6; earlier: from pkb1_prep/eval_pkb1.sh")
    i0 = e.index("# the stage's reading (STAGE7_GEMINI.md 2.6)")
    i1 = e.index("~/bin/gbk.sh $EVD orchard/project/dopt_b1_9b/exr1_eval keep")
    e = e[:i0] + ('# the stage\'s reading (STAGE8_GEMINI.md 2.6): the primary target of exr1/VARIANT.yaml against the start, with se over\n'
                  '# problems and seeds; every family beside it against the start, pkb1g18 and cs3\n'
                  'log "stage reading: $(grep \'^primary_target:\' $RUN/VARIANT.yaml | cut -c1-200); tables pair3_exr1_vs_${REF_NAME}_<F> '
                  '(raw (b), (a)), score_${SA}_vs_${REF_NAME} (T4); also *_vs_pkb1g18_* and *_vs_cs3_*"\n') + e[i1:]
    open(f"{X}/eval_exr1.sh", "w").write(e)
    r = sub(open(f"{R9}/txr1_prep/readouts_txr1.sh").read())
    open(f"{X}/readouts_exr1.sh", "w").write(r)
    s = sub(open(f"{S}/98m_evaltxr1_9b.sh").read())
    s = rep(s, "# 98o_evalexr1_9b: held-out measurement of path stage 7 (exr1; coordinator 12-17 23:00, STAGE7_GEMINI.md section 2.6),",
            "# 98o_evalexr1_9b: held-out measurement of path stage 8 (exr1; coordinator 12-19 05:45, STAGE8_GEMINI.md section 2.6),\n"
            "# built from 98m_evaltxr1_9b by exr1_prep/make_eval_exr1.py (names txr1 -> exr1, imp1g17 -> pkb1g18). (98m's header:)")
    open(f"{X}/98o_evalexr1_9b.sh.staged", "w").write(s)
    for f in ("eval_exr1.sh", "readouts_exr1.sh", "98o_evalexr1_9b.sh.staged"):
        t = open(f"{X}/{f}").read()
        left = [l for l in t.splitlines() if "txr1" in l or "imp1g17" in l]
        print(f, "lines still naming txr1 / imp1g17:", len(left))
        for l in left[:8]:
            print("   ", l[:160])
    print("ok")


if __name__ == "__main__":
    refs() if sys.argv[1:] == ["refs"] else build()
