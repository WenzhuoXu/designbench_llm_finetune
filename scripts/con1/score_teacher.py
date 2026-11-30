"""teach1 (coordinator's order 11-30): score a teacher's answers on the selected questions (CPU, Orchard).

    python score_teacher.py ANSWERS.jsonl [--select select.jsonl] [--queries Q] [--k4 K4.jsonl] [--boot 2000]

ANSWERS rows: {qid, text} (text = the teacher's final answer; qid = 'sid|qi' as in prompts.jsonl). Read with arm D's
reader, facets.pred_facets(text, 'dir', q) (lib/ beside this file); an answer that is not 'applied', or has no line for a
metric, gives the word 'none' (wrong). Truth and line sets come from select.jsonl (teach1.py build: arm D's headline
lines, flags removed). Per family, per group (trained 8 / never-trained 3) and pooled over lines:
  (a) teacher accuracy on the base-wrong lines, all3 (wrong in all three temperature-0 runs) and main (wrong in arm D's
      main run) apart and together; beside it on the same lines: chance for the answer form (one of three words up /
      down / same uniformly: 1/3; one of up / down: 1/2) and the base's own K4 samples (Orchard 176634: temperature
      0.8, 4 samples; lines of questions with all 4 samples): share with >= 1 of 4 right, mean sample accuracy
  (b) teacher accuracy on the lines arm D's main run got right, (c) on all headline lines of the selected questions
  answers: selected questions answered, unparseable (reader regime 'unreadable'), answered 'refused'
95% intervals: bootstrap over questions (resampled within family; pooled and group values pool the lines of the
resampled questions), --boot draws, seed 0. A selected question without an answer row is left out and counted.
"""
import argparse
import collections
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.environ.get("TEACH1_LIB", os.path.join(HERE, "lib")))
import facets as F  # noqa: E402

HOME = os.path.expanduser("~")
GROUPS = (("trained", "heldout_problem"), ("never-trained", "heldout_family"))


def read_words(text, q):
    pf = F.pred_facets(text, "dir", q)
    reg = pf["regime"]
    return (dict(pf.get("dir") or {}) if reg.startswith("applied") else {}), reg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("answers")
    ap.add_argument("--select", default=os.path.join(HERE, "select.jsonl"))
    ap.add_argument("--queries", default=os.path.join(HOME, "con1_inv2cs", "queries_v3_inv2cs.jsonl"))
    ap.add_argument("--k4", default=os.path.join(HOME, "con1_k4", "preds_base_v3_dir_8k_k4_t08.jsonl"))
    ap.add_argument("--samples", type=int, default=4)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--extra-lflags", default=None, help="a line-flag file (sid, qi, metric, flag; e.g. "
                    "line_flags_v3_inv2cs_solve.tsv): its lines leave (a), (b) and (c); questions left without a line "
                    "in a set drop out of that set")
    a = ap.parse_args()
    sel = [json.loads(l) for l in open(a.select)]
    if a.extra_lflags:
        xf = {(l.split("\t")[0], int(l.split("\t")[1]), l.split("\t")[2]) for l in open(a.extra_lflags) if l.strip()}
        drop = collections.Counter()
        for s in sel:
            for key in ("a", "b", "c"):
                keep = [ln for ln in s[key] if (s["sid"], s["qi"], ln["metric"]) not in xf]
                drop[key] += len(s[key]) - len(keep)
                s[key] = keep
        print("# extra line flags %s: removed (a) %d, (b) %d, (c) %d lines; questions left with (a) lines: %d of %d" % (
            a.extra_lflags, drop["a"], drop["b"], drop["c"], sum(1 for s in sel if s["a"]), len(sel)))
    need = {r["sid"] for r in sel}
    Q = {}
    for l in open(a.queries, encoding="utf-8"):
        q = json.loads(l)
        if q["sid"] in need:
            Q[q["sid"]] = q
    ans = {}
    for l in open(a.answers, encoding="utf-8"):
        if l.strip():
            r = json.loads(l)
            ans.setdefault(r["qid"], r.get("text"))
    K = collections.defaultdict(dict)
    for l in open(a.k4, encoding="utf-8"):
        try:
            r = json.loads(l)
        except ValueError:
            continue
        if (r["sid"] in need and r.get("pass", "zero") == "zero"
                and not str(r.get("finish", "")).startswith("error")):
            K[(r["sid"], int(r["qi"]))].setdefault(int(r["sample"]), r)

    # per question: lists of 0/1 per line set
    rows, missing, regimes = [], collections.Counter(), collections.defaultdict(collections.Counter)
    for s in sel:
        fam = s["family"]
        if s["qid"] not in ans:
            missing[fam] += 1
            continue
        q = Q[s["sid"]]
        w, reg = read_words(ans[s["qid"]], q)
        regimes[fam]["answered"] += 1
        regimes[fam]["unreadable"] += reg == "unreadable"
        regimes[fam]["refused"] += (reg != "unreadable" and not reg.startswith("applied"))
        x = {"family": fam, "group": s["group"], "a_all3": [], "a_main": [], "b": [], "c": [], "k4_any": [],
             "k4_mean": [], "a_k4": []}
        for ln in s["a"]:
            x["a_" + s["criterion"]].append(int(w.get(ln["metric"], "none") == ln["truth"]))
        x["b"] = [int(w.get(ln["metric"], "none") == ln["truth"]) for ln in s["b"]]
        x["c"] = [int(w.get(ln["metric"], "none") == ln["truth"]) for ln in s["c"]]
        smp = K.get((s["sid"], s["qi"]), {})
        if len(smp) == a.samples:
            ws = [read_words(smp[k].get("text"), q)[0] for k in range(1, a.samples + 1)]
            for ln in s["a"]:
                right = sum(v.get(ln["metric"], "none") == ln["truth"] for v in ws)
                x["k4_any"].append(int(right >= 1))
                x["k4_mean"].append(right / a.samples)
                x["a_k4"].append(int(w.get(ln["metric"], "none") == ln["truth"]))
        rows.append(x)

    def acc(rs, key):
        n = sum(len(r[key]) for r in rs)
        return (sum(sum(r[key]) for r in rs) / n if n else float("nan")), n

    def boot(rs, key):
        by = collections.defaultdict(list)
        for r in rs:
            by[r["family"]].append(r)
        rng = random.Random(0)
        vals = []
        for _ in range(a.boot):
            pick = [r for f in sorted(by) for r in (rng.choice(by[f]) for _ in by[f])]
            v, n = acc(pick, key)
            if n:
                vals.append(v)
        vals.sort()
        if not vals:
            return float("nan"), float("nan")
        return vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]

    def cell(rs, key):
        v, n = acc(rs, key)
        if not n:
            return "%-22s" % "-"
        lo, hi = boot(rs, key)
        return "%-22s" % ("%.3f [%.3f,%.3f] n%d" % (v, lo, hi, n))

    for r in rows:
        r["a_all"] = r["a_all3"] + r["a_main"]
    sets = [("family %s" % f, [r for r in rows if r["family"] == f]) for f in sorted({r["family"] for r in rows})]
    sets += [("group %s" % g, [r for r in rows if r["group"] == gid]) for g, gid in GROUPS]
    sets += [("POOLED", rows)]
    print("# score_teacher: %s | %d selected questions, %d answered, %d without an answer row" % (
        a.answers, len(sel), len(rows), sum(missing.values())))
    print("# teacher accuracy, 95%% bootstrap over questions (%d draws, seed 0); chance on (a): 1/3 (three words), "
          "1/2 (up/down)" % a.boot)
    print("%-26s | %-22s %-22s %-22s | %-22s | %-22s" % ("set", "(a) all3", "(a) main", "(a) both", "(b) D right",
                                                         "(c) all lines"))
    for name, rs in sets:
        print("%-26s | %s %s %s | %s | %s" % (name, cell(rs, "a_all3"), cell(rs, "a_main"), cell(rs, "a_all"),
                                              cell(rs, "b"), cell(rs, "c")))
    print("\n# on the (a) lines of questions with all %d K4 samples: teacher vs the base's own samples" % a.samples)
    print("%-26s | %-22s | %-22s | %-22s" % ("set", "teacher", "K4 >=1 of 4 right", "K4 mean sample"))
    for name, rs in sets:
        print("%-26s | %s | %s | %s" % (name, cell(rs, "a_k4"), cell(rs, "k4_any"), cell(rs, "k4_mean")))
    print("\n# answers per family: answered / selected, unparseable, answered 'refused' (truth is applied on every one)")
    tot = collections.Counter()
    for f in sorted(set(regimes) | set(missing)):
        c = regimes[f]
        tot.update(c)
        n = c["answered"]
        print("  %-11s %3d / %3d  unparseable %3d (%.3f)  refused %3d" % (
            f, n, n + missing[f], c["unreadable"], c["unreadable"] / max(1, n), c["refused"]))
    print("  %-11s %3d / %3d  unparseable %3d (%.3f)  refused %3d" % (
        "ALL", tot["answered"], len(sel), tot["unreadable"], tot["unreadable"] / max(1, tot["answered"]), tot["refused"]))
    print("SCORE_TEACHER_DONE")


if __name__ == "__main__":
    main()
