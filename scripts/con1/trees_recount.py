"""Second scorer for trees_table.py's pooled numbers, written apart (CPU; 11-28): the attack check's lib.parse reader
(imported read-only) for arm D, stage 1 and D-unclear (plus its own 'unclear' regex), its own reading of the TREES
facets, own truth and counting; no import of facets.py, indep_score.py or dir_split.py.

    PYTHONDONTWRITEBYTECODE=1 python trees_recount.py QUERIES QFLAGS LFLAGS D.jsonl S1A,S1H TREES_OBS.jsonl \\
        DUNC.jsonl TREES_ALL.jsonl [TREES_ALL2.jsonl ...]

Trained group (heldout_problem), true up/down lines of coupled metrics without a line flag on truth-applied unflagged
questions: accuracy of TREES_all, TREES_obs, arm D, stage 1; Y2 (both TREES wrong) size, arm D and stage 1 on Y2;
D-unclear's unclear share on Y2 lines of its subset.
"""
import collections
import json
import re
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, "/storage/wxu/con1/review_tmp/v1128D/attack")
import lib  # noqa: E402

DIRECT = {
    "circuit2": {"area", "power_mw"}, "engibench": {"volume", "n_components"}, "frame3d2": {"mass"},
    "grid2": {"commitment_cost", "n_committed"},
    "grid2op": {"step", "redispatch_mw", "redispatch_cost", "curtailed_mw", "storage_cost", "lines_out",
                "lines_unavailable"},
    "photonics": {"fill_fraction", "n_islands", "min_feature_violations"}, "seir2": {"doses_per_capita", "cost"},
    "traffic2": {"lanes_used"},
}
UNC = re.compile(r"^[\s>\-*•\d.)|]*`?([A-Za-z][A-Za-z0-9_]*)`?\s*[:=|]?\s*\**\s*unclear\b", re.I)


def way(b, a):
    if abs(a - b) <= max(1e-5 * abs(b), 1e-12):
        return "same"
    return "up" if a > b else "down"


def first(paths):
    out = {}
    for p in paths:
        for line in open(p, encoding="utf-8"):
            r = json.loads(line)
            out.setdefault((r["sid"], r["qi"]), r)
    return out


KEY = "dir_marg"     # the TREES read-out (env TREES_KEY: dir_marg or dir)


def tree_word(rec, k):
    f = (rec or {}).get("facets") or {}
    if not str(f.get("regime", "")).startswith("applied"):
        return None
    return (f.get(KEY) or {}).get(k)


def main():
    global KEY
    import os
    KEY = os.environ.get("TREES_KEY", "dir_marg")
    qp, fp, lp, dp, s1p, top, up = sys.argv[1:8]
    tap = sys.argv[8:]
    Q = {json.loads(l)["sid"]: json.loads(l) for l in open(qp, encoding="utf-8")}
    qf = {(x.split("\t")[0], int(x.split("\t")[1])) for x in open(fp) if x.strip()}
    lf = {(x.split("\t")[0], int(x.split("\t")[1]), x.split("\t")[2]) for x in open(lp) if x.strip()}
    D, S1, TO, U, TA = first([dp]), first(s1p.split(",")), first([top]), first([up]), first(tap)
    t = collections.Counter()
    for key, rec in D.items():
        if key not in S1 or key in qf or key[0] not in Q:
            continue
        q = Q[key[0]]
        if q["group"] != "heldout_problem":
            continue
        mv = q["moves"][key[1]]
        if mv["verdict"] == "refused":
            continue
        names = list(q["metrics0"])
        pd, ps = lib.parse(rec.get("text"), names), lib.parse(S1[key].get("text"), names)
        unc = set()
        pu = None
        if key in U:
            pu = lib.parse(U[key].get("text"), names)
            body = (U[key].get("text") or "").replace("**", "")
            if "CHANGES:" in body:
                for ln in body.split("CHANGES:", 1)[1].splitlines():
                    g = UNC.match(ln)
                    if g and g.group(1) in names:
                        unc.add(g.group(1))
        for k, b in q["metrics0"].items():
            a = mv["metrics_after"].get(k)
            if not (isinstance(a, (int, float)) and isinstance(b, (int, float))):
                continue
            if k in DIRECT.get(q["variant"], set()) or (key[0], key[1], k) in lf:
                continue
            td = way(float(b), float(a))
            if td == "same":
                continue
            ta, to = tree_word(TA.get(key), k) == td, tree_word(TO.get(key), k) == td
            dok = pd["v"] == "applied" and pd["d"].get(k) == td
            sok = ps["v"] == "applied" and ps["d"].get(k) == td
            t["lines"] += 1
            t["TA"] += ta
            t["TO"] += to
            t["D"] += dok
            t["S1"] += sok
            if not ta and not to:
                t["y2"] += 1
                t["y2 D"] += dok
                t["y2 S1"] += sok
                if pu is not None and pu["v"] == "applied" and (k in unc or k in pu["d"]):
                    t["y2 sub written"] += 1
                    t["y2 sub unclear"] += k in unc
    n = t["lines"] or 1
    y = t["y2"] or 1
    print("# trees_recount (attack reader; own TREES reading, key %s): trained lines %d" % (KEY, t["lines"]))
    print("  TREES_all %.3f TREES_obs %.3f arm D %.3f S1 %.3f | Y2 %d (%.3f of lines): arm D %.3f S1 %.3f | D-unclear on "
          "Y2 lines of its subset: %d written, unclear %.3f" % (
              t["TA"] / n, t["TO"] / n, t["D"] / n, t["S1"] / n, t["y2"], t["y2"] / n, t["y2 D"] / y, t["y2 S1"] / y,
              t["y2 sub written"], t["y2 sub unclear"] / max(1, t["y2 sub written"])))
    print("TREES_RECOUNT_DONE")


if __name__ == "__main__":
    main()
