"""Count only (no row is built or written): target lines of the stage-1 set and of the 2M set that fall on metrics whose
after-move value the prompt does not determine (CPU; coordinator's order 11-30, after make_solve_flags.py and the
answerability audit). count_exo_rows.py generalised to every family and a per-metric list.

    PYTHONDONTWRITEBYTECODE=1 python count_undet_rows.py --builder-dir REPO/scripts/con1 --metrics UNDET.tsv \\
        --states S1 S2 ... --exclude-rows R1 R2 ... --lens lens_facetm_short_pw0_nc_q36.txt \\
        --stage1-rows main/rows/train_facet.jsonl [--exo] [--q 36] [--seed 0] --out REPORT.txt

UNDET.tsv: 'family<TAB>metric<TAB>reason' per undetermined metric (the reason is reported, not used).
--exo: also count each state's move-independent metrics (count_exo_rows.py's rule: >= 2 applied outcomes, the same
after-value for all, differing from the before-value), as their own reason 'exogenous' where the metric is not listed.
A target line = one CHANGES line of an applied question's answer (facet / facetm answers carry one line per metric of
the state's metrics0).
  stage-1 set: the CHANGES lines of the rows' assistant answers whose first word is a listed metric of the row's family
     (read in the answers), and the rows carrying at least one;
  2M set: rows are not stored; every train-split state's moves after the exclusions are its questions, grouped as the
     builder grouped them (count_exo_rows.py's replay: lens file + build_full_rows.partition with its seeded
     random.Random, now for every family): lines = applied questions x listed metrics present in the state's metrics0,
     and rows carrying at least one.
"""
import argparse
import collections
import gzip
import json
import math
import random
import sys


def opener(p):
    return gzip.open(p, "rt", encoding="utf-8") if p.endswith(".gz") else open(p, encoding="utf-8")


def num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def exo_metrics(st):
    app = [m for m in st["moves"] if m["verdict"] != "refused" and m.get("metrics_after")]
    out = set()
    if len(app) < 2:
        return out
    for k, b in st["metrics0"].items():
        vals = [m["metrics_after"].get(k) for m in app]
        if not num(b) or not all(num(v) for v in vals):
            continue
        v0 = float(vals[0])
        if all(abs(float(v) - v0) <= 1e-9 * max(abs(v0), 1e-12) for v in vals) and \
                abs(v0 - float(b)) > max(1e-5 * abs(float(b)), 1e-12):
            out.add(k)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--builder-dir", required=True)
    ap.add_argument("--metrics", required=True)
    ap.add_argument("--states", nargs="+", required=True)
    ap.add_argument("--exclude-rows", nargs="+", required=True)
    ap.add_argument("--lens", required=True)
    ap.add_argument("--stage1-rows", required=True)
    ap.add_argument("--exo", action="store_true")
    ap.add_argument("--q", type=int, default=36)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sys.dont_write_bytecode = True
    sys.path.insert(0, a.builder_dir)
    import build_full_rows as B  # the builder's own partition(); nothing is built
    U = collections.defaultdict(dict)                  # family -> {metric: reason}
    for l in open(a.metrics):
        if l.strip() and not l.startswith("#"):
            f, k, why = (l.rstrip("\n").split("\t") + [""])[:3]
            U[f][k] = why or "listed"
    excl = collections.defaultdict(set)
    for p in a.exclude_rows:
        for line in opener(p):
            r = json.loads(line)
            if r.get("tier") == "con1_conseq":
                excl[r["sid"]].update(r["con1"]["moves"])
    lens = [l.split() for l in open(a.lens) if l.strip()]
    li = 0
    seen = set()
    state_u = {}                                       # sid -> {metric: reason} present in the state
    C = collections.Counter()
    by = collections.Counter()                         # (set, family, metric, reason) -> lines
    for p in a.states:
        for line in opener(p):
            if not line.strip():
                continue
            st = json.loads(line)
            sid = st["sid"]
            if sid in seen:
                continue
            seen.add(sid)
            v = st.get("variant")
            u = {k: U[v][k] for k in st.get("metrics0", {}) if k in U.get(v, {})}
            if a.exo:
                for k in exo_metrics(st):
                    u.setdefault(k, "exogenous")
            state_u[sid] = (v, u)
            if st.get("split") != "train" or not st.get("moves"):
                continue
            dup, moves = set(), []
            for m in st["moves"]:
                if m["move"] in dup:
                    continue
                dup.add(m["move"])
                if m["move"] in excl.get(sid, ()):
                    continue
                moves.append(m)
            if not moves:
                continue
            n = len(moves)
            got, k = [], 0
            while sum(got) < n:
                if li + k >= len(lens):
                    raise SystemExit("lens file ends inside state %s" % sid)
                row = lens[li + k]
                if row[3] != v:
                    raise SystemExit("lens row %d is family %s, state %s is %s" % (li + k, row[3], sid, v))
                got.append(int(row[2]))
                k += 1
            if sum(got) != n:
                raise SystemExit("question counts of state %s do not add up: %s vs %d" % (sid, got, n))
            li += k
            rng = random.Random("con1-full|%d|%s" % (a.seed, sid))
            n0 = int(math.ceil(n / a.q))
            if k < n0:
                raise SystemExit("state %s has %d rows, fewer than ceil(n/q) = %d" % (sid, k, n0))
            for nr in range(n0, k + 1):
                groups = B.partition(moves, nr, rng)
            if [len(g) for g in groups] != got:
                raise SystemExit("replayed partition of %s gives %s, lens file %s" % (sid, [len(g) for g in groups], got))
            C["2M replay: states matched"] += 1
            for g in groups:
                n_app = sum(1 for m in g if m["verdict"] != "refused")
                C["2M rows|%s" % v] += 1
                C["2M applied questions|%s" % v] += n_app
                C["2M target lines (applied x metrics0)|%s" % v] += n_app * len(st["metrics0"])
                if u and n_app:
                    C["2M rows carrying undetermined lines|%s" % v] += 1
                    for x, why in u.items():
                        by[("2M", v, x, why)] += n_app
    if li != len(lens):
        raise SystemExit("lens rows left over: %d of %d" % (len(lens) - li, len(lens)))
    C["2M replay: lens rows consumed"] = li
    for line in opener(a.stage1_rows):
        r = json.loads(line)
        v = r.get("domain")
        C["stage-1 rows|%s" % v] += 1
        su = state_u.get(r["sid"], (v, {}))[1] if r["sid"] in state_u else \
            {k: why for k, why in U.get(v, {}).items()}
        if r["sid"] not in state_u:
            C["stage-1 rows without their state (listed metrics only)|%s" % v] += 1
        hit = 0
        for msg in r["messages"]:
            if msg["role"] != "assistant" or "CHANGES:" not in msg["content"]:
                continue
            body = msg["content"].split("CHANGES:", 1)[1]
            for ln in body.splitlines():
                w = ln.split()
                if not w:
                    continue
                C["stage-1 target lines (CHANGES lines read)|%s" % v] += 1
                if w[0] in su:
                    by[("stage-1", v, w[0], su[w[0]])] += 1
                    hit += 1
        if hit:
            C["stage-1 rows carrying undetermined lines|%s" % v] += 1
    out = ["count_undet_rows: metrics %s (exo %s); states %s; lens %s; stage-1 rows %s" % (
        a.metrics, a.exo, a.states, a.lens, a.stage1_rows)]
    for s in ("stage-1", "2M"):
        tot_u = sum(n for (ss, *_), n in by.items() if ss == s)
        key_tot = "stage-1 target lines (CHANGES lines read)" if s == "stage-1" else "2M target lines (applied x metrics0)"
        tot = sum(n for kk, n in C.items() if kk.startswith(key_tot + "|"))
        out.append("\n## %s set: undetermined target lines %d of %d (%.3f)" % (s, tot_u, tot, tot_u / max(1, tot)))
        fams = sorted({kk.split("|")[1] for kk in C if kk.startswith(s + " rows|")})
        for f in fams:
            fu = sum(n for (ss, ff, *_), n in by.items() if ss == s and ff == f)
            ft = C["%s|%s" % (key_tot, f)]
            out.append("  %-11s rows %6d (carrying %6d) | target lines %8d, undetermined %8d (%.3f)" % (
                f, C["%s rows|%s" % (s, f)], C["%s rows carrying undetermined lines|%s" % (s, f)], ft, fu,
                fu / max(1, ft)))
            for (ss, ff, x, why), n in sorted(by.items(), key=lambda kv: -kv[1]):
                if ss == s and ff == f:
                    out.append("      %-26s %-14s %8d" % (x, why, n))
    out += ["\n  %s: %d" % kv for kv in sorted(C.items()) if "replay" in kv[0] or "without" in kv[0]]
    open(a.out, "w").write("\n".join(out) + "\n")
    print("\n".join(out))
    print("COUNT_UNDET_ROWS_DONE")


if __name__ == "__main__":
    main()
