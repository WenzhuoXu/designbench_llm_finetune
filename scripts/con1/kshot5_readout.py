"""kshot5's extra readouts from its phase-0 SIB answers (coordinator's freeze, analysis/kshot5_readout_freeze_20261202.md),
read-only on existing files:
  1. all_nopeak:   the headline lines H (v1 flag file) minus the 29 seir2 peak_day lines
  2. union_nopeak: H lines whose true direction is the minority for family x verb x sign x metric under sd480s or sdsts,
                   peak_day dropped; trained / never / molopt and per family
  3. never-trained, population-weighted (inverse selection probability per family x criterion, vet_sd2's weights)
Definitions are the frozen ones: hardslice/lines.tsv (line membership, truth only) and the frozen vet_sd.py / vet_sd2.py,
run unchanged except that the answers given by --preds are a fifth model column 'kshot5' (each edit below is a literal
replacement that must match exactly once). The kshot5 column is read as hardslice.py read kshot2: facets.pred_facets(text,
'dir', q) with q from queries_v3_inv2cs, a missing answer or a non-applied answer = wrong; the same reader rebuilds
lines.tsv's kshot2 column from preds_sib_kshot2.jsonl first and the run stops unless every line agrees.
  python kshot5_readout.py --preds .../kshot5/eval_k5/preds_sib.jsonl --out .../kshot5/readout
"""
import argparse
import hashlib
import json
import os
import sys

W = "/project/community/wxu2"
HS = W + "/hardslice"
E = W + "/xfer_orchard/eval"
SC = W + "/repo_kshot4/scripts/con1"          # the reader the frozen scripts import
FROZEN = {"vet_sd.py": "1382f4c1cbb7e92610e52d999fcf5c973f4fe867",
          "vet_sd2.py": "c3066de01d2d54ca65bcecc67024a6fd5f7f7fa2",
          "lines.tsv": "11f9d82926194101df3b5ea3ed585b6aaef2945e"}
K5 = "kshot5"

EDITS = {
    "vet_sd.py": [
        ('for l in open(HS + "/lines.tsv"):', "for l in open(LINES_K5):"),
        ('    for c in ("D", "base", "kshot2", "kshot3", "kshot4", "copy_same_type",',
         '    for c in ("D", "base", "kshot2", "kshot3", "kshot4", "kshot5", "copy_same_type",'),
        ('MOD = ["D", "base", "kshot2", "kshot3", "kshot4"]', 'MOD = ["D", "base", "kshot2", "kshot3", "kshot4", "kshot5"]'),
        ('    for m in ("kshot2", "kshot3", "kshot4"):\n        dd = (R[m][idx]',
         '    for m in ("kshot2", "kshot3", "kshot4", "kshot5"):\n        dd = (R[m][idx]'),
    ],
    "vet_sd2.py": [
        ('for l in open(HS + "/lines.tsv"):', "for l in open(LINES_K5):"),
        ('    for c in ("D", "base", "kshot2", "kshot3", "kshot4", "cw4"):',
         '    for c in ("D", "base", "kshot2", "kshot3", "kshot4", "kshot5", "cw4"):'),
        ('MOD = ["D", "base", "kshot2", "kshot3", "kshot4"]', 'MOD = ["D", "base", "kshot2", "kshot3", "kshot4", "kshot5"]'),
        ('    for m in ("kshot2", "kshot3", "kshot4"):\n        dd = ((wq[idx]',
         '    for m in ("kshot2", "kshot3", "kshot4", "kshot5"):\n        dd = ((wq[idx]'),
        ("    neff = w_l.sum() ** 2 / (w_l ** 2).sum()\n",
         "    neff = w_l.sum() ** 2 / (w_l ** 2).sum()\n"
         "    OUT5.append((name, weighted, list(fs), int(nq.sum()), int((nq > 0).sum()), neff, acc, se))\n"),
    ],
}


def sha1(p):
    return hashlib.sha1(open(p, "rb").read()).hexdigest()


def words_of(P, Q, F, qid):
    r = P.get(qid)
    if r is None:
        return None
    pf = F.pred_facets(r.get("text"), "dir", Q[qid.rsplit("|", 1)[0]])
    return dict(pf.get("dir") or {}) if pf["regime"].startswith("applied") else {}


def build_lines(preds, out):
    os.environ["CON1_LIB"] = SC
    sys.path.insert(0, SC)
    import facets as F
    import phase0_score as P0
    Q = {}
    for l in open(E + "/queries_v3_inv2cs.jsonl", encoding="utf-8"):
        q = json.loads(l)
        Q[q["sid"]] = q
    rows, hdr = [], None
    for l in open(HS + "/lines.tsv"):
        p = l.rstrip("\n").split("\t")
        if hdr is None:
            hdr = p
            continue
        rows.append(dict(zip(hdr, p)))
    qids = sorted({d["qid"] for d in rows})
    # the reader against lines.tsv's kshot2 column
    P2 = P0.load(E + "/preds_sib_kshot2.jsonl")
    W2 = {q: words_of(P2, Q, F, q) for q in qids}
    bad = sum(int((W2[d["qid"]] or {}).get(d["metric"], "none") == d["td"]) != int(d["kshot2"]) for d in rows)
    print("reader check: kshot2 column rebuilt from preds_sib_kshot2.jsonl disagrees with lines.tsv on %d of %d lines"
          % (bad, len(rows)))
    if bad:
        sys.exit("STOP: the reader does not reproduce lines.tsv")
    P5 = P0.load(preds)
    W5 = {q: words_of(P5, Q, F, q) for q in qids}
    miss = sum(W5[q] is None for q in qids)
    nonapp = sum(W5[q] == {} for q in qids)
    print("%s answers: %s (sha1 %s); panel questions %d, missing %d, non-applied or no words %d"
          % (K5, preds, sha1(preds)[:12], len(qids), miss, nonapp))
    with open(out, "w") as fo:
        fo.write("\t".join(hdr + [K5]) + "\n")
        for d in rows:
            v = int((W5[d["qid"]] or {}).get(d["metric"], "none") == d["td"])
            fo.write("\t".join([d[c] for c in hdr] + [str(v)]) + "\n")
    print("wrote %s (%d lines)" % (out, len(rows)))


def run_frozen(name, lines_k5):
    src = open(os.path.join(HS, name)).read()
    for old, new in EDITS[name]:
        n = src.count(old)
        if n != 1:
            sys.exit("STOP: edit for %s matches %d times: %r" % (name, n, old[:60]))
        src = src.replace(old, new)
    g = {"__name__": name[:-3] + "_k5", "LINES_K5": lines_k5, "OUT5": []}
    print("\n========== %s (frozen sha1 %s, %d edits: answers as a fifth model column) ==========" % (
        name, FROZEN[name][:8], len(EDITS[name])))
    exec(compile(src, name + " (kshot5 column)", "exec"), g)
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", default=W + "/kshot5/eval_k5/preds_sib.jsonl")
    ap.add_argument("--out", default=W + "/kshot5/readout")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for f, h in FROZEN.items():
        got = sha1(os.path.join(HS, f))
        print("%s sha1 %s %s" % (f, got[:12], "frozen" if got == h else "CHANGED"))
        if got != h:
            sys.exit("STOP: %s is not the frozen file" % f)
    lk5 = os.path.join(a.out, "lines_k5.tsv")
    build_lines(a.preds, lk5)

    g1 = run_frozen("vet_sd.py", lk5)
    stat, SL, GR, fams = g1["stat"], dict(g1["SL"]), g1["GR"], g1["fams"]
    S = []
    print("\n%s on the frozen slices (vet_sd stat: line accuracy; se = paired bootstrap within family, 2000 draws, "
          "seed 0, of %s - base):" % (K5, K5))
    print("slice | scope | n q | base k2 k3 k4 k5 | k5-base (se) | k2-base (se)")
    for name, pr in g1["SL"]:
        for gname, fs in GR.items():
            o = stat(pr, fs)
            if o is None:
                continue
            row = "%s | %s | %d %d | %.3f %.3f %.3f %.3f %.3f | %+.3f (%.3f) | %+.3f (%.3f)" % (
                name, gname, o["n"], o["q"], o["base"], o["kshot2"], o["kshot3"], o["kshot4"], o[K5],
                o[K5] - o["base"], o[K5 + "_se"], o["kshot2"] - o["base"], o["kshot2_se"])
            print(row)
            if name in ("all", "all_nopeak", "union_nopeak") and gname != "all":
                S.append(row)
    print("\nunion_nopeak by family (%s):" % K5)
    for f in fams:
        o = stat(SL["union_nopeak"], [f])
        if o:
            row = "union_nopeak | %s | %d %d | %.3f %.3f %.3f %.3f %.3f | %+.3f (%.3f) | %+.3f (%.3f)" % (
                f, o["n"], o["q"], o["base"], o["kshot2"], o["kshot3"], o["kshot4"], o[K5],
                o[K5] - o["base"], o[K5 + "_se"], o["kshot2"] - o["base"], o["kshot2_se"])
            print(row)
            S.append(row)

    g2 = run_frozen("vet_sd2.py", lk5)
    TR = list(g2["TR"])
    print("\n%s with vet_sd2's selection weights (panel = unweighted, IPW = inverse selection probability per family x "
          "criterion; se = bootstrap within family x criterion of %s - base):" % (K5, K5))
    print("slice | weighting | scope | n q neff_q | base k2 k3 k4 k5 | k5-base (se) | k2-base (se)")
    for name, wtd, fs, n, q, neff, acc, se in g2["OUT5"]:
        scope = "trained" if fs == TR else ("never" if fs == ["thermal2", "inventory2"] else "+".join(fs))
        row = "%s | %s | %s | %d %d %.1f | %.3f %.3f %.3f %.3f %.3f | %+.3f (%.3f) | %+.3f (%.3f)" % (
            name, "IPW" if wtd else "panel", scope, n, q, neff, acc["base"], acc["kshot2"], acc["kshot3"],
            acc["kshot4"], acc[K5], acc[K5] - acc["base"], se[K5], acc["kshot2"] - acc["base"], se["kshot2"])
        print(row)
        if "[" not in name and name in ("all_nopeak", "union_nopeak") and (wtd or scope == "never"):
            S.append(row)

    print("\nKSHOT5_READOUT summary (columns: n lines, n questions[, neff]; base k2 k3 k4 k5 accuracy; k5-base (se); "
          "k2-base (se)):")
    for r in S:
        print("  " + r)
    print("KSHOT5_READOUT_DONE")


if __name__ == "__main__":
    main()
