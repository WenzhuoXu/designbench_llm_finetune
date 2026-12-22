# readout of stage 98v4c's finished turn files (read only): pass rates per family and side, rejection reasons, masked
# token shares, and two complete examples per family (masked tokens shown inside [[ ]]).
import json, os, sys, collections, random
sys.path.insert(0, sys.argv[1])
import cbd_cond as K
R9 = "/project/community/wxu2/dopt_b1_9b"
OUT = sys.argv[2]
tok = K._tok(R9 + "/merged_fcr1g17")
D = R9 + "/cbd1_s4c/gen/cond"
T = {t["turn_id"]: t for t in K.read_jsonl(R9 + "/cbd1_s4/turns.jsonl")}
R = [json.load(open(os.path.join(D, f))) for f in sorted(os.listdir(D)) if f.endswith(".json")]
L = []
p = L.append
p(f"finished turn files: {len(R)}")
turns = collections.Counter(); kept = collections.Counter(); drop = collections.Counter()
side = collections.defaultdict(collections.Counter); reasons = collections.defaultdict(collections.Counter)
msk = collections.defaultdict(collections.Counter)
for r in R:
    f, c = r["family"], ("capped" if r.get("capped") else "closed")
    turns[(f, c)] += 1
    if r.get("drop"):
        drop[(f, c, r["drop"])] += 1
    else:
        kept[(f, c)] += 1
    for sd, key in (("y+", "pos_samples"), ("y-", "neg_samples")):
        ss = r.get(key)
        if ss is None:
            continue
        side[(f, sd, c)]["turns"] += 1
        side[(f, sd, c)]["passed"] += int(any(not s["fails"] for s in ss))
        side[(f, sd, c)]["samples"] += len(ss)
        for s in ss:
            for x in s["fails"]:
                reasons[(sd, x.split(" (")[0])][f] += 1
    for sd, nm in (("pos", "y+"), ("neg_side", "y-")):
        if sd in r:
            s = r[sd]; z = s["z_len"]
            for part, lo, hi in (("think", 0, z), ("answer", z, len(s["ids"]))):
                m0, fm = s["mask0"][lo:hi], s["fmask"][lo:hi]
                msk[(f, nm, part)]["tokens"] += sum(m0)
                msk[(f, nm, part)]["masked"] += sum(1 for a, b in zip(m0, fm) if a and not b)
            for k, v in (r.get("mask_pos" if nm == "y+" else "mask_neg") or {}).items():
                msk[(f, nm, "sentences")][k] += v
p("\n== turns and pairs (family, z_27B end): kept / condensed turns; drops")
for k in sorted(turns):
    p(f"{k[0]:6s} {k[1]:6s}: kept {kept[k]} of {turns[k]}  " + "; ".join(f"{d[2]} {n}" for d, n in sorted(drop.items()) if d[:2] == k))
p("\n== side pass rate (family, side, z_27B end): turns whose side passed / turns where the side ran; samples drawn")
for k in sorted(side):
    v = side[k]; p(f"{k[0]:6s} {k[1]} {k[2]:6s}: {v['passed']}/{v['turns']} ({v['passed']/max(1,v['turns']):.2f}); samples {v['samples']}")
p("\n== rejection reasons (counted per failing sample; a sample can fail several checks)")
for k in sorted(reasons):
    p(f"{k[0]} {k[1]}: " + ", ".join(f"{f} {n}" for f, n in sorted(reasons[k].items())))
p("\n== masked tokens of kept sides (forecast or ungrounded-number sentences)")
for k in sorted(msk):
    v = msk[k]
    if k[2] == "sentences":
        p(f"{k[0]:6s} {k[1]} sentences masked: {dict(v)}")
    else:
        p(f"{k[0]:6s} {k[1]} {k[2]:6s}: {v['masked']}/{v['tokens']} = {v['masked']/max(1,v['tokens']):.3f}")


def show(s):
    out, cur = [], None
    for i, (t, m0, f) in enumerate(zip(s["ids"], s["mask0"], s["fmask"])):
        mk = bool(m0) and not f
        if mk != cur:
            if cur is not None and cur:
                out.append("]]")
            if mk:
                out.append("[[")
            cur = mk
        out.append(tok.decode([t]))
        if i == s["z_len"] - 1:
            pass
    if cur:
        out.append("]]")
    return "".join(out)


p("\n== examples (two kept pairs per family; masked tokens inside [[ ]]; y+ = condensed z_27B, y- = condensed M_RL reply)")
rng = random.Random(1)
for f in sorted({r["family"] for r in R}):
    ks = [r for r in R if r["family"] == f and not r.get("drop")]
    rng.shuffle(ks)
    for r in ks[:2]:
        t = T[r["turn_id"]]
        p(f"\n---- {f} {r['turn_id']} ({'capped' if r.get('capped') else 'closed'} z_27B; a+ = {t['action_text'][:300]}; PARENT #{t['parent']}; y- = {str(r.get('neg_action'))[:300]}; PARENT #{r.get('neg_parent')})")
        p(">>> y+ (think, </think>, answer):\n" + show(r["pos"]))
        p(">>> y- (think, </think>, answer):\n" + show(r["neg_side"]))
open(OUT, "w").write("\n".join(L) + "\n")
print("\n".join(L[:80]))
