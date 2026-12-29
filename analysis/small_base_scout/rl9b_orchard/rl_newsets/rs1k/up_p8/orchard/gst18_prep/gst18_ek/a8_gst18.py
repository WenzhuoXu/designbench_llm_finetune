"""a8_gst18.py SCORE_DIR TABLES_DIR STEP: the held-out reading of stage 18 (STAGE18_ORDER.md; STAGE15_GEMINI_v2.md, coordinator's gate A8), one JSON.
Paired differences gst18 - reference, seed k with seed k; mean = mean over problems of the problem's mean over its seeds;
se_problems over those problem means, se_seeds over the per-seed means. T4: best-class finished S_40 (v4.2 scorer's stage reading,
score_<arm>.json); T1pub (all its seeds, T1PUB_SEEDS), T2pub, T3 (seeds 0-2): raw S_40 of
pair3_gst18_vs_<ref>_<F>.json; T1pub on seeds 0-2 alone beside it (T1pub_s0-2, not in the decision). think_at_budget: think_<F>.txt, share of decisions.
accept iff (i) T1pub total > max(se_problems, se_seeds), (ii) think at budget <= .15 in every family, (iii) no other family below
fcr1g17 by more than max(se_problems, se_seeds). A missing table, or a set short of its count (T1pub 4 problems x the seeds of T1PUB_SEEDS,
T2pub, T3 and T4 10 x 3, each line), leaves accept null; `missing` names the count."""
import importlib.util
import json
import os
import re
import sys


SCORED = {"tlc17b": "tlc17bg112"}       # arm name of the T4 scorer


def main():
    d, tab, step = sys.argv[1:4]
    arm = f"gst18g{step}"
    spec = importlib.util.spec_from_file_location("t4d1_score_kit", os.path.join(d, "t4d1_score.py"))
    SC = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(SC)

    def stat(rows):                                   # [(problem, seed, value)]
        by_p, by_s = {}, {}
        for p, s, v in rows:
            by_p.setdefault(p, []).append(v)
            by_s.setdefault(str(s), []).append(v)
        pm, sm = [SC.mean(v) for v in by_p.values()], [SC.mean(v) for v in by_s.values()]
        return {"mean": SC.mean(pm), "se_problems": SC.se(pm), "se_seeds": SC.se(sm), "problems": len(pm), "pairs": len(rows)}

    out = {"arm": arm, "gate": "STAGE15_GEMINI_v2.md A8", "vs": {}, "think_at_budget": {}, "missing": []}
    for ref in ["fcr1g17", "cs3"] + (["tlc17b"] if os.path.exists(os.path.join(tab, "pair3_gst18_vs_tlc17b_T1pub.json")) else []):
        v = out["vs"][ref] = {}
        try:
            A = json.load(open(os.path.join(d, f"score_{arm}.json")))
            R = {(e["problem_id"], e["seed"]): e for e in json.load(open(os.path.join(d, f"score_{SCORED.get(ref, ref)}.json")))}
            sp = [(e["problem_id"], e["seed"], SC.split(e, R[(e["problem_id"], e["seed"])], "stage")) for e in A if (e["problem_id"], e["seed"]) in R]
            v["T4"] = {k: stat([(p, s, x[i]) for p, s, x in sp]) for i, k in enumerate(("total", "a", "b"))}
        except (OSError, KeyError, ValueError) as e:
            out["missing"].append(f"T4 vs {ref}: {e!r}"[:200])
        for F in ("T1pub", "T1pub_s0-2", "T2pub", "T3"):
            try:
                j = json.load(open(os.path.join(tab, f"pair3_gst18_vs_{ref}_{F}.json")))
                c = j["pairs"]["gst18"]["cells"]["all"]
                v[F] = {k: {q: c[k2][q] for q in ("mean", "se_problems", "se_seeds")} for k, k2 in (("total", "d"), ("a", "a"), ("b", "b"))}
                v[F]["problems"] = c["n"]
                if "lines" in j:
                    v[F].update(seeds=j["seeds"], lines=j["lines"])
            except (OSError, KeyError, ValueError, TypeError) as e:
                out["missing"].append(f"{F} vs {ref}: {e!r}"[:200])
    for F in ("T4", "T1pub", "T2pub", "T3"):
        try:
            t = open(os.path.join(tab, f"think_{F}.txt")).read()
            t = t[t.index("== gst18:"):]
            m = re.search(r"^\s+all\s+decisions\s+(\d+) \| budget [\d.]+ \((\d+)\)", t, re.M)
            out["think_at_budget"][F] = int(m.group(2)) / int(m.group(1))
        except (OSError, ValueError, AttributeError) as e:
            out["missing"].append(f"think {F}: {e!r}"[:200])
    k1 = int(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "T1PUB_SEEDS")).read())      # 21: T1pub seeds 0-20
    short = {}
    for ref, v in out["vs"].items():
        for F, np, ns in (("T1pub", 4, k1), ("T1pub_s0-2", 4, 3), ("T2pub", 10, 3), ("T3", 10, 3), ("T4", 10, 3)):
            if F not in v:
                continue
            if F == "T4":
                got = {"problems": v[F]["total"]["problems"], "pairs": v[F]["total"]["pairs"]}
                want = {"problems": np, "pairs": np * ns}
            else:
                got = {"problems": v[F]["problems"], "seeds": len(v[F].get("seeds", [])),
                       **{f"n {nm}": v[F].get("lines", {}).get(nm, {}).get("n", 0) for nm in ("gst18", ref)}}
                want = {"problems": np, "seeds": ns, "n gst18": np * ns, f"n {ref}": np * ns}
            s = [f"{q} {got[q]} of {want[q]}" for q in want if got[q] != want[q]]
            if s:
                short[(ref, F)] = s
                out["missing"].append(f"{F} vs {ref}: " + ", ".join(s))
    if os.path.exists(os.path.join(tab, "SHORT.txt")):                # sets the readouts did not read: counts and episodes
        out["missing"] += [x.strip()[:400] for x in open(os.path.join(tab, "SHORT.txt"))]
    big = lambda s: max(s["se_problems"], s["se_seeds"])              # noqa: E731
    v = out["vs"]["fcr1g17"]
    full = all(F in v for F in ("T4", "T1pub", "T2pub", "T3")) and len(out["think_at_budget"]) == 4 \
        and not any(("fcr1g17", F) in short for F in ("T4", "T1pub", "T2pub", "T3"))
    if full:
        t = v["T1pub"]["total"]
        out["i_own_target"] = t["mean"] > big(t)
        out["ii_think"] = all(x <= 0.15 for x in out["think_at_budget"].values())
        out["iii_other_families"] = {F: v[F]["total"]["mean"] >= -big(v[F]["total"]) for F in ("T4", "T2pub", "T3")}
        out["accept"] = bool(out["i_own_target"] and out["ii_think"] and all(out["iii_other_families"].values()))
    else:
        out["accept"] = None
    out["head"] = None if out["accept"] is None else "merged_fcr1g17 + the gst18 adapter" if out["accept"] else "merged_fcr1g17"
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
