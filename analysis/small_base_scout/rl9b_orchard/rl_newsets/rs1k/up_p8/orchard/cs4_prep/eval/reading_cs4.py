"""reading_cs4.py SCORE_DIR TABLES_DIR: the held-out reading of merged_cs4 (STAGE16_CS4_RESOLUTION.md; coordinator 12-26, step 5), one JSON.
Paired differences cs4 - reference (fcr1g17, cs3), seed k with seed k; mean = mean over problems of the problem's mean over its seeds; se_problems over
those problem means, se_seeds over the per-seed means; (a) and (b) as in every stage. T4: best-class finished S_40 (v4.2 scorer's stage reading,
score_<arm>.json); T1pub, T2pub, T3: raw S_40 of pair3_cs4_vs_<ref>_<F>.json. think_at_budget: think_<F>.txt, share of decisions.
Own target: T1pub total against cs3. Start rule of the resolution: own target negative, or think at budget above .15 in a family -> fcr1g17 stays head."""
import importlib.util
import json
import os
import re
import sys


def main():
    d, tab = sys.argv[1:3]
    arm = "cs4"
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

    out = {"arm": arm, "gate": "STAGE16_CS4_RESOLUTION.md", "vs": {}, "think_at_budget": {}, "missing": []}
    for ref in ("fcr1g17", "cs3"):
        v = out["vs"][ref] = {}
        try:
            A = json.load(open(os.path.join(d, f"score_{arm}.json")))
            R = {(e["problem_id"], e["seed"]): e for e in json.load(open(os.path.join(d, f"score_{ref}.json")))}
            sp = [(e["problem_id"], e["seed"], SC.split(e, R[(e["problem_id"], e["seed"])], "stage")) for e in A if (e["problem_id"], e["seed"]) in R]
            v["T4"] = {k: stat([(p, s, x[i]) for p, s, x in sp]) for i, k in enumerate(("total", "a", "b"))}
        except (OSError, KeyError, ValueError) as e:
            out["missing"].append(f"T4 vs {ref}: {e!r}"[:200])
        for F in ("T1pub", "T2pub", "T3"):
            try:
                c = json.load(open(os.path.join(tab, f"pair3_cs4_vs_{ref}_{F}.json")))["pairs"]["cs4"]["cells"]["all"]
                v[F] = {k: {q: c[k2][q] for q in ("mean", "se_problems", "se_seeds")} for k, k2 in (("total", "d"), ("a", "a"), ("b", "b"))}
            except (OSError, KeyError, ValueError, TypeError) as e:
                out["missing"].append(f"{F} vs {ref}: {e!r}"[:200])
    for F in ("T4", "T1pub", "T2pub", "T3"):
        try:
            t = open(os.path.join(tab, f"think_{F}.txt")).read()
            t = t[t.index("== cs4:"):]
            m = re.search(r"^\s+all\s+decisions\s+(\d+) \| budget [\d.]+ \((\d+)\)", t, re.M)
            out["think_at_budget"][F] = int(m.group(2)) / int(m.group(1))
        except (OSError, ValueError, AttributeError) as e:
            out["missing"].append(f"think {F}: {e!r}"[:200])
    own = out["vs"]["cs3"].get("T1pub")
    full = own is not None and len(out["think_at_budget"]) == 4
    out["own_target"] = own
    out["head"] = None if not full else "merged_fcr1g17" if own["total"]["mean"] < 0 or max(out["think_at_budget"].values()) > .15 else "merged_cs4"
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
