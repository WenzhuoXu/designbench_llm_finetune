"""Part 2 table: for the features with consistent within-group effects in part 1 (sib_effects.md, marked *), their
share per decision in the held-out seed-0 episodes of each arm, and cs3's per-call hit rate / gain with and without
the feature.  python part2_table.py heldout_feats.json > part2.md"""
import json
import sys

SEL = {
    "T1|improve": ["step=>=50%", "step=25-50%", "step=<2%", "step=2-5%", "step=5-10%", "step=10-25%", "verb=SET_W",
                   "verb=SET_M", "think >= 4000", "forced close"],
    "T1|repair": ["verb=SET_CC", "verb=SET_L", "not executed", "prims=4-9", "bundle(>=2 prims)"],
    "T2|improve": ["verb=SET_LE_RADIUS", "verb=SET_CAMBER", "changed=2-3", "step=>=50%", "step=25-50%",
                   "think >= 4000", "forced close"],
    "T2|repair": ["step=>=50%", "step=10-25%", "verb=SET_CAMBER", "verb=MOVE_CP", "changed=>9", "same verb as previous move"],
    "T3|improve": ["verb=SET_RADIUS", "verb=MOVE_JOINT", "verb=INSTALL_MEMBER", "bundle(>=2 prims)", "prims=2-3",
                   "changed=1", "changed=>9", "not executed", "forced close", "step=>=50%", "step=25-50%"],
    "T3|repair": ["verb=SET_RADIUS", "verb=MOVE_JOINT", "verb=INSTALL_MEMBER", "topo change", "material change",
                  "kind=refused", "bundle(>=2 prims)"],
    "T4|improve": ["kind=refused", "not executed", "revisit", "verb=MOVE_SINK", "verb=PLACE", "verb=REMOVE_SPREADER",
                   "topo change", "bundle(>=2 prims)", "forced close"],
    "T4|repair": ["kind=refused", "verb=PLACE", "verb=SET_REGION_K", "verb=MOVE_SINK", "forced close", "think >= 4000",
                  "parent = latest node"],
}
ARMS = ("cs3", "run2_s24", "run2_s40", "run2k_s32")


def f(x, nd=3):
    return "–" if x is None else f"{x:.{nd}f}"


def main():
    h = json.load(open(sys.argv[1]))
    L = ["| cell | feature | calls cs3 / s24 / s40 / rk32 | share cs3 | run2 s24 | run2 s40 | run2k s32 | "
         "cs3 hit with / without | cs3 gain per call with / without | cs3 gain per hit with / without |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for cell, feats in SEL.items():
        for ft in feats:
            sh = [h["freq"][a].get(cell, {}).get(ft) for a in ARMS]
            n = [h["freq"][a].get(cell, {}).get("_calls") for a in ARMS]
            w1 = h["cs3"].get(cell, {}).get(f"{ft}=1", {})
            w0 = h["cs3"].get(cell, {}).get(f"{ft}=0", {})
            imp = cell.endswith("improve")
            L.append(f"| {cell} | {ft} | {' / '.join(str(x or 0) for x in n)} | " + " | ".join(f(x) for x in sh) +
                     f" | {f(w1.get('hit'), 2)} ({w1.get('calls', 0)}) / {f(w0.get('hit'), 2)} ({w0.get('calls', 0)}) | " +
                     (f"{f(w1.get('du_mean'), 4)} / {f(w0.get('du_mean'), 4)} | {f(w1.get('du_hit_mean'), 4)} / "
                      f"{f(w0.get('du_hit_mean'), 4)} |" if imp else "– | – |"))
    print("\n".join(L))


if __name__ == "__main__":
    main()
