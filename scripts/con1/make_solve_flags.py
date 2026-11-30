"""Line flag 'needs_solve' for the con1 v3 test set (CPU; coordinator's order 11-30, after teach1: the teacher abstains
with "needs a new FDFD / AC power-flow solve" in photonics, EngiBench and Grid2Op).

    python make_solve_flags.py QUERIES QFLAGS LFLAGS OUT_SOLVE.tsv OUT_MERGED.tsv

OUT_SOLVE: one line per flagged metric line of a truth-applied move, 'sid<TAB>qi<TAB>metric<TAB>needs_solve' (the
make_line_flags.py format). OUT_MERGED: LFLAGS (exogenous / categorical / subthreshold, unchanged) followed by
OUT_SOLVE, for the scorers' --lflags. The existing flags are not touched; a line may carry several.
Rule, per metric, decided from the domain code (dataxp_code_v3/dataxp/domains):
  grid2op   apply() steps the grid2op env one 5-minute step (env.step): next-step loads and renewables from the
            chronic (not printed), the redispatch balancer (actual_dispatch) and the AC power flow; evaluate() reads
            the observation after it.
            needs_solve: max_rho, overload_sum, n_overloaded (obs.rho, AC flow); blackout (diverged flow or
            infeasible redispatch); energy_cost (gen_p incl. slack and next-step schedule), operating_cost (energy +
            redispatch + storage), redispatch_cost and redispatch_mw (obs.actual_dispatch: the balancer's split across
            units within ramps at the next-step schedule), curtailed_mw (obs.curtailment_mw: next-step renewable
            potential minus the limit), served_load_mw (next-step loads).
            kept: step (current_step + 1), lines_out (line status and dangling ends after the move; a protection
            trip after an overflow would also count), lines_unavailable (maintenance / forced-outage schedule),
            storage_cost (stor_cost x |storage_power|, the ordered power within the printed charge).
  photonics needs_solve: every transmission T<i><j>_<wavelength> and loss, insertion_loss_db, radiation_loss,
            target_loss (all from the ceviche FDFD transmission matrix). kept: fill_fraction, n_islands,
            min_feature_violations (pixel geometry).
  engibench needs_solve: photonics2d overlap1, overlap2, total_overlap, coupling_loss (two ceviche FDFD solves).
            kept: material_fraction, volume_fraction, volume (density means / integral), penalty (1e-3 x ||rho||),
            n_components, attached_fraction (connectivity of the pixel map); and (v2, on the evidence) heatconduction2d
            thermal_compliance, peak_temperature, beams2d compliance (FE solves whose direction follows from adding or
            removing material; v1 flagged them).
  label (v2): seir2 peak_day, pop_conservation_err; traffic2 max_density_err; molopt invalid (see LABEL).
Counts printed per family: true up/down lines of truth-applied unflagged questions without an existing line flag,
coupled metrics (the 'headline' set: not facets.DIRECT) and every metric ('all'): before, removed, left.
"""
import collections
import json
import os
import re
import sys

sys.path.insert(0, os.environ.get("CON1_LIB", os.path.dirname(os.path.abspath(__file__))))
import facets as F  # noqa: E402  (DIRECT)

# v2 (11-30, the coordinator's corrected criterion): a metric is flagged needs_solve only when its DIRECTION cannot be
# inferred from the printed information (unprinted inputs can flip the sign), judged per metric on the evidence of
# per_metric_evidence.py (arm D accuracy, 3-run stability, stage 1, TABLE, majority share; teacher accuracy and
# abstentions): photonics2d FDFD overlaps, the photonics transmissions / losses and the grid2op AC-flow / next-step
# metrics. EngiBench beams2d compliance and heatconduction2d thermal_compliance / peak_temperature are KEPT (arm D .93-1.00,
# teacher 7 of 7, TABLE .93-1.00: the direction follows from adding or removing material). v1 (commit cfcb474) also
# flagged those three.
# 'label': metrics whose up / down has no physical direction, flagged whatever the evidence: seir2 peak_day (argmax day
# index), seir2 pop_conservation_err and traffic2 max_density_err (float residuals, always 'same'), molopt invalid
# (0/1 flag, always 0 on an applied move), thermal2 temp_negativity (always 0), frame3d2 mechanism (0/1 flag). thermal2
# hotspot_node (a node index) carries make_line_flags.py's 'categorical' already.
SOLVE = {
    "grid2op": {"max_rho", "overload_sum", "n_overloaded", "blackout", "energy_cost", "operating_cost",
                "redispatch_cost", "redispatch_mw", "curtailed_mw", "served_load_mw"},
    "photonics": {"loss", "insertion_loss_db", "radiation_loss", "target_loss"},
    "engibench": {"overlap1", "overlap2", "total_overlap", "coupling_loss"},
}
KEEP = {
    "grid2op": {"step", "lines_out", "lines_unavailable", "storage_cost"},
    "photonics": {"fill_fraction", "n_islands", "min_feature_violations"},
    "engibench": {"material_fraction", "volume_fraction", "volume", "penalty", "n_components", "attached_fraction",
                  "compliance", "thermal_compliance", "peak_temperature", "structural_compliance"},
}
LABEL = {"seir2": {"peak_day", "pop_conservation_err"}, "traffic2": {"max_density_err"}, "molopt": {"invalid"},
         "thermal2": {"temp_negativity"}, "frame3d2": {"mechanism"}}
PHOT_T = re.compile(r"^T\d\d_\d+$")


def needs_solve(fam, metric):
    if fam == "photonics" and PHOT_T.match(metric):
        return True
    if metric in SOLVE.get(fam, ()):
        return True
    if fam in SOLVE and metric not in KEEP[fam]:
        raise SystemExit("no decision for %s metric %r: add it to SOLVE or KEEP" % (fam, metric))
    return False


def flag_of(fam, metric):
    if needs_solve(fam, metric):
        return "needs_solve"
    if metric in LABEL.get(fam, ()):
        return "label"
    return None


def tdir(b, a):
    return "same" if abs(a - b) <= max(1e-5 * abs(b), 1e-12) else ("up" if a > b else "down")


def num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def main():
    qp, qfp, lfp, out_s, out_m = sys.argv[1:6]
    qflag = {(l.split("\t")[0], int(l.split("\t")[1])) for l in open(qfp) if l.strip()}
    lflag = {(l.split("\t")[0], int(l.split("\t")[1]), l.split("\t")[2]) for l in open(lfp) if l.strip()}
    rows = []
    cnt = collections.defaultdict(collections.Counter)
    seen = collections.defaultdict(set)
    for l in open(qp, encoding="utf-8"):
        q = json.loads(l)
        f, g = q["variant"], q["group"]
        direct = F.DIRECT.get(f, set())
        for j, m in enumerate(q["moves"]):
            if m["verdict"] == "refused" or not m.get("metrics_after"):
                continue
            for k, b in q["metrics0"].items():
                a = m["metrics_after"].get(k)
                if not (num(a) and num(b)):
                    continue
                ns = flag_of(f, k)
                if ns:
                    rows.append((q["sid"], j, k, ns))
                    seen[f].add("%s (%s)" % (k, ns))
                if (q["sid"], j) in qflag or (q["sid"], j, k) in lflag or tdir(float(b), float(a)) == "same":
                    continue
                for s in (("all", "headline") if k not in direct else ("all",)):
                    cnt[(g, f)][s + "_before"] += 1
                    cnt[(g, f)][s + ("_removed" if ns else "_left")] += 1
    with open(out_s, "w") as fo:
        for r in rows:
            fo.write("%s\t%d\t%s\t%s\n" % r)
    with open(out_m, "w") as fo:
        fo.write(open(lfp).read())
        for r in rows:
            fo.write("%s\t%d\t%s\t%s\n" % r)
    print("needs_solve / label: %d metric lines -> %s; merged with %s -> %s" % (len(rows), out_s, lfp, out_m))
    for f in sorted(seen):
        print("  %-10s flagged metrics: %s" % (f, ", ".join(sorted(seen[f]))))
    print("true up/down lines, truth-applied unflagged questions, no existing line flag: before / flagged / left")
    print("  %-15s %-11s | %-26s | %-26s" % ("group", "family", "headline (coupled metrics)", "all metrics"))
    tot = collections.defaultdict(collections.Counter)
    for (g, f), c in sorted(cnt.items()):
        print("  %-15s %-11s | %5d / %5d / %5d       | %5d / %5d / %5d" % (
            g, f, c["headline_before"], c["headline_removed"], c["headline_left"], c["all_before"], c["all_removed"],
            c["all_left"]))
        tot[g].update(c)
    for g, c in sorted(tot.items()):
        print("  %-15s %-11s | %5d / %5d / %5d       | %5d / %5d / %5d" % (
            g, "ALL", c["headline_before"], c["headline_removed"], c["headline_left"], c["all_before"],
            c["all_removed"], c["all_left"]))
    print("MAKE_SOLVE_FLAGS_DONE")


if __name__ == "__main__":
    main()
