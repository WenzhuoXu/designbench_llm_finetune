"""lab27 interim report (coordinator 12-11 14:20). Read-only on lab27/run: complete states, wins, margins, how the
claim order selected the complete subset, pace per site from the done markers, projected end."""
import argparse
import collections
import glob
import json
import os
import statistics
import time

ap = argparse.ArgumentParser()
ap.add_argument("--lab", required=True)
ap.add_argument("--score", required=True)
ap.add_argument("--t0", type=float, required=True)
a = ap.parse_args()
L = a.lab
S = [json.loads(l) for l in open(os.path.join(L, "states_lab27.jsonl"), encoding="utf-8") if l.strip()]
SI = {e["sid"]: e for e in S}
R = [json.loads(l) for l in open(os.path.join(a.score, "states_scored.jsonl"), encoding="utf-8") if l.strip()]
CS = set(r["sid"] for r in R)
src = {}
for l in open(os.path.join(a.score, "continuations.jsonl"), encoding="utf-8"):
    c = json.loads(l)
    if c.get("actor") == "g27" and c.get("path"):
        src.setdefault(c["sid"], set()).add("drc" if "/run_drc/" in c["path"] else "orchard")


def binr(x):
    x = int(x)
    return "06-10" if x <= 10 else "11-20" if x <= 20 else "21-30" if x <= 30 else "31-39"


def kind(e):
    return "hzn1" if e.get("hzn1") else "fresh"


def quart(v):
    if not v:
        return "n/a"
    s = sorted(v)
    n = len(s)
    q = lambda p: s[min(n - 1, int(p * n))]
    return (f"q25 {q(.25):+.4f}  median {statistics.median(s):+.4f}  q75 {q(.75):+.4f}  "
            f"(n {n}; min {s[0]:+.4f}, max {s[-1]:+.4f})")


out = []
P = out.append
P(f"# lab27 interim score, snapshot {time.strftime('%F %T', time.localtime(a.t0))}")
P("Interim count on a non-random subset: the states complete at the snapshot, selected by the claim order (below). "
  "U is computed with the old T3/T4 references; lab27 rows are re-scored once those references are rebuilt.")
P("")
P("## states complete / total")
for name, f in (("family", lambda e: e["family_id"]), ("kind", kind),
                ("calls left", lambda e: binr(e["remaining"])),
                ("family x calls left", lambda e: f"{e['family_id']} {binr(e['remaining'])}"),
                ("stratum", lambda e: e.get("stratum"))):
    tot = collections.Counter(f(e) for e in S)
    com = collections.Counter(f(SI[s]) for s in CS)
    P(f"- {name}: " + "; ".join(f"{k} {com.get(k, 0)}/{tot[k]}" for k in sorted(tot, key=str)))
P(f"- all: {len(CS)}/{len(S)}")
P("")
P("## wins and margins (win: a 27B continuation's U above every cs3 sibling's U; margin = best 27B U - best cs3 U)")
for fam in ("all", "T3", "T4"):
    Q = [r for r in R if fam == "all" or r["family"] == fam]
    if not Q:
        continue
    W = [r for r in Q if r["win"]]
    m = [max(r["U_g27"]) - max(r["U_cs3"]) for r in Q]
    tie = sum(1 for x in m if abs(x) <= 1e-12)
    zero = sum(1 for r in Q if max(r["U_g27"]) <= 1e-12 and max(r["U_cs3"]) <= 1e-12)
    P(f"- {fam}: states {len(Q)}, wins {len(W)} ({len(W) / len(Q):.3f}), ties {tie} (no continuation gained: {zero}), "
      f"cs3 any gain {sum(r['any_gain_cs3'] for r in Q) / len(Q):.3f}, "
      f"27B any gain {sum(r['any_gain_g27'] for r in Q) / len(Q):.3f}")
    P(f"  margin over all complete states: {quart(m)}")
    if W:
        P(f"  margin over wins: {quart([r['margin_U'] for r in W])}")
    if fam != "all":
        for b in ("06-10", "11-20", "21-30", "31-39"):
            Qb = [r for r in Q if binr(r["remaining0"]) == b]
            if Qb:
                mb = [max(r["U_g27"]) - max(r["U_cs3"]) for r in Qb]
                nw = sum(1 for r in Qb if r["win"])
                P(f"  calls left {b}: states {len(Qb)}, wins {nw} ({nw / len(Qb):.3f}), "
                  f"median margin {statistics.median(mb):+.4f}")
P("")
P("## how the complete states were selected")
P("States are claimed in the order of their 'order' field. drc runs g27 only, ascending from order 0; Orchard "
  "(run/ORDER_REVERSE) runs g27 and cs3 descending from the last order; cs3 runs only on Orchard; hzn1 states take "
  "their three cs3 siblings from stored paths and need only the two 27B units.")
done_units = {}
for p in glob.glob(os.path.join(L, "run", "done", "*.json")):
    try:
        with open(p, encoding="utf-8") as fh:
            d = json.load(fh)
    except Exception:
        continue
    done_units[os.path.basename(p)[:-5]] = d
n = len(S)
rows = collections.defaultdict(lambda: [0, 0, 0, 0, 0, 0, 0])
for e in S:
    k = int(e["order"]) * 10 // n
    rows[k][0] += 1
    rows[k][1] += e["sid"] in CS
    rows[k][2] += sum(f"{e['sid']}__g27_{j}" in done_units for j in (0, 1))
    rows[k][3] += sum(f"{e['sid']}__cs3_{j}" in done_units for j in (1, 2, 3))
    rows[k][4] += bool(e.get("hzn1"))
    rows[k][5] += e["family_id"] == "T3"
    rows[k][6] += (e["sid"] in CS) and e["family_id"] == "T3"
P("| order decile | states | complete | g27 units done | cs3 units done | hzn1 states | T3 states | T3 complete |")
P("|---|---|---|---|---|---|---|---|")
for k in sorted(rows):
    lo, hi = k * n // 10, (k + 1) * n // 10 - 1
    P(f"| {lo}-{hi} | " + " | ".join(str(x) for x in rows[k]) + " |")
sc = collections.Counter("+".join(sorted(src.get(s, {"none"}))) for s in CS)
P("- 27B source of the complete states: " + ", ".join(f"{k} {v}" for k, v in sorted(sc.items())))
co = sorted(int(SI[s]["order"]) for s in CS)
if co:
    P(f"- order of the complete states: min {co[0]}, median {co[len(co) // 2]}, max {co[-1]}")
P("")
P("## pace (done markers in lab27/run/done; drc markers arrive through the 30-min sync)")
t0 = a.t0
site = lambda d: "drc" if "drc-" in str(d.get("attempt_end") or d.get("attempt") or "") else "orchard"
role = lambda u: u.split("__")[1].split("_")[0]
fails = sum(1 for d in done_units.values() if d.get("final_fail"))
last_drc = max((float(d["end"]) for d in done_units.values() if d.get("end") and site(d) == "drc"), default=t0)
cnt = collections.Counter()
for u, d in done_units.items():
    if not d.get("end"):
        continue
    e, s = float(d["end"]), site(d)
    tend = last_drc if s == "drc" else t0
    if tend - 7200 < e <= tend:
        cnt[(s, role(u))] += 1
left = {"g27": 1600 - sum(1 for u in done_units if role(u) == "g27"),
        "cs3": 2331 - sum(1 for u in done_units if role(u) == "cs3")}
for k in sorted(cnt):
    P(f"- {k[0]} {k[1]}: {cnt[k] / 2:.1f} units/h over the last 2 h")
P(f"- drc window ends at its last synced marker {time.strftime('%H:%M', time.localtime(last_drc))}; "
  f"Orchard window ends at the snapshot")
P(f"- done markers {len(done_units)} (final fails {fails}); left g27 {left['g27']}, cs3 {left['cs3']}")
r = {ro: sum(v for (s, rr), v in cnt.items() if rr == ro) / 2.0 for ro in ("g27", "cs3")}
for ro in ("g27", "cs3"):
    if r[ro] > 0:
        P(f"- {ro}: {r[ro]:.1f} units/h -> left in {left[ro] / r[ro]:.1f} h, "
          f"end {time.strftime('%m-%d %H:%M', time.localtime(t0 + 3600 * left[ro] / r[ro]))}")
tr = r["g27"] + r["cs3"]
if tr > 0:
    tl = left["g27"] + left["cs3"]
    P(f"- all units: {tr:.1f} units/h -> {tl} left in {tl / tr:.1f} h, "
      f"end {time.strftime('%m-%d %H:%M', time.localtime(t0 + 3600 * tl / tr))}")
print("\n".join(out))
