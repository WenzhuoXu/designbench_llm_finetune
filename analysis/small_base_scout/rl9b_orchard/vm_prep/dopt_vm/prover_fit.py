"""Prover value table and alpha_mu per family and head (P7 prover continuation; coordinator 12-09 item 3). verl python.

  python -m dopt_vm.prover_fit --prover <dir>[,<dir>...] --vf <V_F_v4 dir> [--report <fit_report.md>] [--work work.jsonl]

Inputs: the prover runner outputs (dopt_vm/prover.py; every prover_*.jsonl under the given directories, deduplicated by
log key) and S_fit per family and head from the V_F v4 reports. Values in S_fit,{F,head} units.

Per sibling: session reward R = sum of w(c) r_c over the sibling's decisions from the shared start to the evaluated state
(repair head: up to the first feasible design); V_mu = prover value of that state (improve head: every reward of the
continuation; repair head: up to first feasibility, 0 when the state is already feasible); Q_mu = R + V_mu.
Sibling group = one GPG group (rl: stage | step | restored start; state = the session's end state) or one hzn start
(state = s_1, the sibling's state after its call-1 decisions). Head = phase of the shared start.
  spread    sqrt(sum (Q - group mean)^2 / sum (R - group mean)^2), pooled over groups
  reorder   share of groups with a sibling pair that R orders one way and Q the other (|dR|, |dQ| > 1e-9)
  equal-R   share of sibling pairs with equal R (|dR| <= 1e-9) whose V_mu differ by more than 2 standard errors of the
            paired difference over the K common-random-number continuations
alpha_mu (P7): slope of realized learner-continued return differences on prover-value differences within sibling groups
where realized returns exist (the prover value is not fitted on any group, so every group is left out), both over the
same calls after the evaluated state, head = phase of the evaluated state:
  R  rl siblings whose sessions reached the end of the episode, state after the sibling's first charged decision;
     y = realized return over the next n = min(20, calls left) calls, g = V_mu over those n calls
  H  hzn siblings at s_1; y = mean over the 3 cs3 continuations of the realized return over its calls (span_m <= 9),
     g = mean over m of V_mu over its first span_m calls
se clustered by start (CR1; fit4.slope_cl); alpha_mu by fit4.choose_alpha (coordinator 12-09 amendments): R or H is
eligible only with at least 30 start states behind it, otherwise treated as absent; both eligible with slopes of
opposite sign -> 0; both eligible with the same sign -> clip(b - se, 0, 1) of the one with the smaller se; one eligible
-> its clip(b - se, 0, 1); none -> 0. The report also lists the heads whose alpha_mu differs from the earlier rule
(the smaller-se estimate whatever its start count, no sign check) on the same data.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import time
from collections import defaultdict
from itertools import combinations

import numpy as np

from dopt_vm.fit4 import MIN_STARTS, choose_alpha, slope_cl

HEADS = ("repair", "improve")
EPS = 1e-9


def load_prover(dirs):
    out = {}
    for d in dirs:
        for f in sorted(glob.glob(os.path.join(d, "**", "prover_*.jsonl"), recursive=True)):
            for l in open(f):
                try:
                    o = json.loads(l)
                except json.JSONDecodeError:
                    continue
                if "err" not in o and "evals" in o:
                    out[o["key"]] = o
    return out


def seeds(ev, head, span=None):
    """Per-seed prover value of an evaluated state for `head` (first `span` calls when given)."""
    pv = ev["prover"]
    if pv["n"] == 0 or not pv["f"]:
        return np.zeros(1)
    if head == "repair" and ev["eval_phase"] == "improve":
        return np.zeros(len(pv["f"]))
    a = np.asarray(pv["f"] if head == "improve" else pv["t"], np.float64)
    if span is not None:
        a = a[:, :max(0, int(span))]
    return a.sum(axis=1)


def sess(ev, head):
    return ev["session_t"] if head == "repair" else ev["session_f"]


def table(P, S):
    groups = defaultdict(list)
    for o in P.values():
        where = "s1" if o["kind"] == "hzn" else "end"
        ev = next((e for e in o["evals"] if e["where"] == where), None)
        if ev is not None:
            groups[(o["family"], o["group"], o["start_phase"])].append((o, ev))
    res = {}
    for (fam, g, head), sib in groups.items():
        if len(sib) < 2:
            continue
        s = S[(fam, head)]
        R = np.array([sess(ev, head) for _, ev in sib]) / s
        VK = [seeds(ev, head) / s for _, ev in sib]
        V = np.array([v.mean() for v in VK])
        Q = R + V
        st = res.setdefault((fam, head), {"groups": 0, "sibs": 0, "ssq": 0.0, "ssr": 0.0, "reord": 0, "eq_pairs": 0,
                                           "eq_sep": 0, "rl": 0, "hzn": 0})
        st["groups"] += 1
        st["sibs"] += len(sib)
        st["hzn" if sib[0][0]["kind"] == "hzn" else "rl"] += 1
        st["ssq"] += float(((Q - Q.mean()) ** 2).sum())
        st["ssr"] += float(((R - R.mean()) ** 2).sum())
        bad = False
        for i, j in combinations(range(len(sib)), 2):
            dr, dq = R[i] - R[j], Q[i] - Q[j]
            if abs(dr) > EPS and abs(dq) > EPS and np.sign(dr) != np.sign(dq):
                bad = True
            if abs(dr) <= EPS:
                st["eq_pairs"] += 1
                a, b = VK[i], VK[j]
                if len(a) == len(b) and len(a) > 1:
                    d = a - b
                    se = d.std(ddof=1) / np.sqrt(len(d))
                    if abs(d.mean()) > max(2 * se, EPS):
                        st["eq_sep"] += 1
                elif abs(V[i] - V[j]) > EPS:
                    st["eq_sep"] += 1
        st["reord"] += int(bad)
    return res


def alpha_mu(P, S):
    est = defaultdict(lambda: {"R": ([], [], [], []), "H": ([], [], [], [])})
    for o in P.values():
        fam = o["family"]
        for ev in o["evals"]:
            if not ev.get("real"):
                continue
            head = ev["eval_phase"]
            s = S[(fam, head)]
            q = "t" if head == "repair" else "f"
            if ev["where"] == "post1":
                y = ev["real"][0][q]
                g = float(seeds(ev, head).mean())
                nm = "R"
            elif ev["where"] == "s1":
                y = float(np.mean([x[q] for x in ev["real"]]))
                g = float(np.mean([seeds(ev, head, span=x["span"]).mean() for x in ev["real"]]))
                nm = "H"
            else:
                continue
            Y, G, K, C = est[(fam, head)][nm]
            Y.append(y / s); G.append(g / s); K.append(o["group"]); C.append(o["fkey"])
    out = {}
    for key, e in est.items():
        st = {nm: slope_cl(np.asarray(y), np.asarray(g), k, c) for nm, (y, g, k, c) in e.items()}
        cand = [(v["se"], nm, v["alpha"]) for nm, v in st.items() if "se" in v]
        _se, which0, a0 = min(cand) if cand else (None, "none", 0.0)
        a, which = choose_alpha(st)
        out[key] = {"R": st["R"], "H": st["H"], "alpha_mu": float(a), "from": which,
                    "alpha_mu_prev_rule": float(a0), "from_prev_rule": which0}
    return out


def timing(P):
    t = defaultdict(lambda: [0.0, 0, 0, 0])
    st = defaultdict(lambda: defaultdict(int))
    ub = defaultdict(list)
    ul = defaultdict(list)
    for o in P.values():
        x = t[o["family"]]
        x[0] += o["secs"]
        x[1] += int(sum(sum(ev["prover"]["used"]) for ev in o["evals"]))
        x[2] += 1
        x[3] += len(o["evals"])
        for ev in o["evals"]:
            pv = ev["prover"]
            if pv["n"] > 0:
                st[o["family"]][pv.get("start") or "-"] += 1
                ub[o["family"]] += list(pv.get("u_b") or [])
                ul[o["family"]] += list(pv.get("u_l") or [])
    return {f: {"logs": n, "states": ns, "calls": c, "cpu_s": round(s, 1), "s_per_call": round(s / max(c, 1), 3),
                "s_per_state": round(s / max(ns, 1), 1), "start": dict(st[f]),
                "u_b": float(np.mean(ub[f])) if ub[f] else 0.0, "u_l": float(np.mean(ul[f])) if ul[f] else 0.0,
                "restart_share": float(np.mean([v > 0 for v in ul[f]])) if ul[f] else 0.0}
            for f, (s, c, n, ns) in sorted(t.items())}


def render(tb, al, tm, tot):
    f3 = lambda x, k: (f"{x[k]:.3f}" if k in x else "-")
    sl = lambda x: (f"{x['slope']:.2f} ({x['se']:.2f})" if "se" in x else (f"{x['slope']:.2f}" if "slope" in x else "-"))
    cov = ", ".join(f"{f} {tm.get(f, {}).get('logs', 0):,}" + (f" of {tot[f]:,}" if tot else "")
                    for f in ("T1", "T2", "T3", "T4"))
    L = ["", "## Prover continuation (P7 item, owner approved 12-09 17:2x; dopt_vm/prover.py, prover_fit.py)", "",
         "K = 8 greedy continuations (dopt/comparators.py run_greedy) per state, n = min(20, calls left) calls, common "
         "random numbers per start; no witness read. Units S_fit,{F,head}; head = phase of the siblings' shared start. "
         f"Logs evaluated: {cov}.", "",
         "| family | head | sibling groups (rl, hzn) | siblings | spread Q_mu / spread R | groups reordered | "
         "equal-R pairs separated | alpha_mu (from) |", "|---|---|---|---|---|---|---|---|"]
    for fam in ("T1", "T2", "T3", "T4"):
        for h in HEADS:
            st = tb.get((fam, h))
            alm = al.get((fam, h), {"alpha_mu": 0.0, "from": "none"})
            if not st:
                L.append(f"| {fam} | {h} | 0 | 0 | - | - | - | {alm['alpha_mu']:.3f} ({alm['from']}) |")
                continue
            sp = f"{np.sqrt(st['ssq'] / st['ssr']):.2f}" if st["ssr"] > 0 else ("inf" if st["ssq"] > 0 else "-")
            eq = f"{st['eq_sep'] / st['eq_pairs']:.3f} of {st['eq_pairs']:,}" if st["eq_pairs"] else "- of 0"
            L.append(f"| {fam} | {h} | {st['groups']:,} ({st['rl']:,}, {st['hzn']:,}) | {st['sibs']:,} | {sp} | "
                     f"{st['reord'] / st['groups']:.3f} | {eq} | {alm['alpha_mu']:.3f} ({alm['from']}) |")
    ch = [f"{f} {h} {x['alpha_mu_prev_rule']:.3f} ({x['from_prev_rule']}) -> {x['alpha_mu']:.3f} ({x['from']})"
          for (f, h), x in sorted(al.items()) if abs(x["alpha_mu_prev_rule"] - x["alpha_mu"]) > 1e-12]
    L += ["", f"alpha_mu rule (coordinator 12-09 amendments): R or H eligible only with >= {MIN_STARTS} start states; "
          "both eligible with opposite slope signs -> 0 (R/H sign); same sign -> the smaller-se estimate; one eligible "
          "-> it; none -> 0. Heads whose alpha_mu differs from the earlier rule (smaller se whatever the start count, no "
          "sign check) on the same data: " + ("; ".join(ch) if ch else "none") + "."]
    L += ["", "alpha_mu estimates (head = phase of the evaluated state; rows = siblings in groups of >= 2; se clustered "
          "by start):", "",
          "| family | head | R rows (groups, starts) | R EV | R slope (se) | H rows (groups, starts) | H EV | H slope (se) |",
          "|---|---|---|---|---|---|---|---|"]
    for fam in ("T1", "T2", "T3", "T4"):
        for h in HEADS:
            x = al.get((fam, h))
            if not x:
                L.append(f"| {fam} | {h} | 0 | - | - | 0 | - | - |")
                continue
            R, H = x["R"], x["H"]
            L.append(f"| {fam} | {h} | {R.get('rows', 0):,} ({R.get('groups', 0):,}, {R.get('clusters', 0):,}) | "
                     f"{f3(R, 'ev')} | {sl(R)} | {H.get('rows', 0):,} ({H.get('groups', 0):,}, "
                     f"{H.get('clusters', 0):,}) | {f3(H, 'ev')} | {sl(H)} |")
    L += ["", "Runner cost (CPU seconds per log, including restore, reward replay and K continuations; one process "
          "per log):", "", "| family | logs | states | solver calls | s per call | s per state |", "|---|---|---|---|---|---|"]
    for f, x in tm.items():
        L.append(f"| {f} | {x['logs']:,} | {x['states']:,} | {x['calls']:,} | {x['s_per_call']} | {x['s_per_state']} |")
    L += ["", "Start node (states with calls left): current = the node the session's last node-producing decision created "
          "or revisited; leader_divergence / leader_no_node = the fallbacks. Calls per continuation in the start basin "
          "(u_b) and after the one restart from the leader (u_l); restarted = share of continuations that restarted:", "",
          "| family | current | leader_divergence | leader_no_node | mean u_b | mean u_l | restarted |",
          "|---|---|---|---|---|---|---|"]
    for f, x in tm.items():
        s_ = x["start"]
        L.append(f"| {f} | {s_.get('current', 0):,} | {s_.get('leader_divergence', 0):,} | {s_.get('leader_no_node', 0):,} | "
                 f"{x['u_b']:.1f} | {x['u_l']:.1f} | {x['restart_share']:.3f} |")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prover", required=True)
    ap.add_argument("--vf", required=True)
    ap.add_argument("--report", default="")
    ap.add_argument("--work", default="", help="work.jsonl, to state coverage per family")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    P = load_prover(a.prover.split(","))
    S = {}
    for f in glob.glob(os.path.join(a.vf, "T?_*_report.json")):
        r = json.load(open(f))
        S[(r["family"], r["phase"])] = float(r["S_fit"])
    tb = table(P, S)
    al = alpha_mu(P, S)
    tm = timing(P)
    tot = defaultdict(int)
    cov = {}                                     # units with a result / units in work.jsonl, per kind | family
    if a.work:
        for l in open(a.work):
            x = json.loads(l)
            tot[x["family"]] += 1
            c = cov.setdefault(f"{x['kind']}|{x['family']}", {"done": 0, "total": 0})
            c["total"] += 1
            c["done"] += int(x["key"] in P)
    txt = render(tb, al, tm, tot)
    if cov:
        t1 = cov.get("rl|T1", {"done": 0, "total": 0})
        txt += (f"\nrl T1 units in this report: {t1['done']:,} of {t1['total']:,} (written "
                f"{time.strftime('%Y-%m-%dT%H:%M:%S')}; units run in hashed-group order, so a part is a group-random subset).\n")
    print(txt)
    outj = a.out or os.path.join(a.prover.split(",")[0], "prover_report.json")
    rep = {"table": {f"{k[0]}|{k[1]}": v for k, v in tb.items()},
           "alpha_mu": {f"{k[0]}|{k[1]}": v for k, v in al.items()}, "timing": tm,
           "S_fit": {f"{k[0]}|{k[1]}": v for k, v in S.items()},
           "coverage": cov, "T1_units": cov.get("rl|T1"), "written": time.strftime("%Y-%m-%dT%H:%M:%S")}
    with open(outj + ".tmp", "w") as f:          # temp name + rename: the stage copies this file at its first start
        json.dump(rep, f, indent=1)
    os.replace(outj + ".tmp", outj)
    if a.report:
        base = open(a.report).read().split("\n## Prover continuation")[0].rstrip("\n") + "\n"
        tmp = a.report + ".tmp"
        open(tmp, "w").write(base + txt)
        os.replace(tmp, a.report)


if __name__ == "__main__":
    main()
