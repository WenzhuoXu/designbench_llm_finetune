"""Session states over one generation phase, from the session logs (reads only).
A session of the agent loop (dopt_rl/agent_loop.py _session) goes: open -> [request (latency_s) -> step op on its harness
worker: wait for the worker, then the solve (solver_seconds)] x decisions -> end op (wait + write). The decision record's
wall_s is the Episode clock when the step op finishes; the request starts when the previous op returns (no await between).
usage: timeline.py LABEL STEP_DIR [rows]"""
import glob, json, os, sys, statistics as st
from datetime import datetime
label, d = sys.argv[1], sys.argv[2]
SOLVE = ("solve", "divergence", "archive")
req, wq, sol, endw, opn = [], [], [], [], []
tot = {"req": 0.0, "wq": 0.0, "sol": 0.0, "end": 0.0, "open": 0.0}
fam_tot = {}
T0 = None
S = []
for f in glob.glob(os.path.join(d, "*.jsonl")):
    L = [json.loads(l) for l in open(f)]
    h, ft = L[0], L[-1]
    if ft.get("type") != "footer":
        continue
    at = int((h.get("branch") or {}).get("at_decision") or 0)
    D = [r for r in L if r.get("type") == "decision" and int(r.get("t", 0)) >= at]
    S.append((h["family"], datetime.fromisoformat(h["created"]).timestamp(), float(ft["wall_s"]), D))
T0 = min(s[1] for s in S)
for fam, t0, W, D in S:
    a = t0 - T0
    prev = 0.0
    ft_ = fam_tot.setdefault(fam, {"n": 0, "req": 0.0, "wq": 0.0, "sol": 0.0, "end": 0.0, "open": 0.0, "wq_list": []})
    ft_["n"] += 1
    for r in D:
        res = ((r.get("node") or {}).get("result") or {})
        sv = float(res.get("solver_seconds") or 0.0) if (r.get("outcome") or {}).get("kind") in SOLVE else 0.0
        lat, w = float(r["reply"].get("latency_s") or 0.0), float(r["wall_s"])
        q = max(0.0, w - prev - lat - sv)
        req.append((a + prev, a + prev + lat)); wq.append((a + prev + lat, a + w - sv)); sol.append((a + w - sv, a + w))
        for k, v in (("req", lat), ("wq", q), ("sol", sv)):
            tot[k] += v; ft_[k] += v
        ft_["wq_list"].append(q)
        prev = w
    endw.append((a + prev, a + W)); tot["end"] += W - prev; ft_["end"] += W - prev
    opn.append((a, a + W)); tot["open"] += W; ft_["open"] += W
TE = max(b for a, b in opn)
print("== %s: %d sessions; phase window by the session logs %.0f s" % (label, len(S), TE))
print("session-seconds: open %.0f = in a model request %.0f (%.0f%%) + waiting for the harness worker before a step %.0f (%.0f%%) + solving %.0f (%.0f%%) + end op wait %.0f (%.0f%%)" % (
    tot["open"], tot["req"], 100 * tot["req"] / tot["open"], tot["wq"], 100 * tot["wq"] / tot["open"], tot["sol"], 100 * tot["sol"] / tot["open"],
    tot["end"], 100 * tot["end"] / tot["open"]))
qq = lambda v, p: sorted(v)[min(len(v) - 1, int(p * len(v)))] if v else float("nan")
for fam, x in sorted(fam_tot.items()):
    print("  %s: %d sessions; per session s: request %.0f, wait for worker %.0f, solve %.0f, end wait %.0f; wait per step med %.0f p90 %.0f max %.0f" % (
        fam, x["n"], x["req"] / x["n"], x["wq"] / x["n"], x["sol"] / x["n"], x["end"] / x["n"], qq(x["wq_list"], .5), qq(x["wq_list"], .9), max(x["wq_list"])))
cnt = lambda ev, t: sum(1 for a, b in ev if a <= t < b)
rows, t = [], 0.0
while t <= TE + 10:
    rows.append((t, cnt(opn, t), cnt(req, t), cnt(wq, t), cnt(sol, t), cnt(endw, t)))
    t += 10.0
if len(sys.argv) > 3:
    print("t(s) open in_request waiting_for_worker solving end_wait")
    for i in range(0, len(rows), 3):
        print("%5.0f %4d %4d %4d %4d %4d" % rows[i])
for lo, hi in ((0, 60), (60, 120), (120, 240), (240, 360), (360, 480), (480, 600), (600, 9999)):
    w = [r for r in rows if lo <= r[0] < hi and r[1] > 0]
    if w:
        print("  %3d-%3.0f s: open %.0f, in a request %.0f, waiting for a worker %.0f, solving %.0f, end wait %.0f" % (
            lo, min(hi, TE), st.mean(r[1] for r in w), st.mean(r[2] for r in w), st.mean(r[3] for r in w), st.mean(r[4] for r in w), st.mean(r[5] for r in w)))
act = [r for r in rows if r[1] > 0]
print("  whole window: in a request mean %.0f (peak %d), solving mean %.0f (peak %d), waiting for a worker mean %.0f (peak %d)" % (
    st.mean(r[2] for r in act), max(r[2] for r in rows), st.mean(r[4] for r in act), max(r[4] for r in rows), st.mean(r[3] for r in act), max(r[3] for r in rows)))
print("  last request ends +%.0f s; last solve ends +%.0f s; last session ends +%.0f s; first solve starts +%.0f s" % (
    max(b for a, b in req), max(b for a, b in sol), TE, min(a for a, b in sol if b > a)))
