"""Where a generation phase's wall time goes, from the session logs of one update (reads only).
usage: gen_read.py LABEL STEP_DIR [LEARNER_MODEL] [timeline]"""
import glob, json, os, sys, statistics as st
from datetime import datetime

label, d = sys.argv[1], sys.argv[2]
learner = sys.argv[3] if len(sys.argv) > 3 else "b1_learner"
timeline = len(sys.argv) > 4
q = lambda v, p: (sorted(v)[min(len(v) - 1, int(p * len(v)))] if v else float("nan"))
SOLVE = ("solve", "divergence", "archive")
S = []
for f in sorted(glob.glob(os.path.join(d, "*.jsonl"))):
    L = [json.loads(l) for l in open(f)]
    h, ft = L[0], L[-1]
    if ft.get("type") != "footer":
        continue
    t0 = datetime.fromisoformat(h["created"]).timestamp()
    at = int((h.get("branch") or {}).get("at_decision") or 0); D = [r for r in L if r.get("type") == "decision" and int(r.get("t", 0)) >= at]
    dd = []
    for r in D:
        res = ((r.get("node") or {}).get("result") or {})
        nat = ((res.get("diagnostics") or {}).get("native") or {})
        o = r.get("outcome") or {}
        dd.append({"wall": float(r["wall_s"]), "lat": float(r["reply"].get("latency_s") or 0.0),
                   "p": int(r["reply"].get("prompt_tokens") or 0), "th": int(r["reply"].get("think_tokens") or 0),
                   "an": int(r["reply"].get("answer_tokens") or 0), "kind": o.get("kind"), "charged": int(o.get("charged") or 0),
                   "sv": float(res.get("solver_seconds") or 0.0) if o.get("kind") in SOLVE else 0.0,
                   "cpu": float(nat.get("cpu_s") or 0.0) if o.get("kind") in SOLVE and isinstance(nat, dict) else None,
                   "fail": res.get("failure") if o.get("kind") in SOLVE else None})
    S.append({"fam": h.get("family"), "t0": t0, "W": float(ft["wall_s"]), "mtime": os.path.getmtime(f), "D": dd})
print("== %s: %s, %d sessions with a footer" % (label, d, len(S)))
T0 = min(s["t0"] for s in S)
TE = max(s["t0"] + s["W"] for s in S)
print("first open %s, last open +%.0f s, last end +%.0f s, last file mtime +%.0f s" % (
    datetime.fromtimestamp(T0).strftime("%H:%M:%S"), max(s["t0"] for s in S) - T0, TE - T0, max(s["mtime"] for s in S) - T0))
fams = sorted(set(s["fam"] for s in S))
print("family sessions dec/sess calls/sess solves/sess | prompt think answer tok/dec | latency s/dec mean med p90 | out tok/s per request med "
      "| W med p90 | per session s: LLM solver before-1st-request between-minus-solver after-last | solver wall s/solve med p90 max (cpu_s med; failures)")
for fam in fams + ["ALL"]:
    X = [s for s in S if fam == "ALL" or s["fam"] == fam]
    Dd = [x for s in X for x in s["D"]]
    n, ns = max(1, len(Dd)), max(1, len(X))
    lat = [x["lat"] for x in Dd]
    rate = [(x["th"] + x["an"]) / x["lat"] for x in Dd if x["lat"] > 0]
    W = [s["W"] for s in X]
    llm = sum(lat)
    sv = [x["sv"] for x in Dd if x["kind"] in SOLVE]
    cpu = [x["cpu"] for x in Dd if x["cpu"]]
    fails = sum(1 for x in Dd if x["fail"])
    pre = sum(s["D"][0]["wall"] - s["D"][0]["lat"] - s["D"][0]["sv"] for s in X if s["D"])
    btw = sum(s["D"][i]["wall"] - s["D"][i - 1]["wall"] - s["D"][i]["lat"] - s["D"][i]["sv"] for s in X for i in range(1, len(s["D"])))
    aft = sum(s["W"] - s["D"][-1]["wall"] for s in X if s["D"])
    print("%s %d %.2f %.2f %.2f | %.0f %.0f %.0f | %.1f %.1f %.1f | %.1f | %.0f %.0f | %.0f %.0f %.0f %.0f %.0f | %.1f %.1f %.1f (%.1f; %d of %d)" % (
        fam, len(X), len(Dd) / ns, sum(x["charged"] for x in Dd) / ns, len(sv) / ns,
        sum(x["p"] for x in Dd) / n, sum(x["th"] for x in Dd) / n, sum(x["an"] for x in Dd) / n,
        llm / n, q(lat, .5), q(lat, .9), q(rate, .5), q(W, .5), q(W, .9),
        llm / ns, sum(sv) / ns, pre / ns, btw / ns, aft / ns,
        q(sv, .5), q(sv, .9), max(sv) if sv else float("nan"), q(cpu, .5), fails, len(sv)))
    if fam == "ALL":
        print("sums over sessions (s): open %.0f = LLM latency %.0f + solver wall %.0f + before first request %.0f + between %.0f + after last decision %.0f; "
              "decisions %d, solves %d, output tokens %d, prompt tokens %d, solver cpu_s %.0f" % (
                  sum(W), llm, sum(sv), pre, btw, aft, len(Dd), len(sv), sum(x["th"] + x["an"] for x in Dd), sum(x["p"] for x in Dd), sum(cpu)))
ev_req, ev_open, ev_sv = [], [], []
for s in S:
    ev_open.append((s["t0"] - T0, s["t0"] + s["W"] - T0))
    for x in s["D"]:
        e = s["t0"] + x["wall"] - T0
        if x["sv"] > 0:
            ev_sv.append((e - x["sv"], e))
        ev_req.append((e - x["sv"] - x["lat"], e - x["sv"]))
rows, t = [], 0.0
while t <= TE - T0 + 10:
    rows.append((t, sum(1 for a, b in ev_open if a <= t < b), sum(1 for a, b in ev_req if a <= t < b), sum(1 for a, b in ev_sv if a <= t < b)))
    t += 10.0
if timeline:
    print("t(s)  sessions_open  requests_in_flight  solves_in_progress  neither")
    step = max(1, len(rows) // 38)
    for i in range(0, len(rows), step):
        print("%5.0f %5d %5d %5d %5d" % (rows[i][0], rows[i][1], rows[i][2], rows[i][3], rows[i][1] - rows[i][2] - rows[i][3]))
act = [r for r in rows if r[1] > 0]
print("means over the open window (%.0f s): sessions open %.0f, requests in flight %.0f, solves in progress %.0f; peaks: requests %d, solves %d" % (
    TE - T0, st.mean(r[1] for r in act), st.mean(r[2] for r in act), st.mean(r[3] for r in act), max(r[2] for r in rows), max(r[3] for r in rows)))
lr = max(b for a, b in ev_req)
print("last request ends +%.0f s; last solve ends +%.0f s; last session ends +%.0f s" % (lr, max([b for a, b in ev_sv] or [0]), TE - T0))
for lo, hi in ((0, 120), (120, 300), (300, 480), (480, 9999)):
    w = [r for r in rows if lo <= r[0] < hi and r[1] > 0]
    if w:
        print("  window %d-%d s: requests in flight mean %.0f, solves in progress mean %.0f, sessions open mean %.0f" % (
            lo, min(hi, int(TE - T0)), st.mean(r[2] for r in w), st.mean(r[3] for r in w), st.mean(r[1] for r in w)))
en = sorted(s["t0"] + s["W"] - T0 for s in S)
print("ends: 10%% by +%.0f s, 50%% by +%.0f s, 90%% by +%.0f s, 99%% by +%.0f s, last +%.0f s" % (q(en, .1), q(en, .5), q(en, .9), q(en, .99), en[-1]))
