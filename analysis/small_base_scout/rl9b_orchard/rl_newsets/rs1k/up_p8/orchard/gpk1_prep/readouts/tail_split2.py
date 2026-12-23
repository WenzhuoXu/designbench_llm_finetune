"""tail_split2.py STEP_DIR CKPT [N_TAIL]: the live turns of an update (decisions whose actor.checkpoint is CKPT, the policy that
generated this update), each split from the episode clock: gen = reply.latency_s (vLLM request to reply, queueing included),
sim = outcome.solve_wall_s (env.solve in the harness worker; live calls take no lsearch slot), rest = the clock between this
decision's end and the previous one's minus gen and sim (worker acquire waits, harness ops, rendering). Clock times from the
file mtime (written at session end) minus the footer wall_s plus each decision's wall_s. Prompts ordered by their last
session's end; the last N_TAIL prompts against the others; a timeline of live sessions and decode rate per minute."""
import glob
import json
import os
import sys
import time
from collections import defaultdict

D, CK = sys.argv[1], sys.argv[2]
NT = int(sys.argv[3]) if len(sys.argv) > 3 else 17
S = []
TURNS = []
for f in glob.glob(D + "/*.jsonl"):
    uid, sess = os.path.basename(f)[:-6].split("__s")
    L = [json.loads(l) for l in open(f)]
    ft = L[-1] if L[-1].get("type") == "footer" else None
    if ft is None:
        continue
    t_open = os.path.getmtime(f) - float(ft.get("wall_s") or 0)
    dec = [o for o in L if o.get("type") == "decision"]
    prev_w = None
    tl = []
    for o in dec:
        w = float(o.get("wall_s") or 0)
        if (o.get("actor") or {}).get("checkpoint") == CK:
            lat = float((o.get("reply") or {}).get("latency_s") or 0)
            sim = float((o.get("outcome") or {}).get("solve_wall_s") or 0)
            dw = w - (prev_w if prev_w is not None else 0.0)
            tok = int(o["reply"].get("think_tokens") or 0) + int(o["reply"].get("answer_tokens") or 0)
            t = {"uid": uid, "lat": lat, "sim": sim, "rest": dw - lat - sim, "first": not tl, "tok": tok,
                 "t_end": t_open + w, "t_gen0": t_open + w - sim - lat, "kind": (o.get("outcome") or {}).get("kind")}
            tl.append(t)
            TURNS.append(t)
        prev_w = w
    S.append({"uid": uid, "sess": int(sess), "fam": L[0].get("family"), "end": os.path.getmtime(f), "open": t_open, "turns": tl})
P = defaultdict(list)
for s in S:
    P[s["uid"]].append(s)
order = sorted(P, key=lambda u: max(s["end"] for s in P[u]))
T0 = min(s["open"] for s in S)
hm = lambda x: time.strftime("%H:%M:%S", time.localtime(x))
print("sessions with a footer", len(S), "prompts", len(P), "first open", hm(T0), "last end", hm(max(s["end"] for s in S)))
for k in (len(order) - NT - 1, len(order) - NT, len(order) - 1):
    u = order[k]
    print("  prompt rank", k + 1, "done", hm(max(s["end"] for s in P[u])))


def agg(us, tag):
    tt = [t for u in us for s in P[u] for t in s["turns"]]
    nf = [t for t in tt if not t["first"]]
    g = sum(t["lat"] for t in tt); m = sum(t["sim"] for t in tt); r = sum(t["rest"] for t in nf); rf = sum(t["rest"] for t in tt if t["first"])
    tot = g + m + r
    fam = defaultdict(int)
    for u in us:
        for s in P[u]:
            fam[s["fam"]] += 1
    print(f"{tag}: prompts {len(us)} sessions {sum(len(P[u]) for u in us)} {dict(fam)} live turns {len(tt)}; "
          f"gen {g:.0f} s ({g / tot:.2f}), sim {m:.0f} s ({m / tot:.2f}), rest between turns {r:.0f} s ({r / tot:.2f}); "
          f"before the first live turn (open to its request) {rf:.0f} s; sim per call {m / max(len(tt), 1):.1f} s; "
          f"decode {sum(t['tok'] for t in tt) / max(g, 1):.1f} tok/s per request")


agg(order[:-NT], "first %d prompts" % (len(order) - NT))
agg(order[-NT:], "last %d prompts" % NT)
tail = set(order[-NT:])
print("per minute from the first open: live sessions (open, not ended), requests in generation, sim calls running, "
      "turns in 'rest', reply tok/s (all), tail-prompt sessions open")
end_all = max(s["end"] for s in S)
m = 0
while T0 + 60 * m <= end_all:
    a = T0 + 60 * m
    b = a + 60
    op = sum(1 for s in S if s["open"] <= a and s["end"] > a)
    gen = sum(1 for t in TURNS if t["t_gen0"] <= a < t["t_gen0"] + t["lat"])
    sim = sum(1 for t in TURNS if t["t_gen0"] + t["lat"] <= a < t["t_end"])
    rst = sum(1 for t in TURNS if not t["first"] and t["t_gen0"] - t["rest"] <= a < t["t_gen0"])
    tok = sum(t["tok"] * max(0.0, min(b, t["t_gen0"] + t["lat"]) - max(a, t["t_gen0"])) / max(t["lat"], 1e-6) for t in TURNS) / 60
    tl = sum(1 for s in S if s["uid"] in tail and s["open"] <= a and s["end"] > a)
    if m % 2 == 0 or a > end_all - 900:
        print(f"  {hm(a)} +{m:3d} min  open {op:4d}  gen {gen:4d}  sim {sim:3d}  rest {rst:4d}  tok/s {tok:7.0f}  tail open {tl:3d}")
    m += 1
