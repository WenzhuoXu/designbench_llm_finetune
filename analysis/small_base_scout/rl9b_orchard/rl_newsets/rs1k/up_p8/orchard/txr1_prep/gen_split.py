"""Where a txr1 update's generation time went: LLM decoding (requests in flight) against waits for operator runs.
usage: python3 gen_split.py <rollouts step dir> <after 'YYYY-mm-dd HH:MM:SS'>
Per session log: own decisions = t at or above the header's branch.at_decision and (a leaf) above its trunk's last t; they run back to back
from the header's 'created' (reply latency + harness wall each); end = file mtime (written at the segment's end, after
its operator wait)."""
import json, os, sys, glob, datetime as dt
D, after = sys.argv[1], dt.datetime.strptime(sys.argv[2], "%Y-%m-%d %H:%M:%S").timestamp()


def read(f):
    t0, dec, at = None, [], 0
    for l in open(f):
        o = json.loads(l)
        if o.get("type") == "header":
            t0 = dt.datetime.strptime(o["created"], "%Y-%m-%dT%H:%M:%S").timestamp()
            at = int(((o.get("branch") or {}).get("at_decision")) or 0)
        elif o.get("type") == "decision" and int(o["t"]) >= at:      # the pool prefix's decisions are replayed below at
            dec.append(o)
    return t0, dec


segs = []
for f in glob.glob(os.path.join(D, "*.jsonl")):
    m = os.path.getmtime(f)
    if m < after:
        continue
    name = os.path.basename(f)
    kind = "leaf" if name.endswith(("l0.jsonl", "l1.jsonl")) else ("trunk" if name.endswith("t.jsonl") else "flat")
    t0, dec = read(f)
    if t0 is None:
        continue
    if kind == "leaf":
        tf = f[:-len("l0.jsonl")] + "t.jsonl"
        tmax = max([int(o["t"]) for o in read(tf)[1]] or [-1]) if os.path.exists(tf) else -1
        dec = [o for o in dec if int(o["t"]) > tmax]
    cur, ivs = t0, []
    for o in dec:
        a = float(o["reply"].get("latency_s") or 0.0)
        ivs.append((cur, cur + a))
        cur += a + float(o.get("wall_s") or 0.0)
    segs.append(dict(kind=kind, t0=t0, llm_end=(ivs[-1][1] if ivs else t0), end=max(m, cur), ivs=ivs))
T0 = min(s["t0"] for s in segs)
T1 = max(s["end"] for s in segs)
last_llm = max(s["llm_end"] for s in segs)
f = lambda t: dt.datetime.fromtimestamp(t).strftime("%H:%M:%S")
print(f"segments {len(segs)} ({sum(s['kind']=='leaf' for s in segs)} leaf, {sum(s['kind']=='trunk' for s in segs)} trunk, "
      f"{sum(s['kind']=='flat' for s in segs)} flat); first open {f(T0)}, last end {f(T1)}, span {T1 - T0:.0f} s")
print(f"last reply ends {f(last_llm)}: {T1 - last_llm:.0f} s of the span after it with no request in flight")
for k in ("trunk", "leaf", "flat"):
    ss = [s for s in segs if s["kind"] == k]
    print(f"  {k}: opens {f(min(s['t0'] for s in ss))}-{f(max(s['t0'] for s in ss))}, last reply {f(max(s['llm_end'] for s in ss))}, "
          f"last end {f(max(s['end'] for s in ss))}")
nb = int((T1 - T0) // 60) + 1
busy = [0.0] * nb
for s in segs:
    for a, b in s["ivs"]:
        t = a
        while t < b - 1e-9:
            i = min(nb - 1, int((t - T0) // 60))
            e = min(b, T0 + (i + 1) * 60)
            if e <= t:
                break
            busy[i] += e - t
            t = e
inflight = [b / 60.0 for b in busy]
print("mean requests in flight, per 5 min from the first open:",
      " ".join(f"{sum(inflight[i:i+5])/len(inflight[i:i+5]):.0f}" for i in range(0, nb, 5)))
for k in ("trunk", "leaf", "flat"):
    w = sorted(s["end"] - s["llm_end"] for s in segs if s["kind"] == k)
    g = sorted(s["llm_end"] - s["t0"] for s in segs if s["kind"] == k)
    print(f"{k}: end - last reply median {w[len(w)//2]:.0f} s, p90 {w[int(.9*len(w))]:.0f} s, max {w[-1]:.0f} s; "
          f"open to last reply median {g[len(g)//2]:.0f} s, max {g[-1]:.0f} s")
