"""Generation profile of one update from its session logs (rollouts_gpg/stepNNNNN/*.jsonl): per learner request
start / end (header created + cumulative wall_s; start = end - latency_s), prompt and generated tokens; in-flight
requests over time, aggregate generated tokens/s, and a decode-bandwidth floor for Qwen3.5-9B bf16 on one H100 per
replica at the measured concurrency and context. Usage: python3 gen_profile.py STEP_DIR [N_REPLICAS]"""
import glob, json, os, sys
from datetime import datetime
import numpy as np

d, R = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 4
req = []
for f in glob.glob(os.path.join(d, "*.jsonl")):
    L = [json.loads(x) for x in open(f)]
    h = L[0]
    t0 = datetime.fromisoformat(h["created"]).timestamp()
    for x in L:
        if x.get("type") != "decision" or not isinstance(x.get("actor"), dict) or x["actor"].get("model") != "b1_learner":
            continue
        rp = x.get("reply") or {}
        if rp.get("latency_s") is None:
            continue
        end = t0 + float(x["wall_s"])
        g = int(rp.get("think_tokens") or 0) + int(rp.get("answer_tokens") or 0)
        req.append((end - float(rp["latency_s"]), end, int(rp.get("prompt_tokens") or x["context"]["prompt_len"]), g,
                    float(rp["latency_s"]), rp.get("think_end"), rp.get("finish_reason")))
req.sort()
a = np.array([(s, e, p, g, l) for s, e, p, g, l, _, _ in req], float)
T0, T1 = a[:, 0].min(), a[:, 1].max()
print(f"requests {len(a)}  span {T1 - T0:.0f} s  generated {a[:, 3].sum():.0f} tok  prompt mean {a[:, 2].mean():.0f}  "
      f"gen mean {a[:, 3].mean():.0f}  latency mean {a[:, 4].mean():.0f} s  per-request rate mean {np.mean(a[:, 3] / a[:, 4]):.1f} tok/s")
print(f"aggregate generated tok/s over span {a[:, 3].sum() / (T1 - T0):.0f} ({a[:, 3].sum() / (T1 - T0) / R:.0f} per replica)")
ts = np.arange(T0, T1, 10.0)
inflight = np.array([np.sum((a[:, 0] <= t) & (a[:, 1] > t)) for t in ts])
# context of in-flight requests: prompt + linear share of the generated tokens
ctx = np.array([np.mean(a[m, 2] + a[m, 3] * np.clip((t - a[m, 0]) / np.maximum(a[m, 4], 1e-9), 0, 1))
                if (m := (a[:, 0] <= t) & (a[:, 1] > t)).any() else 0 for t in ts])
rate = np.array([np.sum(a[m, 3] / a[m, 4]) if (m := (a[:, 0] <= t) & (a[:, 1] > t)).any() else 0 for t in ts])
for q in (10, 25, 50, 75, 90):
    print(f"  in-flight p{q} {np.percentile(inflight, q):.0f}")
print(f"in-flight mean {inflight.mean():.1f} (per replica {inflight.mean() / R:.1f}), time with >= 128 in flight "
      f"{np.mean(inflight >= 128):.2f}, <= 32 {np.mean(inflight <= 32):.2f}; mean in-flight context {np.average(ctx, weights=np.maximum(inflight, 1e-9)):.0f}")
print(f"decode rate implied by per-request rates (sum over in-flight), mean {rate.mean():.0f} tok/s")
# floor: one decode step reads the bf16 weights once and each sequence's KV (8 full-attention layers x 2 x 4 kv heads x
# 256 x 2 B = 32 KiB / token) and its linear-attention state (24 layers x 32 heads x 128 x 128 x 4 B fp32, read + write)
W, KV, ST, BW = 18.9e9, 8 * 2 * 4 * 256 * 2, 24 * 32 * 128 * 128 * 4 * 2, 3.35e12
def floor(c, cx):
    return c / ((W + c * (cx * KV + ST)) / BW)
cpr = inflight / R
fl = np.array([floor(c, cx) if c > 0 else 0 for c, cx in zip(cpr, ctx)])
print(f"floor at each 10 s slice (per replica, then x{R}): mean {fl.mean() * R:.0f} tok/s; measured mean {a[:, 3].sum() / (T1 - T0):.0f} "
      f"-> ratio {a[:, 3].sum() / (T1 - T0) / max(fl.mean() * R, 1):.2f}")
for c in (8, 16, 32, 48, 64):
    print(f"  floor per replica at {c} seqs, ctx 20k: {floor(c, 20000):.0f} tok/s; ctx 40k: {floor(c, 40000):.0f}")
print("think_end", {k: sum(1 for r in req if r[5] == k) for k in set(r[5] for r in req)},
      "finish", {k: sum(1 for r in req if r[6] == k) for k in set(r[6] for r in req)})
# tail: time the last 10% of requests take
ends = np.sort(a[:, 1])
print(f"90% of requests ended at {ends[int(.9 * len(ends))] - T0:.0f} s of {T1 - T0:.0f} s; first start -> 50% {ends[len(ends) // 2] - T0:.0f} s")
# running sequences per replica are bounded by max_num_seqs and by the KV pool: 0.75 x 80 GB - 18.9 GB weights - ~3 GB
# graphs / activations ~ 38 GB, per sequence ctx x 32 KiB + its linear-attention state (bf16, 24 x 32 x 128 x 128 x 2 B)
KVPOOL, ST1 = 38e9, 24 * 32 * 128 * 128 * 2
cap = np.array([min(64, KVPOOL / (cx * KV + ST1)) if cx > 0 else 64 for cx in ctx])
run = np.minimum(cpr, cap)
fl2 = np.array([floor(c, cx) * R if c > 0 else 0 for c, cx in zip(run, ctx)])
sat = inflight >= R * cap
print(f"KV-limited running seqs per replica at the measured context: mean {cap.mean():.1f} (max_num_seqs 64)")
print(f"saturated slices (in flight >= R x running cap): {sat.mean():.2f} of the span; measured {rate[sat].mean():.0f} tok/s vs floor "
      f"{fl2[sat].mean():.0f} -> {rate[sat].mean() / fl2[sat].mean():.2f}")
print(f"unsaturated slices: {1 - sat.mean():.2f} of the span, mean in flight {inflight[~sat].mean():.0f}; measured {rate[~sat].mean():.0f} "
      f"vs floor {fl2[~sat].mean():.0f}; whole span floor {fl2.mean():.0f} vs measured {rate.mean():.0f} -> {rate.mean() / fl2.mean():.2f}")
pre = a[:, 2].sum()
print(f"prompt tokens {pre:.3g} (x {pre / a[:, 3].sum():.1f} the generated tokens)")
