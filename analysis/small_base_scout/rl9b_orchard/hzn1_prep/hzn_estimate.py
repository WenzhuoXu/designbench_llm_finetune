"""hzn1 decision count and generation time, from the frozen draw and gen_profile.py's latency model (r3h prep, run2
steps 25-29 on the same 4 H100s: a decision lasts 10.5 s + 0.448 s x sessions in flight; that model was 2-11% low
against run2's measured rollout phases; 1.05 decisions per counted call, 42 per 40 measured).

Sessions: phase A 1 decision per sibling (400); phase B per continuation min(9, calls left after the A call) counted
calls, each lasting 1.05 decisions (the expected count; 9 calls -> 9.45 decisions, cap 18 never binds on average);
a sibling's 3 B sessions are queued when its A session ends (FIFO per shard).
Client as 58_hzn1_9b.sh: NSH shards with (s // 4) % NSH, CONC / NSH sessions each; latency from the global in-flight count.

  python3 hzn_estimate.py STARTS.jsonl [NSH] [CONC]
"""
import collections
import heapq
import json
import sys

A, BPS, DPC = 10.5, 0.448, 1.05
starts = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
NSH = int(sys.argv[2]) if len(sys.argv) > 2 else 8
CONC = int(sys.argv[3]) if len(sys.argv) > 3 else 200
per = CONC // NSH

dec_a = 4 * len(starts)
b_calls = [min(9, max(0, int(e["remaining"]) - 1)) for e in starts]
b_dec = b_calls
dec_b = round(sum(3 * 4 * c * DPC for c in b_calls))
calls_b = sum(3 * 4 * c for c in b_calls)


def simulate():
    queues = [collections.deque() for _ in range(NSH)]
    for e, d in zip(starts, b_dec):
        sh = (int(e["s"]) // 4) % NSH
        for i in range(4):
            queues[sh].append(("A", 1, d))
    active = [0] * NSH
    heap, t, inflight, seq = [], 0.0, 0, 0
    left = {}

    def start(sh, task, now):
        nonlocal inflight, seq
        inflight += 1
        active[sh] += 1
        seq += 1
        left[seq] = (sh, task[0], task[1], task[2])
        heapq.heappush(heap, (now + (DPC if task[0] == "B" else 1.0) * (A + BPS * inflight), seq))

    for sh in range(NSH):
        while queues[sh] and active[sh] < per:
            start(sh, queues[sh].popleft(), 0.0)
    while heap:
        t, sid = heapq.heappop(heap)
        sh, kind, n, bd = left.pop(sid)
        n -= 1
        if n > 0:
            left[sid] = (sh, kind, n, bd)
            heapq.heappush(heap, (t + (DPC if kind == "B" else 1.0) * (A + BPS * inflight), sid))
            continue
        inflight -= 1
        active[sh] -= 1
        if kind == "A":
            for _ in range(3):
                if bd > 0:
                    queues[sh].append(("B", bd, 0))
        while queues[sh] and active[sh] < per:
            start(sh, queues[sh].popleft(), t)
    return t


T = simulate()
print(json.dumps({"starts": len(starts), "decisions_A": dec_a, "counted_calls_B": calls_b, "decisions_B": dec_b,
                  "decisions_total": dec_a + dec_b,
                  "B_continuations_short_of_9_calls": sum(12 for c in b_calls if c < 9),
                  "model_gen_min": round(T / 60, 1),
                  "with_calibration_1.02_1.11_min": [round(T * 1.02 / 60, 1), round(T * 1.11 / 60, 1)],
                  "shards": NSH, "conc": CONC}, indent=1))
