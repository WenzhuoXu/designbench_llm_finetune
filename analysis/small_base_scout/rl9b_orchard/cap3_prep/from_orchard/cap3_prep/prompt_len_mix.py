"""Mean start prompt length of the credited (first-response) rows per update: cap2's mix vs cap3's mix by band."""
import json
import statistics as st

R9 = "/project/community/wxu2/dopt_b1_9b"
E = [json.loads(l) for l in open(f"{R9}/pool_r3h_9b/pool.jsonl")]
B = [json.loads(l) for l in open(f"{R9}/cap3_prep/bank/anchor_bank.jsonl")]
m = {}
for c in ["T1|repair", "T2|improve", "T2|repair", "T3|repair", "T4|improve", "T4|repair"]:
    need = 5 if c in ("T2|improve", "T4|improve") else 2
    m[c] = st.mean(e["prompt_len"] for e in E if f"{e['family_id']}|{e['phase']}" == c and e["remaining"] >= need)
for b in ["b0", "b1", "b2", "nat"]:
    m["T3|anchor|" + b] = st.mean(e["prompt_len"] for e in B if e["stratum"].endswith(b))
print({k: round(v) for k, v in m.items()})


def w(q):
    return sum(m[k] * v for k, v in q.items()) / sum(q.values())


base = {"T1|repair": 6, "T2|improve": 16, "T2|repair": 2, "T3|repair": 4, "T4|improve": 56, "T4|repair": 4}
cap2 = {"T1|repair": 8, "T2|improve": 96, "T2|repair": 2, "T3|repair": 4, "T4|improve": 12, "T4|repair": 6}
print("cap2 mix", round(w(cap2)))
for band, extra in (("b0", {"T3|anchor|b0": 40}), ("b1", {"T3|anchor|b1": 40}),
                    ("b2", {"T3|anchor|b2": 32, "T3|anchor|nat": 8})):
    print("cap3", band, round(w({**base, **extra})))
