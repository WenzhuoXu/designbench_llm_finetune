"""extract.py: the T1/T1pub/T1s and T3 rows of cs3 round 3, lab27 step 8 and cs4 without token ids, and per-row scalars of every family."""
import hashlib, json, multiprocessing as mp, os, sys
R9 = "/project/community/wxu2/dopt_b1_9b"
OUT = R9 + "/cs4_cause/x"
SRC = {"cs3": R9 + "/lab27/step2/work/rows/rows_s2.jsonl", "s8": R9 + "/lab27/step8/work/rows/rows_s8.jsonl", "cs4": R9 + "/cs4/corpus/rows/rows_cs4.jsonl"}
def job(a):
    name, i, b0, b1, skip_to = a
    f = open(SRC[name], "rb")
    if b0:
        f.seek(b0 - 1); f.readline()
    o = open(f"{OUT}/{name}.{i:03d}", "w"); n = 0
    while f.tell() < b1:
        pos = f.tell()
        l = f.readline()
        if not l: break
        if pos < skip_to: continue
        r = json.loads(l)
        fam = {"t1_analog": "T1"}.get(r.get("family_id") or r["family"], r.get("family_id") or r["family"])
        p, c, m = r.get("prompt_ids"), r.get("completion_ids"), r.get("mask")
        d = {k: r.get(k) for k in r if k not in ("prompt_ids", "completion_ids", "mask", "messages")}
        d.update(fam=fam, np=len(p) if p else None, nc=len(c) if c else None, sup=int(sum(m)) if m else None, pos=pos)
        ms = r["messages"]
        d["h"] = hashlib.sha1(json.dumps([[x["role"], x.get("reasoning_content"), x["content"]] for x in ms]).encode()).hexdigest()
        d["nmsg"] = len(ms)
        if fam in ("T1", "T1pub", "T1s", "T3"):
            d["messages"] = ms
        o.write(json.dumps(d) + "\n"); n += 1
    o.close()
    return name, i, n
if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    J = []
    for n, p in SRC.items():
        s = os.path.getsize(p); skip = 0
        if n == "cs3":
            with open(p, "rb") as f:
                for _ in range(1189): f.readline()
                skip = f.tell()
        k = 40
        J += [(n, i, s * i // k, s * (i + 1) // k, skip) for i in range(k)]
    import collections
    C = collections.Counter()
    with mp.Pool(int(sys.argv[1])) as pool:
        for n, i, c in pool.imap_unordered(job, J): C[n] += c
    print(dict(C))
