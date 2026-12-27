"""c2.py: every T1 / T1pub / T1s row -> c2.jsonl: whether the prompt has a feasible design, the parent's violated specs, the move against the parent (from the replayed edits)."""
import collections, glob, json, math, multiprocessing as mp, re, sys
NUM = r"[-+]?\d+(?:\.\d+)?(?:e[-+]?\d+)?"
LIM = re.compile(rf"^(\S+)\s+(>=|<=)\s+({NUM})\s*:\s*(\S+)", re.M)
ED = re.compile(r"(SET_\w+|MATCH|SCALE_\w+)\(([^()]*)\)")
def specs(txt):
    return {m[1]: (m[2], float(m[3]), m[4]) for m in LIM.finditer(txt)}
def bad(op, lim, v):
    try: v = float(v)
    except ValueError: return True
    if v != v: return True
    return not (v >= lim if op == ">=" else v <= lim)
def design(txt):
    d = {}
    for m in re.finditer(rf"^(\S+)\s+(?:[NPnp]MOS|[np]fet)\s+W ({NUM}) L ({NUM}) m (\d+)", txt, re.M):
        d[m[1]] = {"W": float(m[2]), "L": float(m[3]), "M": float(m[4])}
    e = {}
    for m in re.finditer(rf"^((?:\w+ {NUM} \w+; )*\w+ {NUM} \w+)$", txt, re.M):
        for x in m[1].split("; "):
            a = x.split(); e[a[0]] = float(a[1])
    return d, e
V = {"SET_W": "W", "SET_L": "L", "SET_M": "M"}
def apply(D, act):
    d = ({k: dict(v) for k, v in D[0].items()}, dict(D[1])); n = 0
    for v, a in ED.findall(act):
        a = [x.strip() for x in a.split(",")]
        try:
            if v in V: d[0].setdefault(a[0], {})[V[v]] = float(a[1])
            elif v == "MATCH": d[0][a[1]] = dict(d[0][a[0]])
            else: d[1][a[0]] = float(a[1])
        except (KeyError, ValueError, IndexError): return d, None
        n += 1
    return d, n
def flat(D):
    o = {f"{k}.{q}": x for k, v in D[0].items() for q, x in v.items()}
    o.update(D[1]); return o
AP = re.compile(r"ACTION:\s*(.*?)\s*\n\s*PARENT:\s*#(\d+)", re.S)
def one(l):
    r = json.loads(l)
    if r["fam"] not in ("T1", "T1pub", "T1s"): return None
    ms = r["messages"]; u0 = ms[1]["content"]
    nodes, des, order = {}, {}, []
    L = None
    parts = re.split(r"^#(\d+) \(", u0, flags=re.M)
    for i in range(1, len(parts), 2):
        k, t = int(parts[i]), parts[i + 1]
        s = specs(t); L = L or {a: b[:2] for a, b in s.items()}
        nodes[k] = sorted(a for a, b in s.items() if bad(*b)); des[k] = design(t); order.append(k)
    for m in ms[2:-1]:
        if m["role"] != "user": continue
        for h in re.finditer(r"^CALL \d+: design #(\d+) = (.*?) on #(\d+)(?: \| (.*))?$", m["content"], re.M):
            k, act, par, rest = int(h[1]), h[2], int(h[3]), h[4]
            if rest is not None:
                q = re.search(r"\| ([^|]*) \| worst margin", rest) or re.search(r"feasible yes \| [^|]* \| ([^|]*)", rest)
                val = dict(x.rsplit(" ", 1) for x in q[1].split(", ")) if q else {}
                nv = sorted(a for a, b in L.items() if a in val and bad(b[0], b[1], val[a])) if val else None
                if "feasible yes" in rest: nv = []
            else:
                s = specs(m["content"][h.end():]); nv = sorted(a for a, b in s.items() if bad(*b)) if s else None
            nodes[k] = nv
            if par in des: des[k] = apply(des[par], act)[0]
            order.append(k)
    a = AP.search(ms[-1]["content"])
    last = ms[-2]["content"] if len(ms) > 3 else u0
    o = {k: r.get(k) for k in ("problem_id", "fam", "phase", "j", "call", "sup", "nc", "np", "nmsg", "think_tokens", "source", "source_file", "teacher_model", "writer", "path", "path_G", "sid", "h", "episode_id", "pos")}
    o["nofeas"] = "no feasible design yet" in last
    o["nspec"] = len(L or {})
    o["rlen"] = len(ms[-1].get("reasoning_content") or "")
    if a and int(a[2]) in nodes:
        p = int(a[2]); o["pv"] = nodes[p]
        o["newest"] = p == order[-1]
        o["bestnv"] = min([len(v) for v in nodes.values() if v is not None], default=None)
        o["verbs"] = dict(collections.Counter(v for v, _ in ED.findall(a[1])))
        if p in des:
            D2, n = apply(des[p], a[1])
            if n:
                A, B = flat(des[p]), flat(D2)
                ch = {k: (A.get(k), B[k]) for k in B if A.get(k) != B[k]}
                o["nch"] = len(ch); o["fold"] = [abs(math.log2(y / x)) for x, y in ch.values() if x and y and x > 0 and y > 0]
                o["types"] = dict(collections.Counter(k.split(".")[1] if "." in k else "C" if k.startswith(("C0", "C1", "C2", "C3", "CAP", "CC", "CL")) or re.match(r"C[a-z\d]", k) else "I/other" for k in ch))
                o["npar"] = len(B)
    o["ans"] = ms[-1]["content"][:700]
    return o
def job(p):
    n = p.split("/")[-1].split(".")[0]
    return [dict(o, corp=n) for o in map(one, open(p)) if o]
if __name__ == "__main__":
    with mp.Pool(int(sys.argv[1])) as pool, open("c2.jsonl", "w") as f:
        for L in pool.imap(job, sorted(glob.glob("x/*"))):
            for o in L: f.write(json.dumps(o) + "\n")
