"""cs4_vet.py ROWS_DIR [REF_ROWS]: last reading of the frozen corpus file, by row checks only (reads the file as the trainer will).
Reply-format and call sections by family; roles; rows against the recorded phase; paths per state; copies of a target in its own prompt; identical prompts
with different targets; NROWS and sha1; token load a step against REF_ROWS (the corpus with a recorded step time)."""
import collections
import hashlib
import json
import re
import sys


def sec(s, a, b):
    i = s.find(a)
    j = s.find(b, i) if b else len(s)
    return re.sub(r"\d+", "N", s[i:j if j > 0 else len(s)]).strip() if i >= 0 else None


d = sys.argv[1]
C, FM, PR, PATHS, N = collections.Counter(), collections.defaultdict(collections.Counter), collections.Counter(), collections.defaultdict(set), 0
probs = collections.defaultdict(collections.Counter)
tok = 0
h = hashlib.sha1()
for l in open(d + "/rows_cs4.jsonl", "rb"):
    h.update(l)
    r = json.loads(l)
    N += 1
    fam, m = r["family_id"], r["messages"]
    tok += len(r["prompt_ids"]) + len(r["completion_ids"])
    s = m[0]["content"]
    FM[fam][(sec(s, "\nCALLS\n", "\nREPLY FORMAT"), sec(s, "\nREPLY FORMAT", None))] += 1
    C["roles " + ("ok" if m[0]["role"] == "system" and [x["role"] for x in m[1:]] == ["user", "assistant"] * ((len(m) - 1) // 2) else "BAD")] += 1
    C["mask length " + ("ok" if len(r["mask"]) == len(r["completion_ids"]) else "BAD")] += 1
    C["answer after forecast mask " + ("ok" if r["mask"][-1] == 1.0 else "BAD")] += 1
    last = m[-2]["content"]
    feas = "no feasible design" not in last
    C[f"{fam} | {r.get('phase')} | incumbent in the prompt: {feas}"] += 1
    c = m[-1]["content"].strip()
    C["target answer text already in the prompt: " + str(any(c == x["content"].strip() for x in m[:-1]))] += 1
    PR[hashlib.sha1(json.dumps(r["prompt_ids"]).encode()).hexdigest()] += 1
    if r.get("path"):
        PATHS[(fam, r["sid"])].add(json.dumps(r["path"]))
    probs[fam][r["problem_id"]] += 1
print("NROWS", N, "sha1", h.hexdigest(), "tokens a row", round(tok / N))
print(json.dumps(dict(sorted(C.items())), indent=1))
print("rows with a prompt shared by", {k: v for k, v in sorted(collections.Counter(PR.values()).items())}, "(rows per prompt: prompts)")
print("paths per state", dict(sorted(collections.Counter(len(v) for v in PATHS.values()).items())))
print("largest problem share", {f: (len(p), round(max(p.values()) / sum(p.values()), 3)) for f, p in probs.items()})
for f, c in FM.items():
    print("#####", f, len(c), "variants of the CALLS + REPLY FORMAT text", list(c.values()))
A = {}
for f, c in FM.items():
    for k in c:
        A.setdefault(k, []).append(f)
for i, (k, fs) in enumerate(A.items()):
    print("--- variant", i, fs)
    print(k[0])
    print(k[1])
if len(sys.argv) > 2:
    t = n = 0
    for l in open(sys.argv[2]):
        r = json.loads(l)
        t += len(r["prompt_ids"]) + len(r["completion_ids"])
        n += 1
    print("reference rows", n, "tokens a row", round(t / n))
