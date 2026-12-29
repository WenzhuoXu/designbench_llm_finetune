"""Read-only: prompt tokens of stored T1pub episodes at calls 1 / 20 / 40, and the same prompts with the operating-point table.

Usage: read_ctx.py op_tables.json   (tables: op_tables_extract.py, rows printed by a_call.op_table from real op decks)
Variants of one stored prompt:
  now     as stored
  full    a table in every reading the prompt prints in full (what the harness would print with env.py repaired)
  last    a table in the latest full reading only
  all     a table for every evaluated design of the prompt, one-line entries included
"""
import collections, glob, json, os, re, statistics as st, sys
R9 = "/project/community/wxu2/dopt_b1_9b"
sys.dont_write_bytecode = True
sys.path.insert(0, R9 + "/harness_rs1")
from transformers import AutoTokenizer
from dopt.context import build_messages, render_ids
TOK = AutoTokenizer.from_pretrained("/project/community/wxu2/hf/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a")
TAB = json.load(open(sys.argv[1]))
HEAD = "OPERATING POINT (unity-gain buffer copy, 27 C)"
NG = re.compile(r"^NGSPICE 44\.2 .*$", re.M)
IDX = re.compile(r"^CALL \d+: design #\d+ = .*\| feasible (?:yes|no) \|.*$", re.M)
HELD = ("Fan_SMC", "Peng_ACBC", "Peng_IAC", "Sau_CFCC")
ntok = lambda s: len(TOK.encode(s, add_special_tokens=False))
block = lambda rows: "\n".join([HEAD] + ["  " + r for r in rows])
mm = lambda v: "%d / %d" % (round(st.median(v)), max(v)) if v else "-"

print("TABLE  circuit split rows chars tokens(design 0) | tokens over stored tables min median max (n)")
for amp, d in TAB.items():
    a = amp[:-6]
    s = [ntok("\n" + block(r)) for r in d["sample"]]
    b = block(d["default"][1])
    print("TABLE %-13s %-8s %2d %5d %5d | %5d %5d %5d (%d of %d)" % (a, "held-out" if a in HELD else "training", len(d["default"][1]),
          len(b) + 1, ntok("\n" + b), min(s), st.median(s), max(s), len(s), d["n"]))


def insert(msgs, amp, mode):
    S, j = TAB[amp + "_Pin_3"]["sample"], [0]
    n_full = sum(len(NG.findall(m["content"])) for m in msgs)
    out, seen = [], [0]

    def put(m):
        seen[0] += 1
        if mode == "last" and seen[0] < n_full:
            return m.group(0)
        j[0] += 1
        return m.group(0) + "\n" + block(S[j[0] % len(S)])

    def put_idx(m):
        j[0] += 1
        return m.group(0) + "\n" + block(S[j[0] % len(S)])
    for m in msgs:
        c = NG.sub(put, m["content"])
        if mode == "all" and m["role"] == "user":
            c = IDX.sub(put_idx, c)
        out.append({"role": m["role"], "content": c})
    return out, j[0]


def report(name, R, C):
    for a in sorted({k[0] for k in R}) + ["ALL"]:
        for c in C:
            g = [r for k, v in R.items() if k[1] == c and a in (k[0], "ALL") for r in v]
            if g:
                print("%s %-13s call %2d n %3d | now %s | full %s | last %s | all %s | full readings %s | k %s" % (
                    name, a, c, len(g), *(mm([r[x] for r in g]) for x in ("now", "full", "last", "all")),
                    mm([r["n_full"] for r in g]), dict(collections.Counter(r["k"] for r in g))))


def measure(msgs, amp, k, stored):
    r = {"now": len(render_ids(TOK, msgs)), "k": k, "stored": stored}
    for v in ("full", "last", "all"):
        m2, n = insert(msgs, amp, v)
        r[v] = len(render_ids(TOK, m2))
        r["n_" + v] = n
    return r


for name, pat in (("fcr1g17", R9 + "/tlc17b_refs/T1pub/fcr1g17/*.jsonl"), ("tlc17b", R9 + "/tlc17b_eval/meas/runs/sft/episodes_T1pub/*/*.jsonl")):
    R, top, off, nev, ks = collections.defaultdict(list), [], 0, 0, collections.Counter()
    for f in sorted(glob.glob(pat)):
        amp = os.path.basename(f).split("__")[0][6:]
        nev += 1
        done, pl = set(), []
        for l in open(f):
            if '"type": "decision"' not in l[:40]:
                continue
            d = json.loads(l)
            c = d["outcome"]["call"] + (0 if d["outcome"]["charged"] else 1)
            pl.append(d["context"]["prompt_len"]); ks[d["context"]["k_used"]] += 1
            if c in (1, 20, 40) and c not in done:          # first prompt written for that call
                done.add(c)
                r = measure(d["context"]["messages"], amp, d["context"]["k_used"], d["context"]["prompt_len"])
                off += r["now"] != r["stored"]
                R[amp, c].append(r)
        top.append(max(pl))
    print("%s episodes %d; largest prompt of an episode median / max %s; k_used over all decisions %s; recount differs from stored %d" % (
        name, nev, mm(top), dict(ks), off))
    report(name, R, (1, 20, 40))

# training chains of stage 17 (lean logs: the messages are rebuilt from the log), one sibling per chain
from dopt.episode import Episode
from dopt.families import make_env
R, off, nc = collections.defaultdict(list), [], collections.Counter()
for c0 in (0, 19, 39):
    first = {}
    for f in sorted(glob.glob(R9 + "/tlc17b/rollouts_tlc/step*/s[0-4]*_c%d__*__s0.jsonl" % c0)):
        first.setdefault(re.search(r"_(e\d+)_c", f).group(1), f)
    per = collections.Counter()
    for e, f in first.items():
        L = [json.loads(l) for l in open(f)]
        amp = L[0]["problem_id"][6:]
        if L[0]["family"] != "T1pub" or per[amp] >= 8:
            continue
        per[amp] += 1
        D = [x for x in L if x["type"] == "decision"]
        d = D[-1]
        ep, _ = Episode.from_log(L, make_env("T1pub"), upto=len(D) - 1)
        r = measure(build_messages(ep, d["context"]["k_used"]), amp, d["context"]["k_used"], d["context"]["prompt_len"])
        off.append(r["now"] - r["stored"])
        R[amp, c0 + 1].append(r)
print("training chains: prompts %d; rebuilt minus stored length: min %d max %d" % (len(off), min(off), max(off)))
report("train", R, (1, 20, 40))
