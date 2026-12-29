"""How often the TRANSIENT line's '351-401 us' field is printed as '-' in the stored readings: held-out episodes of three lines, stored training chains, T1pub problem records."""
import collections, glob, json, re
R9 = "/project/community/wxu2/dopt_b1_9b/"
rx = re.compile(r"output peak-to-peak 351-401 us (\S+) mV")
def count(files):
    c = collections.Counter(); ex = {}
    for f in files:
        for line in open(f):
            r = json.loads(line); n = r.get("node")
            if r["type"] not in ("supplied", "decision") or not isinstance(n, dict): continue
            m = rx.search(n.get("reading") or "")
            k = (r["type"], "no field" if not m else "-" if m.group(1) == "-" else "number"); c[k] += 1
            ex.setdefault(k, (n.get("reading") or "")[:900])
    return c, ex
S = {"tlc17b": R9 + "tlc17b_eval/meas/runs/sft/episodes_T1pub/tlc17b_qwen35_9b_g112/*.jsonl", "fcr1g17": R9 + "tlc17b_refs/T1pub/fcr1g17/*.jsonl", "cs3": R9 + "tlc17b_refs/T1pub/cs3/*.jsonl"}
for k, g in S.items():
    c, ex = count(sorted(glob.glob(g))); print(k, dict(c))
last = {}
for f in sorted(glob.glob(R9 + "tlc17b/chains/e*/u*.jsonl")): last[f.rsplit("/", 1)[0]] = f
fs = [f for f in last.values() if '"T1pub_' in open(f).readline()[:400]]
c, ex2 = count(fs); print("training chains (last stored file of each T1pub episode)", len(fs), dict(c))
print("--- a stored reading"); print(ex.get(("decision", "-")) or ex.get(("decision", "number")))
