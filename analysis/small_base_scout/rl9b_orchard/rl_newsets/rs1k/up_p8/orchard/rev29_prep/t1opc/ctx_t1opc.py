"""Stored fcr1g17 episodes of the t1op reading (t1pubo_eval) rendered decision by decision by the t1opc context. For every decision: the prompt without any
operating-point table equals the stored prompt without its tables; exactly one table, in the latest evaluated design's reading; prompt tokens old and new.
Stored readings keep their m expressions, so the new counts are slightly high; `num` counts them with the expressions cut to numbers of 4 characters.
argv: EPISODE_DIR TOKENIZER SEEDS(comma) """
import collections, glob, re, sys
from transformers import AutoTokenizer
import dopt.context as C
from dopt.episode import Episode
from dopt.families import make_env
from dopt.replay import read_log
tok = AutoTokenizer.from_pretrained(sys.argv[2])
def strip(t):
    out, sk = [], False
    for l in t.split("\n"):
        if l.startswith("OPERATING POINT"): sk = True
        elif not (sk and l.startswith("  ")): sk = False; out.append(l)
    return "\n".join(out)
tot = collections.defaultdict(list); bad = collections.Counter()
for s in sys.argv[3].split(","):
    for f in sorted(glob.glob(sys.argv[1] + "/*__s%s.jsonl" % s)):
        recs = read_log(f)[0]; pid = recs[0]["problem_id"]; dec = [r for r in recs if r["type"] == "decision"]
        env = make_env(recs[0]["family"]); env.load(recs[0]["problem"])
        for t in range(0, len(dec), 3):
            ep, mism = Episode.from_log(recs, env, upto=t); assert not mism, mism[:2]
            m = C.build_messages(ep, dec[t]["context"]["k_used"]); old = dec[t]["context"]["messages"]
            bad["text differs beyond the tables"] += [(x["role"], strip(x["content"])) for x in m] != [(x["role"], strip(x["content"])) for x in old]
            n = sum(x["content"].count("OPERATING POINT (") for x in m if x["role"] == "user"); solved = [r for r in ep.records if r["outcome"]["kind"] in ("solve", "divergence", "archive")]
            last = ep.nodes[solved[-1]["outcome"]["node"]] if solved else ep.nodes[0]
            has = "OPERATING POINT" in last.reading; bad["tables != 1"] += n != int(has); bad["latest without a table"] += not has
            if has:
                tb = last.reading.split("OPERATING POINT", 1)[1].split("\nDC:", 1)[0]; bad["table is not the latest reading's"] += sum(tb in x["content"] for x in m) != 1
            j = [dict(x, content=re.sub(r"m=\S*MOSFET\S*\s+id=", "m=16   id=", x["content"])) for x in m]
            tot[pid].append((dec[t]["context"]["prompt_len"], len(C.render_ids(tok, m)), len(C.render_ids(tok, j)))); bad["decisions"] += 1
print(dict(bad))
for p, v in list(tot.items()) + [("all", [x for v in tot.values() for x in v])]:
    a = list(zip(*v)); print(p, "n", len(v), "old mean %.0f max %d | t1opc mean %.0f max %d | with numbers mean %.0f max %d" % sum(((sum(x) / len(x), max(x)) for x in a), ()))
