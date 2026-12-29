"""build_pool.py BANK OUT: stage 18's pools on the t1op interface (harness_t1opw, lab27/t1ope/stack). No solve here: every reading comes from the bank
(bank.py: anchors.jsonl, starts.jsonl) or the problem file.

OUT/pool_gst18     pool.jsonl = pool_pkb1's rows without its learner and repair-prefix T1pub rows: the 9 T1pub design-0 states and the T1pub improve anchors
                   rewritten (log, k_used, prompt_len), T3 and T4 rows as they stand (absolute log path into pool_pkb1)
     d0/           the design-0 logs with the records of train_t1op.jsonl
     anchors/      the improve anchors' episodes: t1op problem record; each evaluated design's stored result replaced by the bank's; device name
                   BIASCM_NMOS -> MOSFET_18_7_BIASCM_NMOS in the replies of the two circuits whose groups shared it
OUT/gen_gst18      index.jsonl {prefix_id, problem_id, k, i, log, ...}; logs/ one log per admitted start (form of a design-0 log)
An anchor row is kept when its rewritten episode replays without a mismatch up to its decision, a feasible design is held there, and its prompt fits."""
import collections
import hashlib
import json
import os
import re
import sys

from dopt.context import CLOSE_TEXT, MAX_MODEL_LEN, fit_messages, render_ids
from dopt.episode import Episode
from dopt.families import make_env
from dopt.llm import load_tokenizer

R9 = "/project/community/wxu2/dopt_b1_9b"
BANK, OUT = sys.argv[1:3]
PG, GG = OUT + "/pool_gst18", OUT + "/gen_gst18"
OLD, NEW = re.compile(r"(?<![A-Za-z0-9_])BIASCM_NMOS\b"), "MOSFET_18_7_BIASCM_NMOS"
RENAMED = {"T1pub_HoiLee_AFFC", "T1pub_Leung_DFCFC1"}
TOK = load_tokenizer(R9 + "/merged_fcr1g17")
NC = len(TOK.encode(CLOSE_TEXT, add_special_tokens=False))
CAP = 1024
P = {}
for l in open(R9 + "/lab27/t1op/data/train_t1op.jsonl"):
    p = json.loads(l)
    P[p["problem_id"]] = p
assert len(P) == 9


def dump(path, recs):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w", encoding="utf-8", newline="\n") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    os.replace(path + ".tmp", path)


def fit(ep):
    m, k, n = fit_messages(ep, lambda x: len(render_ids(TOK, x)), MAX_MODEL_LEN, ep.think_budget, CAP + NC)
    return k, n, n + ep.think_budget + CAP + NC <= MAX_MODEL_LEN


def initial(p, eid, path):
    """The log of an episode without decisions; (k_used, prompt_len)."""
    env = make_env("T1pub")
    ep = Episode(p, env, method="pool_initial", actor={"kind": "pool_initial"}, context_cfg={"k_recent": 3}, seed=0, episode_id=eid)
    dump(path, json.loads(json.dumps(ep.log_records(None))))
    k, n, ok = fit(ep)
    assert ok, eid
    return k, n


def no_solve():
    env = make_env("T1pub")

    def solve(d):
        raise RuntimeError("an edit refused before is now applied")
    env.solve = solve
    return env


rep = collections.OrderedDict()
rows, up, imp = [], {}, []
for l in open(R9 + "/pool_pkb1/pool.jsonl"):
    e = json.loads(l)
    if e.get("source") == "learner" or e.get("split", "train") != "train":
        continue
    if e["family_id"] in ("T3", "T4"):
        rows.append(dict(e, log=e["log"] if os.path.isabs(e["log"]) else R9 + "/pool_pkb1/" + e["log"]))
    elif e["family_id"] == "T1pub" and e["source"] == "initial" and int(e["upto"]) == 0:
        c = e["problem_id"]
        k, n = initial(P[c], c + "__t1op_initial", f"{PG}/d0/{c}.jsonl")
        rows.append(dict(e, log=f"d0/{c}.jsonl", k_used=k, prompt_len=n, pool_source="gst18"))
    elif e["family_id"] == "T1pub" and e["phase"] == "improve":
        imp.append(e)
        up[e["log"]] = max(up.get(e["log"], 0), int(e["upto"]))
rep["rows T3, T4"], rep["rows design 0"], rep["anchor rows in"] = sum(r["family_id"] in ("T3", "T4") for r in rows), sum(r["family_id"] == "T1pub" for r in rows), len(imp)

B = {}
for l in open(BANK + "/anchors.jsonl"):
    r = json.loads(l)
    B[(r["c"], r["id"].split("|", 2)[2])] = r
N = collections.Counter()
by = collections.defaultdict(list)
for e in imp:
    by[e["log"]].append(e)
for li, log in enumerate(sorted(by)):
    L = [json.loads(l) for l in open(R9 + "/pool_pkb1/" + log)]
    c = L[0]["problem_id"]
    dec = [r for r in L if r["type"] == "decision"][:up[log]]
    head = dict(L[0], problem=P[c], problem_sha=hashlib.sha256(json.dumps(P[c], sort_keys=True).encode()).hexdigest()[:16])
    env = make_env("T1pub")
    ep0 = Episode(P[c], env, method="x", context_cfg={"k_recent": 3})
    new, bad = [head] + [{"type": "supplied", "node": n.to_json()} for n in ep0.nodes], None
    for r in dec:
        r = json.loads(json.dumps(r))
        rp = r.get("reply")
        if c in RENAMED and rp:
            a = OLD.sub(NEW, rp.get("answer") or "")
            N["renamed replies"] += int(a != (rp.get("answer") or ""))
            r["reply"] = dict(rp, answer=a)
        n = r.get("node")
        if n:
            b = B.get((c[6:], n["key"]))
            if b is None or "result" not in b:
                bad = "no bank reading (%s)" % ("missing" if b is None else b.get("error"))
                break
            f0, f1 = n["result"], b["result"]
            N["designs"] += 1
            N["feasible flips"] += int(bool(f0["feasible"]) != bool(f1["feasible"]))
            N["failure flips"] += int(bool(f0.get("failure")) != bool(f1.get("failure")))
            n["result"], n["key"], n["reading"] = f1, b["key"], b["text"]
            r["outcome"] = dict(r["outcome"], kind="divergence" if f1.get("failure") else "solve", reason=f1.get("failure"))
        r["context"] = None
        new.append(r)
    if not bad:
        try:                                  # the refusal texts name the devices: the replayed one stands in the log
            ep, _m = Episode.from_log(new, no_solve(), upto=len(dec), resolve=False, branch=True, actor={"kind": "x"}, method="b1")
            for r, q in zip(new[-len(dec):], ep.records):
                if r["outcome"]["kind"] == q["outcome"]["kind"] == "refused" and r["outcome"].get("reason") != q["outcome"].get("reason"):
                    r["outcome"] = dict(r["outcome"], reason=q["outcome"]["reason"])
                    N["refusal texts renewed"] += 1
        except RuntimeError as x:
            bad = str(x)
    if bad:
        N["episodes dropped: " + bad] += 1
        N["rows dropped"] += len(by[log])
        continue
    dst = "anchors/" + os.path.basename(os.path.dirname(log)) + "__" + os.path.basename(log)
    kept = []
    for e in sorted(by[log], key=lambda e: int(e["upto"])):
        ep, mism = Episode.from_log(new, no_solve(), upto=int(e["upto"]), resolve=False, branch=True, actor={"kind": "x"}, method="b1")
        if mism:
            N["rows dropped"] += 1
            N["row mismatch: " + re.sub(r"[0-9.]+", "#", str(mism[0]["what"]))[:90]] += 1
            continue
        if ep.incumbent() is None or ep.done:
            N["rows dropped"] += 1
            N["row without a feasible design" if ep.incumbent() is None else "row at the episode's end"] += 1
            continue
        k, n, ok = fit(ep)
        if not ok:
            N["rows dropped"] += 1
            N["row too long"] += 1
            continue
        if int(ep.calls) != int(e["calls"]):
            N["rows whose call count moved"] += 1
        kept.append(dict(e, log=dst, k_used=k, prompt_len=n, calls=int(ep.calls), remaining=int(ep.B - ep.calls), pool_source="gst18"))
    if kept:
        dump(f"{PG}/{dst}", new + [L[-1]] if L[-1]["type"] == "footer" else new)
        rows += kept
        N["anchor rows kept"] += len(kept)
        N["episodes kept"] += 1
    if li % 50 == 0:
        print(li, "of", len(by), dict(N), flush=True)
rep.update(N)
dump(PG + "/pool.jsonl", rows)
pl = sorted(r["prompt_len"] for r in rows if r["family_id"] == "T1pub" and r["phase"] == "improve")
if pl:
    rep["anchor prompt tokens (median, p95, max)"] = [pl[len(pl) // 2], pl[int(.95 * len(pl))], pl[-1]]

ix, G = [], collections.Counter()
for l in open(BANK + "/starts.jsonl"):
    r = json.loads(l)
    if "result" not in r or r["result"].get("feasible") or r["result"].get("failure"):
        G["candidates left out: " + ("refused by the check" if "result" not in r else "feasible" if r["result"].get("feasible") else "no valid solve")] += 1
        continue
    c = "T1pub_" + r["c"]
    name = "%s__k%d_%05d" % (c, r["k"], r["i"])
    p = dict(P[c], design0={"params": r["params"]}, design0_key=r["key"], reading0={"result": r["result"], "text": r["text"]})
    k, n = initial(p, name, f"{GG}/logs/{name}.jsonl")
    ix.append({"prefix_id": hashlib.sha1(name.encode()).hexdigest()[:16], "source": "generated", "family": "T1pub", "family_id": "T1pub", "problem_id": c, "group_id": P[c]["group_id"],
               "split": "train", "log": f"logs/{name}.jsonl", "upto": 0, "calls": 0, "remaining": 40, "phase": "repair", "stratum": "T1pub|repair|gen", "s_P": None,
               "k": r["k"], "i": r["i"], "k_used": k, "prompt_len": n, "pool_source": "gst18"})
    G["%s k%d" % (r["c"], r["k"])] += 1
ix.sort(key=lambda e: (e["problem_id"], e["k"], e["i"]))
dump(GG + "/index.jsonl", ix)
rep["starts"] = dict(sorted(G.items()))
json.dump(rep, open(OUT + "/REPORT_pool_gst18.json", "w"), indent=1)
print(json.dumps(rep, indent=1))
