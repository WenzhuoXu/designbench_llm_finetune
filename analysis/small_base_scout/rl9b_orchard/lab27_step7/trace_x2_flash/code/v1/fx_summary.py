"""Counts for the batch page (read-only): python fx_summary.py W SCORE_DIR > summary.md
Units and replies from W/run, usage from W/ledger.tsv, yield and screen from SCORE_DIR."""
import collections
import glob
import hashlib
import json
import os
import sys
import time

W, SC = sys.argv[1:3]
S = [json.loads(l) for l in open(W + "/x2/states_x2.jsonl", encoding="utf-8") if l.strip()]
sids = {e["sid"] for e in S}
orders = sorted(int(e["order"]) for e in S)
P = lambda *a: print(*a)
P("# x2 Flash batch: counts (%s)\n" % time.strftime("%F %T"))
P("States in the list: %d (orders %d-%d); by phase %s" % (len(S), orders[0], orders[-1],
                                                           dict(collections.Counter(e["phase"] for e in S))))
# units
why, ndec, calls, t_span = collections.Counter(), [], [], []
for p in glob.glob(W + "/run/done/*.json"):
    m = json.load(open(p))
    if m.get("sid") not in sids:
        continue
    why[m.get("why") or ("final_fail" if m.get("final_fail") else "?")] += 1
    if m.get("n_dec") is not None:
        ndec.append(m["n_dec"]); calls.append(m["calls_made"]); t_span.append((m["started"], m["end"]))
cfiles = [p for p in glob.glob(W + "/run/C/*.jsonl") if os.path.basename(p).split("__")[0] in sids]
P("\nUnits: %d finished of %d (C files %d); ended by %s; decisions %d (mean %.2f a unit), counted calls %d" % (
    sum(why.values()), 2 * len(S), len(cfiles), dict(why), sum(ndec), sum(ndec) / max(1, len(ndec)), sum(calls)))
if t_span:
    P("Unit wall clock: first start %s, last end %s (%.0f min)" % (
        time.strftime("%F %T", time.localtime(min(a for a, _ in t_span))),
        time.strftime("%F %T", time.localtime(max(b for _, b in t_span))),
        (max(b for _, b in t_span) - min(a for a, _ in t_span)) / 60))
kinds, fin, prov, model = collections.Counter(), collections.Counter(), collections.Counter(), collections.Counter()
n = over = overcap = withheld = art = fc = 0
tq, lat, solve = [], [], []
for p in cfiles:
    recs = [json.loads(l) for l in open(p, encoding="utf-8")]
    at = (recs[0].get("branch") or {}).get("at_decision") or 0
    for r in [x for x in recs if x.get("type") == "decision"][at:]:
        rep = r.get("reply") or {}
        api = rep.get("api") or {}
        n += 1
        kinds[r["outcome"]["kind"]] += 1
        fin[str(rep.get("finish_reason"))] += 1
        prov[str(api.get("provider"))] += 1
        model[str(api.get("model"))] += 1
        over += bool(api.get("over_think_budget")); overcap += bool(api.get("over_answer_cap"))
        withheld += bool(api.get("reasoning_withheld")); art += bool(api.get("provider_artefact")); fc += bool(rep.get("forced_close"))
        tq.append(api.get("think_qwen_tokens") or 0); lat.append(rep.get("latency_s") or 0)
        if r["outcome"].get("solve_wall_s") is not None:
            solve.append(r["outcome"]["solve_wall_s"])
q = lambda xs, p: sorted(xs)[min(len(xs) - 1, int(p * len(xs)))] if xs else None
P("\nReplies in the units: %d; outcome kinds %s" % (n, dict(kinds)))
P("- rationale over the think budget (9B tokens of reasoning + close > 8,000; never a row): %d (%.1f%%)" % (over, 100.0 * over / max(1, n)))
P("- answer over 1,024 tokens: %d; finish_reason %s; forced close %d" % (overcap, dict(fin), fc))
P("- reasoning not returned as open text: %d; DeepSeek special-token text: %d" % (withheld, art))
P("- provider answered %s; model answered %s" % (dict(prov), dict(model)))
P("- think 9B tokens p50 %s p90 %s max %s; API latency s p50 %s p90 %s; solve wall s p50 %s p90 %s mean %.1f (%d solves)" % (
    q(tq, .5), q(tq, .9), max(tq) if tq else None, q(lat, .5), q(lat, .9), q(solve, .5), q(solve, .9),
    sum(solve) / max(1, len(solve)), len(solve)))
# ledger
L = collections.defaultdict(lambda: [0, 0.0, 0, 0, 0, 0])
ts = []
for l in open(W + "/ledger.tsv", encoding="utf-8"):
    c = l.rstrip("\n").split("\t")
    if len(c) < 11:
        continue
    u = c[1]
    part = "pilot" if u.startswith("pilot_") else ("batch" if u.split("__")[0] in sids else "dry units")
    for k in (part, "all"):
        a = L[k]
        a[0] += 1; a[1] += float(c[10]); a[2] += int(c[6]); a[3] += int(c[7]); a[4] += int(c[8]); a[5] += int(c[9])
    if part == "batch":
        ts.append(c[0])
P("\n| ledger part | API answers with usage | USD | prompt tokens | completion tokens | of which reasoning | cached prompt tokens |\n|---|---|---|---|---|---|---|")
for k in ("pilot", "dry units", "batch", "all"):
    a = L[k]
    P("| %s | %d | %.4f | %d | %d | %d | %d |" % (k, a[0], a[1], a[2], a[3], a[4], a[5]))
if ts:
    P("\nBatch API calls from %s to %s" % (min(ts), max(ts)))
for p in sorted(glob.glob(W + "/run/pass_*.json")):
    e = json.load(open(p))
    P("pass %s: spent %.4f (key %.4f), cap_closed %s, halt %s, units_left %s, elapsed %s s" % (
        e["attempt"], e["spent"], e["spent_key"], e["cap_closed"], e["halt"], e["units_left"], e["elapsed_s"]))
# score
P("\n## Yield (t1c_yield.py)\n")
P(open(SC + "/yield.md", encoding="utf-8").read())
P("27B on the previous batch (drc xscore 1214_1017): 176 states scored, 22 both-rule (expectation 11.73), 81 either; "
  "267 replies -> 124 on the parent path -> 97 not force-closed -> 91 rows.\n")
P("## Screen (build_rows_t1c.py report.md)\n")
P(open(SC + "/t1c/report.md", encoding="utf-8").read())
dr = collections.Counter(json.loads(l)["removed_by"] for l in open(SC + "/t1c/drops.jsonl", encoding="utf-8") if l.strip())
P("drops.jsonl: %s" % dict(dr))
rows = [json.loads(l) for l in open(SC + "/t1c/rows_t1c.jsonl", encoding="utf-8") if l.strip()]
bar = sum(any("｜" in (m.get("content") or "") + (m.get("reasoning_content") or "") for m in r["messages"]) for r in rows)
P("\nRows: %d; teacher_model %s; rows holding a fullwidth bar anywhere in their messages: %d; source %s" % (
    len(rows), dict(collections.Counter(r.get("teacher_model") for r in rows)), bar,
    dict(collections.Counter(r.get("source") for r in rows))))
P("Rows file: %s  sha1 %s  bytes %d" % (SC + "/t1c/rows_t1c.jsonl",
                                         hashlib.sha1(open(SC + "/t1c/rows_t1c.jsonl", "rb").read()).hexdigest(),
                                         os.path.getsize(SC + "/t1c/rows_t1c.jsonl")))
summ = json.load(open(SC + "/summary.json"))
P("States incomplete at scoring (a unit missing): %d; continuation errors: %d" % (
    len(summ.get("states_incomplete") or []), len(summ.get("continuation_errors") or [])))
