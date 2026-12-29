"""Task 4.2 (review 12-29, TASKS_round4.md): deterministic counts from stored held-out T4 episodes, seeds 0-2, lines
fcr1g17 / base27b / teacher / cs4, boards 0108 0051 0031 0024 0044 0018 (round 8, Task 8.8: env BOARDS = any board list,
e.g. all ten held-out boards; env CS4_FIN = finisher tag of cs4's stored finishes, "cs4" once r8_cpu.sh wrote them).

Per episode (calls = charged decisions in order, call 0 = the supplied start designs, as dopt.score.trajectory counts):
  1. spreader count (regions with a sheet) and spreader cost (native cost_usd[1]) of the incumbent at the first feasible
     call and of the incumbent held at call B = 40; total cost (objective) beside them.
  2. q at the first feasible call, raw q_40 (readout_d.episode on the record file), finished q_40 = dopt.score.q_of of
     min(raw incumbent cost, finisher end_format_r2 cost when feasible) from done_c2/fin/T4 (score_c2.py rule);
     "not stored" where no finisher file exists (cs4).
  3. calls ffc+1..B: raised the incumbent (solve, feasible, cheaper than the incumbent) / refused / evaluated without gain
     (solve, feasible, not cheaper) / infeasible (solve, not feasible) / malformed; revisits = uncharged decisions after
     call ffc up to call B (they cost no call).
  4. refused calls 1..B by category of the refusal text: spacing (footprints closer than / pads overlap), keep-out,
     edge (edge clearance), rail (component on the cold-plate rail), other (listed by kind); also for calls ffc+1..B.
Round 9 (Tasks 9.5-9.7), env overrides, defaults unchanged:
  T42_LINES = "name=episode_pattern(%s board, %d seed)=fin_tag[,fin_tag...];..." replaces the four lines (fin tag empty = not
  stored); several fin tags are tried per seed (e.g. fcr1g17,fcr1g17_s35,fcr1g17_s68) and exactly one file must match;
  T42_FIN = finisher file pattern (board, tag, board, seed); T42_SEEDS = seed list (default "0 1 2"); T42_TITLE = md title.
  BOARDS may name full problem ids (then T42_LINES / T42_FIN patterns take the full id).
  An episode with no feasible design by call B and no finisher file has finished q_40 = 0 (score_c2.py rule).
usage: PYTHONPATH=code/pair3k:code:HARNESS python task42.py PROBLEMS.jsonl OUT_PREFIX
"""
import collections, glob, json, os, re, statistics, sys
import readout_d as R
from dopt.score import q_of

B_ = os.environ.get("BOARDS", "0108 0051 0031 0024 0044 0018").split()
D = {"fcr1g17": ("seeds_ext/meas_fcr1g17_T4/runs/episodes_T4/fcr1_qwen35_9b_g17/T4_board_%s__s%d.jsonl", "fcr1g17"),
     "base27b": ("meas_27b/runs/episodes_T4/base_qwen38/T4_board_%s__s%d.jsonl", "27b"),
     "teacher": ("rev1229/teacher_dsv41f/T4_board_%s__s%d.jsonl", "teacher"),
     "cs4": ("rev1229/cs4_sft/episodes_T4/cs4_qwen35_9b_ft1/T4_board_%s__s%d.jsonl", os.environ.get("CS4_FIN") or None)}
FIN = "fin/T4/T4_board_%s/%s__T4_board_%s__*__s%d.json"
if os.environ.get("T42_LINES"):
    D = {}
    for spec in os.environ["T42_LINES"].split(";"):
        nm, pat, tag = spec.split("=")
        D[nm] = (pat, tag or None)
FIN = os.environ.get("T42_FIN", FIN)
SEEDS = [int(x) for x in os.environ.get("T42_SEEDS", "0 1 2").split()]
TITLE = os.environ.get("T42_TITLE", "Task 4.2 counts (stored held-out T4 episodes, seeds 0-2)")
CATS = [("spacing", ("footprints closer than", "pads overlap")), ("keep-out", ("overlaps keep-out",)),
        ("edge", ("edge clearance",)), ("rail", ("cold-plate rail",))]
OTHER = [("sink pad leaves cold-plate zone", "leaves the cold-plate zone"), ("sheet thickness out of range", "sheet thickness"),
         ("k outside legal range", "legal range"), ("argument count", "argument(s)"), ("empty bundle", "empty bundle"),
         ("not a VERB(args) edit / unknown verb", ("not a VERB", "unknown verb")), ("unknown component", "must be one of")]


def reasons(o):
    s = str(o.get("reason"))
    m = re.search(r"resulting design: refused \((.*)\)$", s)
    if m:
        return [m.group(1)]
    p = [x for x in re.split(r"; \[\d+\] ", s) if "applicable" not in x and not x.startswith("bundle refused")]
    return p or [s]


def cat(o):
    rs = reasons(o)
    cs = []
    for t in rs:
        c = next((n for n, keys in CATS if any(k in t for k in keys)), None)
        if c is None:
            c = "other: " + next((n for n, k in OTHER if any(x in t for x in ((k,) if isinstance(k, str) else k))), "unlisted")
        cs.append(c)
    return cs[0], len(set(cs)) > 1


def spr(design, res):
    n = sum(1 for v in design["spreader"].values() if v is not None)
    c = res["diagnostics"]["native"]["cost_usd"]
    return {"n_spreader": n, "spreader_cost": c[1], "cost": res["objective"]}


def one(path, prob, fin_tag, board, seed):
    recs = [json.loads(l) for l in open(path) if l.strip()]
    h = recs[0]; B = int(h["budget_B"])
    foot = recs[-1]
    assert foot.get("type") == "footer" and not foot.get("failed"), path
    e = R.episode(path, prob)
    inc = None  # (result, design)
    better = lambda res: res["feasible"] and res["objective"] is not None and (inc is None or res["objective"] < inc[0]["objective"])
    for r in recs:
        if r.get("type") == "supplied" and better(r["node"]["result"]):
            inc = (r["node"]["result"], r["node"]["design"])
    ffc = 0 if inc else None
    at_ffc = spr(inc[1], inc[0]) if inc else None
    calls = 0
    post = collections.Counter(); ref_all = collections.Counter(); ref_post = collections.Counter(); mixed = 0
    for r in recs:
        if r.get("type") != "decision":
            continue
        o = r["outcome"]
        if not o["charged"]:
            if ffc is not None and calls < B:
                post["revisit (uncharged)"] += 1
            continue
        calls += 1
        if calls > B:
            break
        k = o["kind"]
        if k == "refused":
            c, mx = cat(o); mixed += mx; ref_all[c] += 1
            if ffc is not None:
                ref_post[c] += 1
        if k in ("solve", "divergence", "archive") and r.get("node"):
            res = r["node"]["result"]
            if better(res):
                if ffc is not None:
                    post["raised incumbent"] += 1
                inc = (res, r["node"]["design"])
                if ffc is None:
                    ffc = calls; at_ffc = spr(inc[1], inc[0])
            elif ffc is not None:
                post["evaluated, no gain" if res["feasible"] else "infeasible"] += 1
        elif ffc is not None and calls > ffc:
            post["refused" if k == "refused" else k] += 1
    assert ffc == e["ffc"], (path, ffc, e["ffc"])
    out = {"board": board, "seed": seed, "ffc": ffc, "at_ffc": at_ffc, "at_B": spr(inc[1], inc[0]) if inc else None,
           "q_ffc": e["q"][ffc] if ffc is not None else None, "q_B_raw": e["q"][B], "post": dict(post),
           "refused_all": dict(ref_all), "refused_post": dict(ref_post), "refusals_mixed_kinds": mixed}
    if fin_tag is None:
        out["q_B_fin"] = "not stored"
    else:
        fs = [f for t in fin_tag.split(",") for f in glob.glob(FIN % (board, t, board, seed))]
        if not fs and inc is None:
            out["q_B_fin"] = 0.0; out["fin_file"] = None
            return out
        assert len(fs) == 1, (FIN % (board, fin_tag, board, seed), fs)
        o = json.load(open(fs[0])); ef = o.get("end_format_r2") or {}
        raw = inc[0]["objective"] if inc else None
        fin = float(ef["objective"]) if ef.get("feasible") and ef.get("objective") is not None else None
        best = min(x for x in (raw, fin) if x is not None) if (raw is not None or fin is not None) else None
        out["q_B_fin"] = q_of(best, True, prob) if (best is not None and raw is not None) else 0.0
        out["fin_file"] = fs[0]
    return out


probs = {json.loads(l)["problem_id"]: json.loads(l) for l in open(sys.argv[1]) if l.strip()}
res = {}
for ln, (pat, tag) in D.items():
    for b in B_:
        for s in SEEDS:
            res.setdefault(ln, []).append(one(pat % (b, s), probs[b if b in probs else "T4_board_" + b], tag, b, s))
json.dump(res, open(sys.argv[2] + ".json", "w"), indent=1)
mean = lambda xs: statistics.mean(xs) if xs else None
L = ["# " + TITLE, ""]
for ln, rows in res.items():
    L += ["## " + ln, "", "| board | seed | ffc | spr n / cost / total @ffc | spr n / cost / total @40 | q@ffc | q40 raw | q40 fin | raised | no gain | infeas | refused | malformed | revisit |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    f3 = lambda d: "%d / %.3f / %.3f" % (d["n_spreader"], d["spreader_cost"], d["cost"]) if d else "-"
    for r in rows:
        p = r["post"]; qf = r["q_B_fin"]
        L.append("| %s | %d | %s | %s | %s | %s | %.3f | %s | %d | %d | %d | %d | %d | %d |" % (
            r["board"], r["seed"], r["ffc"], f3(r["at_ffc"]), f3(r["at_B"]),
            "%.3f" % r["q_ffc"] if r["q_ffc"] is not None else "-", r["q_B_raw"],
            "%.3f" % qf if isinstance(qf, float) else qf, p.get("raised incumbent", 0), p.get("evaluated, no gain", 0),
            p.get("infeasible", 0), p.get("refused", 0), p.get("malformed", 0), p.get("revisit (uncharged)", 0)))
    ra = collections.Counter(); rp = collections.Counter()
    for r in rows:
        ra.update(r["refused_all"]); rp.update(r["refused_post"])
    L += ["", "refused calls 1-40 by category: " + ", ".join("%s %d" % kv for kv in sorted(ra.items())),
          "", "refused calls after first feasible: " + ", ".join("%s %d" % kv for kv in sorted(rp.items())),
          "", "refused calls with reasons of more than one category: %d" % sum(r["refusals_mixed_kinds"] for r in rows), ""]
open(sys.argv[2] + ".md", "w").write("\n".join(L) + "\n")
print("\n".join(L))
