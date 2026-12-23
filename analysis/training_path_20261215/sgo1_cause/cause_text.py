"""SGO1_CAUSE item 4 (and the pairs of item 5) from the episode logs rollouts_sgo/step*/ (CPU; no model).
cause_text.py TOKENIZER OUT_JSON PAIRS_DIR
Per reply (first learner decision of a session = j = 0; and the 27B's own prefix decisions of the same episodes):
  think tokens (9B tokenizer on the reasoning text), calculation lines (lines with '='), distinct domain action calls
  written in the reasoning (VERB(args) with an upper-case verb), repeated left-hand sides of '=' lines (a quantity
  computed again), forecast sentences (sgo_forecast.forecast_spans)."""
import glob, json, os, re, sys
from collections import defaultdict
import numpy as np
from transformers import AutoTokenizer
sys.path.insert(0, "/project/community/wxu2/dopt_b1_9b/impl_sgo1L")
from dopt_rl.sgo_forecast import forecast_spans
tok = AutoTokenizer.from_pretrained(sys.argv[1]); OUT, PD = sys.argv[2], sys.argv[3]
os.makedirs(PD, exist_ok=True)
R9 = "/project/community/wxu2/dopt_b1_9b"
CALL = re.compile(r"\b([A-Z][A-Z0-9_]{2,})\(([^()\n]{0,160})\)")
def fam_of(p):
    return "T1pub" if p.startswith("T1pub") else ("T4" if p.startswith("T4") else p.split("_")[0])
def metrics(fam, text):
    lines = [l for l in text.split("\n")]
    eq = [l for l in lines if "=" in l and "==" not in l]
    lhs = [re.sub(r"\s+", " ", l.split("=")[0]).strip().lower()[-60:] for l in eq]
    lhs = [x for x in lhs if len(x) >= 2]
    seen, rep = set(), 0
    for x in lhs:
        rep += x in seen; seen.add(x)
    calls = {re.sub(r"\s+", "", a + "(" + b + ")") for a, b in CALL.findall(text)}
    n = len(tok.encode(text, add_special_tokens=False))
    return {"tok": n, "eq": len(eq), "calls": len(calls), "rep": rep, "fc": len(forecast_spans(fam, text))}
recs = []
for run, last in (("sgo1", 5), ("sgo1L", 6)):
    for step in range(1, last + 1):
        for f in glob.glob(f"{R9}/{run}/rollouts_sgo/step{step:05d}/*.jsonl"):
            try:
                L = [json.loads(l) for l in open(f)]
            except Exception:
                continue
            h = L[0]; br = h.get("branch") or {}
            if not br:
                continue
            at = int(br.get("at_decision", 0)); state = f"{br.get('from_episode')}@{at}"
            fam = fam_of(str(h.get("problem_id")))
            for x in L:
                if x.get("type") != "decision":
                    continue
                rp = x.get("reply") or {}
                if not isinstance(rp, dict) or not rp.get("reasoning"):
                    continue
                t = int(x.get("t", -1))
                who = "learner" if t == at else ("teacher27b" if t < at else None)
                if who is None:
                    continue
                if who == "teacher27b" and step != 1:
                    continue
                m = metrics(fam, rp["reasoning"])
                recs.append({"run": run, "step": step, "who": who, "state": state, "fam": fam, "file": os.path.basename(f),
                             "think_end": rp.get("think_end"), "think_tokens": rp.get("think_tokens"), **m,
                             "text": rp["reasoning"] if who == "learner" else None})
def agg(R):
    if not R:
        return None
    T = sum(r["tok"] for r in R) / 1000.0
    return {"n": len(R), "mean_tok": float(np.mean([r["tok"] for r in R])), "budget": sum(r["think_end"] == "budget" for r in R),
            **{f"{k}_per1k": sum(r[k] for r in R) / T for k in ("eq", "calls", "rep", "fc")},
            **{f"{k}_per_reply": float(np.mean([r[k] for r in R])) for k in ("eq", "calls", "rep", "fc")}}
out = {"all": {}, "matched": {}}
for run, last in (("sgo1", 5), ("sgo1L", 6)):
    for fam in ("T4", "T1pub"):
        for step in range(1, last + 1):
            out["all"][f"{run}|{fam}|u{step}"] = agg([r for r in recs if r["run"] == run and r["fam"] == fam and r["step"] == step and r["who"] == "learner"])
        out["all"][f"27B-prefix|{fam}|{run}"] = agg([r for r in recs if r["run"] == run and r["fam"] == fam and r["who"] == "teacher27b"])
        for late in ([last - 1, last] if run == "sgo1L" else [last]):
            s1 = {r["state"] for r in recs if r["run"] == run and r["fam"] == fam and r["step"] == 1 and r["who"] == "learner"}
            sl = {r["state"] for r in recs if r["run"] == run and r["fam"] == fam and r["step"] == late and r["who"] == "learner"}
            both = s1 & sl
            out["matched"][f"{run}|{fam}|u1-vs-u{late}"] = {"states": len(both),
                "u1": agg([r for r in recs if r["run"] == run and r["fam"] == fam and r["step"] == 1 and r["who"] == "learner" and r["state"] in both]),
                f"u{late}": agg([r for r in recs if r["run"] == run and r["fam"] == fam and r["step"] == late and r["who"] == "learner" and r["state"] in both])}
# pairs: sgo1L u1 vs u6 (u5 where u6 lacks the state), same state, both closed, the later one longer; 3 per family,
# chosen as the states with the median length gain among those pairs (not the extremes)
pairs = []
for fam in ("T4", "T1pub"):
    cand = []
    for late in (6, 5):
        A = defaultdict(list); B = defaultdict(list)
        for r in recs:
            if r["run"] == "sgo1L" and r["fam"] == fam and r["who"] == "learner" and r["think_end"] == "closed":
                if r["step"] == 1: A[r["state"]].append(r)
                if r["step"] == late: B[r["state"]].append(r)
        for s in A:
            if s in B and s not in {c[1] for c in cand}:
                a = min(A[s], key=lambda r: r["tok"]); b = max(B[s], key=lambda r: r["tok"])
                if b["tok"] > a["tok"] and b["tok"] <= 7000:
                    cand.append((b["tok"] - a["tok"], s, late, a, b))
    cand.sort(key=lambda c: c[0])
    mid = len(cand) // 2
    for c in cand[max(0, mid - 1):mid + 2]:
        gain, s, late, a, b = c
        nm = f"{fam}_{len([p for p in pairs if p['fam'] == fam]) + 1}"
        open(os.path.join(PD, nm + "_u1.txt"), "w").write(a["text"]); open(os.path.join(PD, nm + f"_u{late}.txt"), "w").write(b["text"])
        pairs.append({"name": nm, "fam": fam, "state": s, "late": late, "u1_tok": a["tok"], "late_tok": b["tok"], "gain": gain,
                      "u1_file": a["file"], "late_file": b["file"], "u1": {k: a[k] for k in ("eq", "calls", "rep", "fc")},
                      "late_m": {k: b[k] for k in ("eq", "calls", "rep", "fc")}})
    out.setdefault("pair_candidates", {})[fam] = len(cand)
out["pairs"] = pairs
json.dump(out, open(OUT, "w"), indent=1)
print("records", len(recs), "pairs", [(p["name"], p["u1_tok"], p["late_tok"]) for p in pairs])
