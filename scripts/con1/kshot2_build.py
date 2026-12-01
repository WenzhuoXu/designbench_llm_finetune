"""kshot2 rows (coordinator's build order 12-01, CPU): in-context simulator results with the prediction on the
model-written side, in the published phase-0 SIB form.

    python kshot2_build.py --states states.jsonl.gz --out DIR [--p-per-family 213] [--r-per-family 64] [--seed 0]
        [--check-queries queries_v3_inv2cs.jsonl --check-states test_states.jsonl.gz]

States: transitions.py scripted (half best-by-Phi, half uniform legal moves; every legal move simulated; 2 off-grid /
off-menu moves per state; max 14 moves) on kshot1's problem list minus test / dev problems, families circuit2 frame3d2
grid2 seir2 traffic2.
Per state, the asked move: build_rows.pick_moves(st, 8, rng) (own none, the 2 best legal applied, 2 off-grid /
off-menu, uniform legal for the rest, shuffled), the first one that is applied and has >= 1 weight-1 up/down line (a
coupled metric, i.e. outside facets.DIRECT, unflagged, true direction up or down).
Siblings: k ~ uniform{2..6}, drawn uniformly from the state's stored legal moves (src 'legal', a stored result) minus
the asked move and every move sharing an element with it (phase0_build.elements; circuit2 included: no same-element
sibling is ever shown); fewer when the pool is smaller (counted).
User text (phase-0 SIB form): consequence_user(state user) + '\\n\\n' + phase0_build.HEAD + '\\n\\n' + the k CHECK RESULT
messages one blank line apart + targets.question('dir', move, True, sorted(metrics0), defined=False).
P rows (supervise 'answer_nothink', conseq_format.encode_answer_nothink: enable_thinking=False): the answer in the base's
own dir layout:
    VERDICT: applied / FEASIBLE AFTER: yes|no / VIOLATED AFTER: <the result's VIOLATED constraints, or none> / CHANGES:
    then 'metric: up|down|same' for every named metric, sorted; 'same' = |relative change| < 1e-5 (tdir).
  Weights: 1 on the direction word of coupled, unflagged lines; 0 on the whole line of flagged metrics (subthreshold:
  true up/down but |rel| < 1e-3; exogenous: kshot1_build.exo_metrics; seir2 pop_conservation_err, peak_day; traffic2
  max_density_err); fixed .01 on everything else (' applied', FEASIBLE / VIOLATED lines, DIRECT lines, wording,
  '<|im_end|>').
R rows: the same prompt construction on another turn (state) of the same problem; written as prompts
(r_prompts.jsonl: system, user; rendered later with the default template = the xhigh reasoning line, open think) for
the base's think samples (kshot2_rthink.py).
Selection, per family: problems in a seeded order; P: the first --p-per-family problems with an eligible state, one
state each, drawn uniformly among the problem's eligible states; R: --r-per-family of those problems with a second
eligible state (seeded), that state drawn uniformly among the others.
Outputs: DIR/p_rows.jsonl, DIR/r_prompts.jsonl, DIR/build.json (counts).
"""
import argparse
import collections
import gzip
import json
import os
import random
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import facets  # noqa: E402
import targets  # noqa: E402
from build_rows import pick_moves  # noqa: E402
from conseq_lib import consequence_user  # noqa: E402
from kshot1_build import LABEL, exo_metrics, num, tdir  # noqa: E402
from phase0_build import HEAD, elements, is_legal  # noqa: E402

FIXED = 0.01


def violated_after(result: str) -> list:
    """The constraints the CHECK RESULT message marks VIOLATED (status block order)."""
    i = result.find("CONSTRAINT STATUS")
    if i < 0:
        return []
    j = result.find("\n\n", i)
    out = []
    for line in result[i:j if j > 0 else len(result)].splitlines()[1:]:
        w = line.split()
        if w and "VIOLATED" in line:
            out.append(w[0])
    return out


def line_kind(st, m, k, exo):
    """'w1' (coupled, unflagged), 'direct', 'flag' or 'nonnum' for metric k under move m."""
    b, a = st["metrics0"].get(k), (m.get("metrics_after") or {}).get(k)
    if not (num(b) and num(a)):
        return "nonnum"
    if k in LABEL.get(st["variant"], ()) or k in exo:
        return "flag"
    if tdir(float(b), float(a)) != "same" and abs(float(a) - float(b)) < 1e-3 * abs(float(b)):
        return "flag"                                   # subthreshold
    if k in facets.DIRECT.get(st["variant"], set()):
        return "direct"
    return "w1"


def asked_move(st, rng, exo):
    for m in pick_moves(st, 8, rng):
        if m["verdict"] == "refused" or not m.get("metrics_after"):
            continue
        if any(line_kind(st, m, k, exo) == "w1" and tdir(float(b), float(m["metrics_after"][k])) != "same"
               for k, b in st["metrics0"].items()):
            return m
    return None


def answer(st, m, exo, C):
    viol = violated_after(m["result"])
    feas = bool(m.get("feasible"))
    if feas != (not viol):
        C["feasible flag disagrees with the VIOLATED lines"] += 1
    head = "VERDICT: applied\nFEASIBLE AFTER: %s\nVIOLATED AFTER: %s\nCHANGES:\n" % (
        "yes" if feas else "no", ", ".join(viol) if viol else "none")
    text, spans = head, []
    names = sorted(st["metrics0"])
    for n_i, k in enumerate(names):
        kind = line_kind(st, m, k, exo)
        b, a = st["metrics0"].get(k), (m.get("metrics_after") or {}).get(k)
        d = tdir(float(b), float(a)) if kind != "nonnum" else "same"
        line = "%s: %s" % (k, d)
        s0 = len(text)
        if kind == "w1":
            spans.append((s0 + len(k) + 2, s0 + len(line), 1.0))
            C["w1 lines %s" % d] += 1
        elif kind in ("flag", "nonnum"):
            spans.append((s0, s0 + len(line), 0.0))
        C["lines " + kind] += 1
        text += line + ("\n" if n_i < len(names) - 1 else "")
    return text, spans


def prompt_for(st, m, rng, C):
    el = elements(m["move"])
    pool = [x for x in st["moves"] if is_legal(x) and x["move"] != m["move"] and not (elements(x["move"]) & el)]
    k = rng.randint(2, 6)
    if len(pool) < k:
        C["fewer siblings than k"] += 1
    sib = rng.sample(pool, min(k, len(pool)))
    user = consequence_user(st["user"])
    if "YOUR MOVE" in user or "<action>" in user:
        raise ValueError("move-request text left in %s" % st["sid"])
    user += "\n\n" + HEAD + "\n\n" + "\n\n".join(x["result"].strip() for x in sib)
    user += targets.question("dir", m["move"], True, sorted(st["metrics0"]), defined=False)
    return user, sib


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--states", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--families", nargs="+", default=["circuit2", "frame3d2", "grid2", "seir2", "traffic2"])
    ap.add_argument("--p-per-family", type=int, default=213)
    ap.add_argument("--r-per-family", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--check-queries")
    ap.add_argument("--check-states")
    a = ap.parse_args()
    if a.check_queries and a.check_states:             # the phase-0 user text = consequence_user(test state user)
        Q = {}
        for l in open(a.check_queries, encoding="utf-8"):
            q = json.loads(l)
            Q[q["sid"]] = q["user"]
        n_eq = n = 0
        for l in gzip.open(a.check_states, "rt", encoding="utf-8"):
            st = json.loads(l)
            if st["sid"] in Q and st["variant"] in a.families:
                n += 1
                n_eq += consequence_user(st["user"]) == Q[st["sid"]]
                if n >= 50:
                    break
        print("check: consequence_user(test state user) == arm-D query user on %d / %d test states" % (n_eq, n))
        if n_eq != n:
            raise SystemExit("the user text does not match the phase-0 form")
    by = collections.defaultdict(lambda: collections.defaultdict(list))
    for p in a.states:
        for l in gzip.open(p, "rt", encoding="utf-8"):
            if l.strip():
                st = json.loads(l)
                if st["variant"] in a.families and st.get("split") == "train":
                    by[st["variant"]][st["problem_id"]].append(st)
    os.makedirs(a.out, exist_ok=True)
    C = collections.Counter()
    stats = {}
    with open(os.path.join(a.out, "p_rows.jsonl"), "w", encoding="utf-8") as fp, \
            open(os.path.join(a.out, "r_prompts.jsonl"), "w", encoding="utf-8") as fr:
        for f in a.families:
            probs = sorted(by[f])
            random.Random("kshot2-probs|%d|%s" % (a.seed, f)).shuffle(probs)
            p_rows, r_cand = [], []
            for pid in probs:
                if len(p_rows) >= a.p_per_family:
                    break
                elig = []
                for st in sorted(by[f][pid], key=lambda s: s["t"]):
                    exo = exo_metrics(st)
                    m = asked_move(st, random.Random("kshot2-ask|%d|%s" % (a.seed, st["sid"])), exo)
                    if m is not None:
                        elig.append((st, m, exo))
                C[f + " problems tried"] += 1
                C[f + " states"] += len(by[f][pid])
                C[f + " eligible states"] += len(elig)
                if not elig:
                    C[f + " problems with no eligible state"] += 1
                    continue
                rng = random.Random("kshot2-pick|%d|%s" % (a.seed, pid))
                i = rng.randrange(len(elig))
                st, m, exo = elig[i]
                rs = random.Random("kshot2-sib|%d|%s" % (a.seed, st["sid"]))
                user, sib = prompt_for(st, m, rs, C)
                text, spans = answer(st, m, exo, C)
                p_rows.append({"messages": [{"role": "system", "content": st["system"]},
                                            {"role": "user", "content": user},
                                            {"role": "assistant", "content": text, "supervise_spans": spans,
                                             "fixed_weight": FIXED}],
                               "supervise": "answer_nothink", "domain": f, "tier": "kshot2_p", "sid": st["sid"],
                               "instance": pid, "kshot2": {"move": m["move"], "src": m["src"], "t": st["t"],
                                                           "k": len(sib), "siblings": [x["move"] for x in sib],
                                                           "exo": sorted(exo)}})
                C["%s P depth t=%d" % (f, st["t"])] += 1
                if len(elig) >= 2:
                    others = [x for j, x in enumerate(elig) if j != i]
                    r_cand.append((pid, others))
            rr = random.Random("kshot2-r|%d|%s" % (a.seed, f))
            rr.shuffle(r_cand)
            r_rows = []
            for pid, others in r_cand[:a.r_per_family]:
                st, m, exo = others[random.Random("kshot2-rpick|%d|%s" % (a.seed, pid)).randrange(len(others))]
                rs = random.Random("kshot2-rsib|%d|%s" % (a.seed, st["sid"]))
                user, sib = prompt_for(st, m, rs, C)
                r_rows.append({"sid": st["sid"], "variant": f, "problem_id": pid, "system": st["system"], "user": user,
                               "metrics0": st["metrics0"], "move": m["move"], "t": st["t"], "k": len(sib)})
            for r in p_rows:
                fp.write(json.dumps(r, ensure_ascii=False) + "\n")
            for r in r_rows:
                fr.write(json.dumps(r, ensure_ascii=False) + "\n")
            stats[f] = {"P": len(p_rows), "R": len(r_rows), "R candidates": len(r_cand),
                        "P k mean": sum(r["kshot2"]["k"] for r in p_rows) / max(1, len(p_rows)),
                        "P user chars mean": sum(len(r["messages"][1]["content"]) for r in p_rows) / max(1, len(p_rows)),
                        "P asked src": dict(collections.Counter("/".join(r["kshot2"]["src"]) for r in p_rows))}
            print("  %-9s P %3d R %2d (R candidates %d) | k mean %.2f | user chars %.0f | asked src %s" % (
                f, len(p_rows), len(r_rows), len(r_cand), stats[f]["P k mean"], stats[f]["P user chars mean"],
                stats[f]["P asked src"]), flush=True)
    for k in sorted(C):
        print("  %s: %d" % (k, C[k]))
    json.dump({"families": stats, "counts": dict(C), "seed": a.seed}, open(os.path.join(a.out, "build.json"), "w"),
              indent=1)
    print("KSHOT2_BUILD_DONE")


if __name__ == "__main__":
    main()
