"""kshot1 stage A rows (coordinator's order 11-30): in-context simulator results as training text (CPU).

    python kshot1_build.py --states S1 [S2 ...] --test-queries queries_v3_inv2cs.jsonl --out DIR \\
        [--families circuit2 frame3d2 grid2 seir2 traffic2 engibench] [--per-family 200] [--dev-per-family 20]
        [--k 12] [--seed 0]

A row (supervise 'user_spans', conseq_format.encode_user_spans): [system, user], no assistant turn. user = arm D's user
text for the state (conseq_lib.consequence_user: no move request; checked free of 'YOUR MOVE' and '<action>') +
'\\n\\nSIMULATOR RESULTS (other moves at this state, each simulated on a copy of the current design):\\n\\n' + k stored
CHECK RESULT messages, one blank line apart, of k legal moves on k different elements (phase0_build.elements; drawn
with random.Random('kshot1|seed|sid'), greedily over a shuffled order). No question.
Loss weights (character spans of the user text; conseq_format turns them into token weights, a token taking the largest
weight of the spans it overlaps, 0 outside every span):
  1    in each result: the leading two significant digits of every after-value (CONSTRAINT STATUS value column and the
       '-> after' value of EFFECT OF THIS MOVE; with the sign, leading zeros, decimal point and any exponent) and the
       status / direction words (VIOLATED, most severe, the yes / no of 'Feasible after this move', refused)
  .05  the rest of each result's fixed wording (metric names, before-values, limits, headings, the rest of each number)
  0    the move strings; whole lines of flagged metrics; the state text before the results block
Flagged lines, with make_line_flags.py's and make_solve_flags.py v1's rules applied to pool states (the test-set file
line_flags_v3_inv2cs_plus_solve.tsv cannot name pool lines): exogenous (the state's metric takes the same after-value
under every applied stored move and differs from before), subthreshold (true direction up / down but relative change
< 1e-3), and needs_solve v1 (engibench overlap1, overlap2, total_overlap, coupling_loss, compliance, thermal_compliance,
peak_temperature); and the seir2 label defects pop_conservation_err (a float residual) and peak_day (an argmax-day
index) (coordinator 11-30). EngiBench heatconduction2d states (metrics0 has peak_temperature) are left out (thermal2's physics).
grid2op and photonics are not built: after the solve flags only bookkeeping lines remain.
States: split 'train', a problem outside the test set, at least k legal moves with a stored result on k different
elements. Training rows: per family --per-family states, one per problem first (random order), then further states of
the same problems; dev rows: --dev-per-family states of problems not used in training.
Outputs: DIR/train.jsonl, DIR/dev.jsonl, DIR/build.json (counts).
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
from conseq_lib import consequence_user  # noqa: E402
from phase0_build import elements, HEAD  # noqa: E402
from kshot1_states import pick_moves  # noqa: E402

SOLVE_V1 = {"engibench": {"overlap1", "overlap2", "total_overlap", "coupling_loss", "compliance", "thermal_compliance",
                          "peak_temperature"}}
NUM = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"


def num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def tdir(b, a):
    return "same" if abs(a - b) <= max(1e-5 * abs(b), 1e-12) else ("up" if a > b else "down")


def exo_metrics(st):
    app = [m for m in st["moves"] if m["verdict"] != "refused" and m.get("metrics_after")]
    out = set()
    if len(app) < 2:
        return out
    for k, b in st["metrics0"].items():
        vals = [m["metrics_after"].get(k) for m in app]
        if not num(b) or not all(num(v) for v in vals):
            continue
        v0 = float(vals[0])
        if all(abs(float(v) - v0) <= 1e-9 * max(abs(v0), 1e-12) for v in vals) and tdir(float(b), v0) != "same":
            out.add(k)
    return out


def lead_span(s, a, b):
    """(start, end) in s of the leading part of the number s[a:b]: sign, leading zeros, decimal point, the first two
    significant digits; the exponent, when present, as a second span."""
    t = s[a:b]
    sig, i = 0, 0
    while i < len(t) and sig < 2:
        if t[i].isdigit() and (t[i] != "0" or sig > 0):
            sig += 1
        elif t[i] in "eE":
            break
        i += 1
    spans = [(a, a + i)]
    e = re.search(r"[eE][-+]?\d+$", t)
    if e:
        spans.append((a + e.start(), b))
    return spans


def message_spans(msg, base, flagged):
    """(start, end, weight) spans of one CHECK RESULT message placed at offset base of the user text (v3 weights,
    coordinator 11-30: train only on new outcome information). Weight 1: the first occurrence in the message of each
    metric's after-value (its leading two significant digits): the CONSTRAINT STATUS value, or, for a metric the status
    block does not list, the EFFECT after-value unless it equals the before-value on the same line; and the word
    'refused' (whether the move is refused is new information). Weight .05: every later copy (EFFECT after-values of
    metrics the status block listed, unchanged after = before on the same line), the status words VIOLATED / most
    severe (derivable from the value and its limit on the line), the feasible yes / no, and the rest of the wording.
    Weight 0: the move string and whole lines of flagged metrics."""
    out = [(base, base + len(msg), 0.05)]
    pos = 0
    block = None
    seen = set()
    for line in msg.split("\n"):
        a, b = base + pos, base + pos + len(line)
        pos += len(line) + 1
        st = line.strip()
        if st.startswith("CHECK RESULT for "):
            mv = re.match(r"CHECK RESULT for (.*?) \(simulated", st)
            if mv:
                i = line.find(mv.group(1))
                out.append((a + i, a + i + len(mv.group(1)), 0.0))
            continue
        if st.startswith("CONSTRAINT STATUS"):
            block = "status"
            continue
        if st.startswith("EFFECT OF THIS MOVE"):
            block = "effect"
            continue
        if re.match(r"Feasible after this move:\s*(yes|no)", st):       # .05: follows from the status words
            block = None
            continue
        for w in ("refused", "REFUSED"):
            j = line.find(w)
            if j >= 0:
                out.append((a + j, a + j + len(w), 1.0))
        words = line.split()
        if not words or block is None:
            continue
        metric = words[0]
        if metric in flagged:
            out.append((a, b, 0.0))
            continue
        if block == "status":
            e0 = line.find(metric) + len(metric)
            nm = re.search(NUM, line[e0:])
            if nm and metric not in seen:
                seen.add(metric)
                for x, y in lead_span(line, e0 + nm.start(), e0 + nm.end()):
                    out.append((a + x, a + y, 1.0))
        elif block == "effect":
            j = line.find("->")
            if j >= 0 and metric not in seen:
                m1 = re.findall(NUM, line[:j])
                m2 = re.search(NUM, line[j + 2:])
                if m2 and not (m1 and m1[-1] == m2.group(0)):
                    seen.add(metric)
                    x0 = j + 2 + m2.start()
                    for x, y in lead_span(line, x0, j + 2 + m2.end()):
                        out.append((a + x, a + y, 1.0))
    return out


# label defects, weight 0 (coordinator 11-30): seir2's float residual and argmax-day index; traffic2's CTM validity
# residual (always 0, no outcome information). frame3d2 mechanism stays: a removal can make the frame a mechanism.
LABEL = {"seir2": {"pop_conservation_err", "peak_day"}, "traffic2": {"max_density_err"}}
WEIGHTS = "v4"


def flagged_for(st, m, exo):
    f = set(SOLVE_V1.get(st["variant"], ())) | set(LABEL.get(st["variant"], ())) | set(exo)
    if WEIGHTS == "v4":                  # v4: sub-0.1% changes are weighted .1, not flagged
        return f
    ma = m.get("metrics_after") or {}
    for k, b in st["metrics0"].items():
        a = ma.get(k)
        if num(a) and num(b) and tdir(float(b), float(a)) != "same" and abs(float(a) - float(b)) < 1e-3 * abs(float(b)):
            f.add(k)
    return f


# ------------------------------------------------------------------ v4 weights (coordinator 11-30, after the data-format
# review: v3's weight-1 numbers mostly did not tell up from down). Weight 1 only on the first digit of a metric's
# after-value that differs from its before-value printed at the same precision (the CONSTRAINT STATUS value, or the
# EFFECT after-value for a metric the status block does not list); .05 on the shared prefix and the rest of the
# message; .1 instead of 1 when the line changes by less than 0.1% (relative, from the EFFECT values); no weight-1 digit
# for facets.DIRECT metrics or for metrics unchanged in every message of the row; 0 on move strings and flagged lines.

def parse_effect(msg):
    """{metric: (before text, after text)} from the EFFECT OF THIS MOVE block."""
    eff, block = {}, None
    for line in msg.split("\n"):
        st = line.strip()
        if st.startswith("EFFECT OF THIS MOVE"):
            block = "effect"
            continue
        if st.startswith("CONSTRAINT STATUS") or st.startswith("Feasible after"):
            block = None
            continue
        if block == "effect" and "->" in line and line.split():
            j = line.find("->")
            b = re.findall(NUM, line[:j])
            a2 = re.search(NUM, line[j + 2:])
            if b and a2:
                eff[line.split()[0]] = (b[-1], a2.group(0))
    return eff


def fmt_like(s, v):
    """v printed with the precision of the printed number s (fixed decimals, or e-notation with s's mantissa decimals)."""
    if re.search(r"[eE]", s):
        mant = re.split(r"[eE]", s)[0]
        d = len(mant.split(".")[1]) if "." in mant else 0
        return "%.*e" % (d, v)
    d = len(s.split(".")[1]) if "." in s else 0
    return "%.*f" % (d, v)


def first_diff(after_s, before_v):
    """(start, end) in after_s of the first character that differs from before_v printed at the same precision, through
    the first digit at or after it (a sign change takes the sign and the digit); None when the two print the same."""
    bs = fmt_like(after_s, before_v)
    if bs == after_s:
        return None
    i = 0                                    # lengths differ (sign or integer-length change): from the start
    if len(bs) == len(after_s):
        while after_s[i] == bs[i]:
            i += 1
    j = i
    while j < len(after_s) and not after_s[j].isdigit():
        j += 1
    return (i, j + 1) if j < len(after_s) else None


def rel_change(metric, m0, ma, eff):
    """relative change of metric: from the stored raw values when both are numbers, else from the printed EFFECT pair."""
    b, a = (m0 or {}).get(metric), (ma or {}).get(metric)
    if not (num(b) and num(a)):
        b, a = (float(x) for x in eff[metric])
    b, a = float(b), float(a)
    return abs(a - b) / abs(b) if b else (1.0 if a != b else 0.0)


def message_spans_v4(msg, base, flagged, skip, m0=None, ma=None):
    """v4 spans of one CHECK RESULT message at offset base. skip = DIRECT metrics + metrics unchanged in every message
    of the row (no digit above .05). For every other metric: the first digit of its CONSTRAINT STATUS value that differs
    from the before-value printed at the status precision; when the status value prints the same as the before-value
    (a change below the status line's rounding) or the status block does not list the metric, the first differing digit
    of its EFFECT after-value instead. That digit gets 1 when the metric changes by 0.1% or more, else .1."""
    out = [(base, base + len(msg), 0.05)]
    eff = parse_effect(msg)
    pos, block, done = 0, None, set()
    for line in msg.split("\n"):
        a, b = base + pos, base + pos + len(line)
        pos += len(line) + 1
        st = line.strip()
        if st.startswith("CHECK RESULT for "):
            mv = re.match(r"CHECK RESULT for (.*?) \(simulated", st)
            if mv:
                i = line.find(mv.group(1))
                out.append((a + i, a + i + len(mv.group(1)), 0.0))
            continue
        if st.startswith("CONSTRAINT STATUS"):
            block = "status"
            continue
        if st.startswith("EFFECT OF THIS MOVE"):
            block = "effect"
            continue
        if st.startswith("Feasible after this move"):
            block = None
            continue
        words = line.split()
        if not words or block is None:
            continue
        metric = words[0]
        if metric in flagged:
            out.append((a, b, 0.0))
            continue
        if metric in done or metric in skip or metric not in eff:
            continue
        if block == "status":
            e0 = line.find(metric) + len(metric)
            nm = re.search(NUM, line[e0:])
            if not nm:
                continue
            s_after, off = nm.group(0), e0 + nm.start()
        else:
            j = line.find("->")
            m2 = re.search(NUM, line[j + 2:]) if j >= 0 else None
            if not m2:
                continue
            s_after, off = m2.group(0), j + 2 + m2.start()
        # the stored raw before-value, printed at this number's precision (the EFFECT line's before is itself rounded to
        # 6 significant digits: rounding it again to the status precision can invent a difference)
        bv = (m0 or {}).get(metric)
        d = first_diff(s_after, float(bv) if num(bv) else float(eff[metric][0]))
        if d is None:
            continue
        done.add(metric)
        w = 1.0 if rel_change(metric, m0, ma, eff) >= 1e-3 else 0.1
        out.append((a + off + d[0], a + off + d[1], w))
    return out


def build_row(st, k, seed):
    user = consequence_user(st["user"])
    if "YOUR MOVE" in user or "<action>" in user:
        raise ValueError("move-request text left in %s" % st["sid"])
    legal = [m for m in st["moves"] if "legal" in str(m.get("src")) and m.get("result")]
    rng = random.Random("kshot1|%d|%s" % (seed, st["sid"]))
    order = legal[:]
    rng.shuffle(order)
    by_text = {m["move"]: m for m in order}
    pick = [by_text[t] for t in pick_moves([m["move"] for m in order], k)]
    if len(pick) < k:
        return None
    exo = exo_metrics(st)
    text = user + "\n\n" + HEAD + "\n\n"
    spans = []
    if WEIGHTS == "v4":
        import facets
        unchanged_all = {kk for kk, b in st["metrics0"].items() if num(b) and all(
            num((m.get("metrics_after") or {}).get(kk)) and tdir(float(b), float(m["metrics_after"][kk])) == "same"
            for m in pick)}
        skip = set(facets.DIRECT.get(st["variant"], set())) | unchanged_all
    for i, m in enumerate(pick):
        msg = m["result"].strip()
        if WEIGHTS == "v4":
            spans += message_spans_v4(msg, len(text), flagged_for(st, m, exo), skip, st["metrics0"], m.get("metrics_after"))
        else:
            spans += message_spans(msg, len(text), flagged_for(st, m, exo))
        text += msg + ("\n\n" if i < k - 1 else "")
    return {"messages": [{"role": "system", "content": st["system"]},
                         {"role": "user", "content": text, "supervise_spans": spans}],
            "supervise": "user_spans", "domain": st["variant"], "tier": "kshot1", "sid": st["sid"],
            "instance": st["problem_id"], "kshot1": {"moves": [m["move"] for m in pick], "exo": sorted(exo),
                                                       "results_start": len(user) + 2}}


def shuf_row(r, o):
    """dev row r's state text with dev row o's results block (siblings from another problem of the family), o's spans
    moved to their new offsets; the state text stays at weight 0."""
    ur, uo = r["messages"][1]["content"], o["messages"][1]["content"]
    sr, so = r["kshot1"]["results_start"], o["kshot1"]["results_start"]
    text = ur[:sr] + uo[so:]
    spans = [(x - so + sr, y - so + sr, w) for x, y, w in o["messages"][1]["supervise_spans"] if x >= so]
    if len(spans) != len(o["messages"][1]["supervise_spans"]):
        raise ValueError("a span before the results block in %s" % o["sid"])
    return {"messages": [r["messages"][0], {"role": "user", "content": text, "supervise_spans": spans}],
            "supervise": "user_spans", "domain": r["domain"], "tier": "kshot1_shuf", "sid": r["sid"],
            "shuf_from": o["sid"], "instance": r["instance"],
            "kshot1": {"moves": o["kshot1"]["moves"], "exo": o["kshot1"]["exo"], "results_start": sr}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--states", nargs="+", required=True)
    ap.add_argument("--test-queries", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--families", nargs="+", default=["circuit2", "frame3d2", "grid2", "seir2", "traffic2", "engibench"])
    ap.add_argument("--per-family", type=int, default=200)
    ap.add_argument("--dev-per-family", type=int, default=20)
    ap.add_argument("--k", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    test = {json.loads(l)["problem_id"] for l in open(a.test_queries, encoding="utf-8")}
    C = collections.Counter()
    pool = collections.defaultdict(list)
    seen = set()
    for p in a.states:
        op = gzip.open if p.endswith(".gz") else open
        for l in op(p, "rt", encoding="utf-8"):
            if not l.strip():
                continue
            st = json.loads(l)
            f = st.get("variant")
            if f not in a.families or st["sid"] in seen:
                continue
            seen.add(st["sid"])
            C["%s states" % f] += 1
            if st.get("split") != "train" or st["problem_id"] in test:
                C["%s not train / test problem" % f] += 1
                continue
            if f == "engibench" and "peak_temperature" in st["metrics0"]:
                C["%s heatconduction2d left out" % f] += 1
                continue
            pool[f].append(st)
    os.makedirs(a.out, exist_ok=True)
    stats = {}
    with open(os.path.join(a.out, "train.jsonl"), "w", encoding="utf-8") as ft, \
            open(os.path.join(a.out, "dev.jsonl"), "w", encoding="utf-8") as fd, \
            open(os.path.join(a.out, "dev_shuf.jsonl"), "w", encoding="utf-8") as fs:
        for f in a.families:
            rng = random.Random("kshot1-pick|%d|%s" % (a.seed, f))
            P = sorted(pool[f], key=lambda s: s["sid"])
            rng.shuffle(P)
            by_prob = collections.defaultdict(list)
            for s in P:
                by_prob[s["problem_id"]].append(s)
            probs = list(by_prob)
            # dev problems first (held out), then training: one state per problem, then more of the same problems
            dev, train, used_dev = [], [], set()
            for pid in probs:
                if len(dev) >= a.dev_per_family:
                    break
                r = None
                for s in by_prob[pid]:
                    r = build_row(s, a.k, a.seed)
                    if r:
                        break
                if r:
                    dev.append(r)
                    used_dev.add(pid)
            rest = [pid for pid in probs if pid not in used_dev]
            rounds = 0
            while len(train) < a.per_family and rounds < 50:
                added = 0
                for pid in rest:
                    if len(train) >= a.per_family:
                        break
                    if rounds < len(by_prob[pid]):
                        r = build_row(by_prob[pid][rounds], a.k, a.seed)
                        if r:
                            train.append(r)
                            added += 1
                rounds += 1
                if not added and rounds > max(len(v) for v in by_prob.values()):
                    break
            for r in train:
                ft.write(json.dumps(r, ensure_ascii=False) + "\n")
            for r in dev:
                fd.write(json.dumps(r, ensure_ascii=False) + "\n")
            for i, r in enumerate(dev):         # SHUF: the next dev row's results (another problem) under this state
                fs.write(json.dumps(shuf_row(r, dev[(i + 1) % len(dev)]), ensure_ascii=False) + "\n")
            stats[f] = {"pool_states": len(P), "pool_problems": len(probs), "train": len(train), "dev": len(dev),
                        "train_problems": len({r["instance"] for r in train}),
                        "chars_mean": sum(len(r["messages"][1]["content"]) for r in train) / max(1, len(train))}
            print("  %-10s pool %5d states / %4d problems | train %3d rows (%d problems) | dev %2d | user chars %.0f" % (
                f, len(P), len(probs), len(train), stats[f]["train_problems"], len(dev), stats[f]["chars_mean"]),
                flush=True)
    json.dump({"counts": dict(C), "families": stats, "k": a.k, "seed": a.seed}, open(os.path.join(a.out, "build.json"), "w"),
              indent=1)
    print("KSHOT1_BUILD_DONE")


if __name__ == "__main__":
    main()
