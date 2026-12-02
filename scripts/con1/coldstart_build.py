"""Cold-start stage A, the question builder and the draw pool (coordinator's build order 12-02; plan
analysis/reflect_20261202/coldstart_v2.md, Stage A). CPU only, no simulation: every stored legal move of every stored
state carries its simulated outcome.

    python coldstart_build.py --states kshot2/states.jsonl.gz --panel-questions eval/questions.jsonl \\
        --panel-queries eval/queries_v3_inv2cs.jsonl --out DIR [--per-family 1200] [--hard-share 0.75] [--seed 0]

States: kshot2's scripted training pool (transitions.py walks), split 'train' only, families circuit2 frame3d2 grid2
seir2 traffic2; the build stops if any of its problems is a phase-0 panel problem (questions.jsonl sids ->
queries_v3_inv2cs problem_id; 324 problems).
Question, one per state: asked move = kshot2_build.asked_move (pick_moves(st, 8), the first applied move with a weight-1
up / down line), random.Random('coldstart-ask|seed|sid'); siblings = phase0_build's sampler (the state's stored legal
moves minus the asked move and every move sharing an element with it), k = 4 exactly (a state whose pool has fewer is
not used), random.Random('coldstart-sib|seed|sid'). Text: kshot4_build.user_text = consequence_user(state user) +
'\\n\\n' + phase0_build.HEAD + '\\n\\n' + the 4 CHECK RESULT messages + targets.question('dir', move, True,
sorted(metrics0), defined=False): character-identical to phase-0 SIB at the measured settings (think_client
--no-defined-terms --target dir --named-metrics: q['user'] + question(...), DEFINED_DEFAULT False); system = the state's.
Lines (kshot5_build.line_kind, the one v2 definition, with its reason): flag (label: make_solve_flags.flag_of;
categorical: make_line_flags.CATEGORICAL; exo: kshot1_build.exo_metrics; subthreshold: true up / down with
|change| < 1e-3 |before|), direct (facets.DIRECT), w1 (coupled, unflagged), nonnum. Headline lines H: w1 lines whose
true direction (phase0_build.tdir) is up / down (phase-0's headline rule with the v2 flags).
Minority lines (hardslice/vet_sd.py's frozen union, computed on pool truth; copy_type.review_type_fns('value') verb and
sign of the asked move): an H line is minority when its true direction is the minority for (family, verb, sign,
metric), leave-one-problem-out, under either reference:
  q   the H lines of every pool question (one per state) of the other problems   (sd480s on the pool)
  st  every stored applied move at the pool's states of the other problems, every numeric metric, up / down only
      (sdsts on the pool)
  (ties: not minority; no reference: none).
Preview readers (printed outcome previews a reader can copy; a minority line whose preview word equals the truth is
'preview-decided' and does not count toward the oversample):
  circuit2  the 'Sensitivity, one tunable x1.1' row (gain_db / gbw_mhz / phase_margin_deg for W1 L1 W2 L2 B Cc Ib, sign
            times the sign of the move's change); 'Other schemes at these sizes' (SET_COMPENSATION: gbw_mhz,
            phase_margin_deg, power_mw, area, out_swing_v against the current values); the '6 CAS:' turning-it-on / off
            preview (gain_db, icmr_v, area, gbw_mhz, phase_margin_deg); '5 RZ' 'only costs' (ENABLE_NULLING: area up)
  grid2     a generator's 'start ... ->' / 'stop ->', a switchable line's 'open: ... ->' / 'close: ... ->', a phase
            shifter's '+5 ->' / '-5 ->' clause (the move's shift - current = +-5): line_loading (the worst line's %, or
            'none over (max ..%)'), overload_mw and n_overloaded ('M MW over on N', 0 when none over), slack_import_mw /
            slack_export_mw when the clause prints them ('import X >', 'export X >', 'slack then X'), load_shed_mw
            ('shed X MW')
  frame3d2  REMOVE_MEMBER: the member's 'fos_shortfall if removed alone'; INSTALL_MEMBER: the optional member's 'if
            installed alone' fos_shortfall and largest deflection; MOVE_JOINT: the joint's per-step first-order change
            in fos_shortfall and largest deflection on the moved axis, times the sign of the offset change
  seir2, traffic2: none (no per-move outcome is printed)
  A printed after-value is compared with the current value at 1e-3 relative ('same' within it).
Draw: per family --per-family questions; 'hard' = >= 1 minority H line that is not preview-decided. Hard questions
fill --hard-share of the family's draw (fewer when they run short; then other questions fill it), each stratum spread
over problems (round-robin over the problems in a seeded order), the two strata interleaved in proportion, so any prefix
keeps the share. 'draw_rank' is the order within the family; quotas are filled after verification, in that order.
Outputs: DIR/pool.jsonl.gz (one question per line), DIR/teacher_prompts.jsonl (qid + the student's messages, in draw
order, family by family), DIR/build.json (counts).
"""
import argparse
import collections
import gzip
import json
import math
import os
import random
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("CON1_LIB", HERE)
import facets  # noqa: E402
from kshot1_build import exo_metrics, num, tdir  # noqa: E402
from make_line_flags import CATEGORICAL  # noqa: E402
from make_solve_flags import flag_of  # noqa: E402
from phase0_build import elements, is_legal  # noqa: E402
from targets import violated_after  # noqa: E402

FAMILIES = ["circuit2", "frame3d2", "grid2", "seir2", "traffic2"]
K_SIB = 4
UD = ("up", "down")
OPP = {"up": "down", "down": "up"}
NUMR = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"


def line_kind(st, m, k, exo):
    """(kind, reason): kshot5_build.line_kind's one definition, with the flag's reason."""
    b, a = st["metrics0"].get(k), (m.get("metrics_after") or {}).get(k)
    if not (num(b) and num(a)):
        return "nonnum", ""
    f = st["variant"]
    fl = flag_of(f, k)
    if fl:
        return "flag", fl
    if k in CATEGORICAL.get(f, ()):
        return "flag", "categorical"
    if k in exo:
        return "flag", "exo"
    if tdir(float(b), float(a)) != "same" and abs(float(a) - float(b)) < 1e-3 * abs(float(b)):
        return "flag", "subthreshold"
    if k in facets.DIRECT.get(f, set()):
        return "direct", ""
    return "w1", ""


def truth_dirs(st, m):
    ma = m.get("metrics_after") or {}
    return {k: tdir(float(b), float(ma[k])) for k, b in st["metrics0"].items() if num(b) and num(ma.get(k))}


# ---------------------------------------------------------------- preview readers
def _cmp(cur, new, rel=1e-3):
    if abs(new - cur) <= rel * max(abs(cur), 1e-12):
        return "same"
    return "up" if new > cur else "down"


def _sgn(x, s):
    return "same" if x == 0 else ("up" if x * s > 0 else "down")


def _move_parts(m):
    a = m.get("args") or {}
    x = a.get("args") or {}
    try:
        v = float(x.get("v"))
    except (TypeError, ValueError):
        v = None
    vo = a.get("v_old")
    try:
        vo = float(vo) if vo is not None else None
    except (TypeError, ValueError):
        vo = None
    return a.get("verb") or m["move"].split("(", 1)[0], x.get("i"), v, vo


SENS_KEY = {("SET_WIDTH", 0): "W1", ("SET_LENGTH", 0): "L1", ("SET_WIDTH", 1): "W2", ("SET_LENGTH", 1): "L2",
            ("SET_MIRROR_RATIO", 2): "B", ("SET_COMP_CAP", 3): "Cc", ("SET_BIAS_CURRENT", 4): "Ib"}


def preview_circuit2(user, m0, m):
    verb, i, v, vo = _move_parts(m)
    out = {}
    key = SENS_KEY.get((verb, i))
    if key and v is not None and vo is not None and v != vo:
        mm = re.search(r"Sensitivity, one tunable x1\.1 \(DC gain dB / crossover % / phase margin deg\): ([^\n]*)", user)
        if mm:
            for part in mm.group(1).split(";"):
                t = re.match(r"\s*(\w+) (%s)/(%s)/(%s)\s*\.?\s*$" % (NUMR, NUMR, NUMR), part)
                if t and t.group(1) == key:
                    s = 1 if v > vo else -1
                    for kk, x in zip(("gain_db", "gbw_mhz", "phase_margin_deg"), t.groups()[1:]):
                        out[kk] = _sgn(float(x), s)
    if verb == "SET_COMPENSATION":
        name = m["move"].split(",", 1)[1].strip(" )")
        mm = re.search(r"Other schemes at these sizes: ([^\n]*)", user)
        if mm:
            for cl in mm.group(1).split(";"):
                if re.search(r"\b%s\b" % re.escape(name), cl):
                    for lab, kk in (("crossover", "gbw_mhz"), ("phase margin", "phase_margin_deg"), ("power", "power_mw"),
                                    ("area", "area"), ("output swing", "out_swing_v")):
                        t = re.search(r"%s (%s)" % (lab, NUMR), cl)
                        if t and kk in m0:
                            out[kk] = _cmp(float(m0[kk]), float(t.group(1)))
    if verb in ("ENABLE_CASCODE", "DISABLE_CASCODE"):
        mm = re.search(r"(?m)^  6 CAS: ([^\n]*)", user)
        want = "turning it on" if verb == "ENABLE_CASCODE" else "turning it off"
        if mm and want in mm.group(1):
            seg = mm.group(1).split(want, 1)[1]
            for pat, kk, rel in ((r"\(([+-]%s) dB DC gain\)" % NUMR, "gain_db", True),
                                 (r"input range ([+-]%s) V" % NUMR, "icmr_v", True),
                                 (r"area ([+-]%s) um\^2" % NUMR, "area", True),
                                 (r"crossover (%s) MHz" % NUMR, "gbw_mhz", False),
                                 (r"phase margin (%s) deg" % NUMR, "phase_margin_deg", False)):
                t = re.search(pat, seg)
                if t and kk in m0:
                    x = float(t.group(1))
                    out[kk] = _sgn(x, 1) if rel else _cmp(float(m0[kk]), x)
    if verb == "ENABLE_NULLING":
        mm = re.search(r"(?m)^  5 RZ: [^\n]*only costs (%s) um\^2" % NUMR, user)
        if mm and "area" in m0:
            out["area"] = _sgn(float(mm.group(1)), 1)
    return out


def _grid2_after(cl, m0):
    vals = {}
    t = re.match(r"\s*none over \(max L\d+ (%s)%%\)" % NUMR, cl)
    if t:
        vals.update(line_loading=float(t.group(1)) / 100.0, overload_mw=0.0, n_overloaded=0.0)
    else:
        t = re.match(r"\s*L\d+ (%s)%%" % NUMR, cl)
        if t:
            vals["line_loading"] = float(t.group(1)) / 100.0
        t = re.search(r"(%s) MW over on (\d+)" % NUMR, cl)
        if t:
            vals.update(overload_mw=float(t.group(1)), n_overloaded=float(t.group(2)))
    t = re.search(r"\bimport (%s) > " % NUMR, cl)
    if t:
        vals["slack_import_mw"] = float(t.group(1))
    t = re.search(r"\bexport (%s) > " % NUMR, cl)
    if t:
        vals["slack_export_mw"] = float(t.group(1))
    t = re.search(r"\bshed (%s) MW" % NUMR, cl)
    if t:
        vals["load_shed_mw"] = float(t.group(1))
    return {k: _cmp(float(m0[k]), x) for k, x in vals.items() if k in m0 and num(m0[k])}


def preview_grid2(user, m0, m):
    verb, i, v, vo = _move_parts(m)
    if i is None:
        return {}
    row = re.search(r"(?m)^\[%d\] ([^\n]*)" % int(i), user)
    if not row:
        return {}
    r = row.group(1)
    cl = None
    if verb == "COMMIT_UNIT":
        t = re.search(r"\| start [^|]*?-> ([^|]*)$", r)
        cl = t.group(1) if t else None
    elif verb == "DECOMMIT_UNIT":
        t = re.search(r"\| stop -> ([^|]*)$", r)
        cl = t.group(1) if t else None
    elif verb in ("OPEN_LINE", "CLOSE_LINE"):
        word = "open:" if verb == "OPEN_LINE" else "close:"
        t = re.search(r"\| %s ([^|]*)$" % word, r)
        if t:
            seg = t.group(1)
            cl = seg.rsplit("-> ", 1)[1] if "-> " in seg else None
            sl = re.search(r"slack then (%s)" % NUMR, seg)
            if cl is not None and sl:
                x = float(sl.group(1))
                cl += "; import %s > ; export %s > " % (max(x, 0.0), max(-x, 0.0))
    elif verb == "SET_PHASE_SHIFT" and v is not None and vo is not None and abs(abs(v - vo) - 5) < 1e-9:
        t = re.search(r"\| %s5 -> ([^|]*)" % ("\\+" if v > vo else "-"), r)
        cl = t.group(1) if t else None
    return _grid2_after(cl, m0) if cl else {}


def preview_frame3d2(user, m0, m):
    verb, i, v, vo = _move_parts(m)
    out = {}
    if i is None:
        return out
    if verb == "REMOVE_MEMBER":
        t = re.search(r"(?m)^m%d \d+-\d+ [^\n]*\| (%s)\s*$" % (int(i), NUMR), user)
        if t and "fos_shortfall" in m0:
            out["fos_shortfall"] = _cmp(float(m0["fos_shortfall"]), float(t.group(1)))
    elif verb == "INSTALL_MEMBER":
        t = re.search(r"(?m)^m%d \d+-\d+ [^\n|]*\| %s \| [^\n|]*\| (%s),? (%s)\s*$" % (int(i), NUMR, NUMR, NUMR), user)
        if t:
            if "fos_shortfall" in m0:
                out["fos_shortfall"] = _cmp(float(m0["fos_shortfall"]), float(t.group(1)))
            if "max_deflection_m" in m0:
                out["max_deflection_m"] = _cmp(float(m0["max_deflection_m"]) * 1000.0, float(t.group(2)))
    elif verb == "MOVE_JOINT" and v is not None and vo is not None and v != vo:
        axis = (m.get("args") or {}).get("args", {}).get("p") or ""
        t = re.search(r"(?m)^J%d n\d+ \|[^|\n]*\|[^|\n]*\| ([^\n]*)$" % int(i), user)
        if t and axis in ("dx", "dy", "dz"):
            u = re.search(r"\b%s (%s) (%s)" % (axis, NUMR, NUMR), t.group(1))
            if u:
                s = 1 if v > vo else -1
                if "fos_shortfall" in m0:
                    out["fos_shortfall"] = _sgn(float(u.group(1)), s)
                if "max_deflection_m" in m0:
                    out["max_deflection_m"] = _sgn(float(u.group(2)), s)
    return out


PREVIEW = {"circuit2": preview_circuit2, "grid2": preview_grid2, "frame3d2": preview_frame3d2}


def preview_dirs(st, m):
    fn = PREVIEW.get(st["variant"])
    return fn(st["user"], st["metrics0"], m) if fn else {}


# ---------------------------------------------------------------- build
def spread(items, key, rng):
    """Round-robin over groups (key) in a seeded order; within a group the given order."""
    g = collections.OrderedDict()
    for x in items:
        g.setdefault(key(x), []).append(x)
    qs = list(g.values())
    rng.shuffle(qs)
    out = []
    while any(qs):
        for q in qs:
            if q:
                out.append(q.pop(0))
    return out


def interleave(a, b, na, nb):
    """na items of a and nb of b, merged so every prefix holds about the same share of a."""
    a, b = a[:na], b[:nb]
    out, i, j = [], 0, 0
    tot = len(a) + len(b)
    for n in range(tot):
        want_a = math.floor((n + 1) * len(a) / tot + 1e-9)
        if i < len(a) and (i < want_a or j >= len(b)):
            out.append(a[i])
            i += 1
        else:
            out.append(b[j])
            j += 1
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--states", required=True)
    ap.add_argument("--panel-questions", required=True)
    ap.add_argument("--panel-queries", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-family", type=int, default=1200)
    ap.add_argument("--hard-share", type=float, default=0.75)   # above every family's natural share (max .725, traffic2)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    import copy_type
    from kshot2_build import asked_move
    from kshot4_build import user_text
    verb_of, sign_of, _ = copy_type.review_type_fns("value")
    C = collections.Counter()
    # panel problems
    need = {json.loads(l)["sid"] for l in open(a.panel_questions, encoding="utf-8") if l.strip()}
    panel = set()
    for l in open(a.panel_queries, encoding="utf-8"):
        q = json.loads(l)
        if q["sid"] in need:
            panel.add(q["problem_id"])
    C["panel problems"] = len(panel)
    # states: one question per state
    Qs, refst = [], collections.defaultdict(collections.Counter)    # refst[(cell, problem)] / refst[(cell, None)]
    pool_problems = set()
    for l in gzip.open(a.states, "rt", encoding="utf-8"):
        if not l.strip():
            continue
        st = json.loads(l)
        f = st["variant"]
        if f not in FAMILIES or st.get("split") != "train":
            continue
        C[f + " train states"] += 1
        pool_problems.add(st["problem_id"])
        if st["problem_id"] in panel:
            raise SystemExit("panel problem %s in the training pool" % st["problem_id"])
        pid = st["problem_id"]
        for m in st["moves"]:                      # st reference: every stored applied move, every numeric metric
            if m.get("verdict") == "refused" or not m.get("metrics_after"):
                continue
            v, s = verb_of(m), sign_of(m)
            for k, td in truth_dirs(st, m).items():
                if td in UD:
                    refst[((f, v, s, k), pid)][td] += 1
                    refst[((f, v, s, k), None)][td] += 1
        exo = exo_metrics(st)
        m = asked_move(st, random.Random("coldstart-ask|%d|%s" % (a.seed, st["sid"])), exo)
        if m is None:
            C[f + " states without an eligible asked move"] += 1
            continue
        el = elements(m["move"])
        cand = [x for x in st["moves"] if is_legal(x) and x["move"] != m["move"] and not (elements(x["move"]) & el)]
        if len(cand) < K_SIB:
            C[f + " states with fewer than 4 siblings"] += 1
            continue
        sib = random.Random("coldstart-sib|%d|%s" % (a.seed, st["sid"])).sample(cand, K_SIB)
        kinds = {k: line_kind(st, m, k, exo) for k in sorted(st["metrics0"])}
        tr = truth_dirs(st, m)
        H = {k: tr[k] for k, (kd, _) in kinds.items() if kd == "w1" and tr.get(k) in UD}
        if not H:
            C[f + " asked move without a headline line"] += 1
            continue
        pv = preview_dirs(st, m)
        slim = {k: st[k] for k in ("variant", "problem_id", "sid", "t", "system", "user", "metrics0")}
        Qs.append({"st": slim, "m": m, "sib": sib, "kinds": kinds, "truth": tr, "H": H, "preview": pv,
                   "cellv": (f, verb_of(m), sign_of(m))})
    C["pool problems"] = len(pool_problems)
    C["pool / panel problem overlap"] = len(pool_problems & panel)
    # q reference: H lines of every pool question
    refq = collections.defaultdict(collections.Counter)
    for x in Qs:
        pid = x["st"]["problem_id"]
        for k, td in x["H"].items():
            refq[(x["cellv"] + (k,), pid)][td] += 1
            refq[(x["cellv"] + (k,), None)][td] += 1

    def minority(ref, cell, pid, td):
        c = ref.get((cell, None))
        if not c:
            return None
        own = ref.get((cell, pid)) or collections.Counter()
        n_td, n_op = c[td] - own[td], c[OPP[td]] - own[OPP[td]]
        if n_td + n_op == 0:
            return None
        return n_td < n_op

    prev_stat = collections.Counter()
    by_fam = collections.defaultdict(list)
    for x in Qs:
        st, m = x["st"], x["m"]
        f, pid = st["variant"], st["problem_id"]
        mino, counted, decided = {}, [], []
        for k, td in x["H"].items():
            cell = x["cellv"] + (k,)
            mq, ms = minority(refq, cell, pid, td), minority(refst, cell, pid, td)
            if mq or ms:
                mino[k] = {"q": mq, "st": ms}
                if x["preview"].get(k) == td:
                    decided.append(k)
                else:
                    counted.append(k)
            if k in x["preview"]:
                prev_stat[f + " H lines with a preview word"] += 1
                prev_stat[f + " H lines with a preview word, right"] += x["preview"][k] == td
            prev_stat[f + " H lines"] += 1
        C[f + " questions"] += 1
        C[f + " questions with a minority line"] += bool(mino)
        C[f + " questions hard (minority line not preview-decided)"] += bool(counted)
        C[f + " H lines"] += len(x["H"])
        C[f + " minority H lines"] += len(mino)
        C[f + " minority H lines preview-decided"] += len(decided)
        viol = violated_after(m["result"])
        rec = {"qid": "cs:%s:%s" % (st["sid"], m["move"]), "variant": f, "problem_id": pid, "state_sid": st["sid"],
               "t": st["t"], "system": st["system"], "user": user_text(st, m["move"], x["sib"]),
               "metrics0": st["metrics0"], "move": m["move"], "siblings": [s["move"] for s in x["sib"]],
               "verdict": m["verdict"], "feasible": bool(m.get("feasible")), "violated": viol,
               "truth": x["truth"], "kind": {k: (kd + (":" + r if r else "")) for k, (kd, r) in x["kinds"].items()},
               "H": x["H"], "minority": mino, "minority_counted": counted, "preview_decided": decided,
               "preview": x["preview"], "hard": bool(counted), "verb": x["cellv"][1], "sign": x["cellv"][2]}
        if bool(m.get("feasible")) != (not viol):
            C[f + " feasible flag disagrees with the VIOLATED lines (question dropped)"] += 1
            continue
        by_fam[f].append(rec)
    # draw
    os.makedirs(a.out, exist_ok=True)
    stats, seen = {}, set()
    with gzip.open(os.path.join(a.out, "pool.jsonl.gz"), "wt", encoding="utf-8") as fo, \
            open(os.path.join(a.out, "teacher_prompts.jsonl"), "w", encoding="utf-8") as ft:
        for f in FAMILIES:
            rng = random.Random("coldstart-draw|%d|%s" % (a.seed, f))
            hard = [r for r in by_fam[f] if r["hard"]]
            easy = [r for r in by_fam[f] if not r["hard"]]
            rng.shuffle(hard)
            rng.shuffle(easy)
            hard = spread(hard, lambda r: r["problem_id"], rng)
            easy = spread(easy, lambda r: r["problem_id"], rng)
            n = min(a.per_family, len(hard) + len(easy))
            nh = min(len(hard), int(round(a.hard_share * n)))
            ne = min(len(easy), n - nh)
            nh = min(len(hard), n - ne)
            drawn = interleave(hard, easy, nh, ne)
            for i, r in enumerate(drawn):
                if r["qid"] in seen:
                    raise SystemExit("question id %s twice" % r["qid"])
                seen.add(r["qid"])
                r["draw_rank"] = i
                fo.write(json.dumps(r, ensure_ascii=False) + "\n")
                ft.write(json.dumps({"qid": r["qid"], "variant": f, "draw_rank": i, "hard": r["hard"],
                                     "messages": [{"role": "system", "content": r["system"]},
                                                  {"role": "user", "content": r["user"]}]}, ensure_ascii=False) + "\n")
            stats[f] = {"candidates": len(by_fam[f]), "candidates_hard": len(hard),
                        "natural_hard_share": round(len(hard) / max(1, len(by_fam[f])), 3),
                        "drawn": len(drawn), "drawn_hard": nh, "drawn_hard_share": round(nh / max(1, len(drawn)), 3),
                        "drawn_problems": len({r["problem_id"] for r in drawn}),
                        "drawn_minority_lines": sum(len(r["minority"]) for r in drawn),
                        "drawn_minority_counted": sum(len(r["minority_counted"]) for r in drawn),
                        "drawn_H_lines": sum(len(r["H"]) for r in drawn)}
            print("  %-9s candidates %5d (hard %5d, %.3f) | drawn %4d, hard %4d (%.3f), problems %d | H lines %d, "
                  "minority %d (counted %d)" % (f, len(by_fam[f]), len(hard), stats[f]["natural_hard_share"],
                                                len(drawn), nh, stats[f]["drawn_hard_share"],
                                                stats[f]["drawn_problems"], stats[f]["drawn_H_lines"],
                                                stats[f]["drawn_minority_lines"], stats[f]["drawn_minority_counted"]),
                  flush=True)
    tot = {k: sum(v[k] for v in stats.values()) for k in ("candidates", "candidates_hard", "drawn", "drawn_hard",
                                                         "drawn_minority_lines", "drawn_minority_counted",
                                                         "drawn_H_lines")}
    print("  ALL %s" % tot)
    print("  preview readers on the candidates' H lines:")
    for f in FAMILIES:
        n, nw, nr = prev_stat[f + " H lines"], prev_stat[f + " H lines with a preview word"], \
            prev_stat[f + " H lines with a preview word, right"]
        print("    %-9s H lines %6d, with a preview word %6d (%.3f), right %.3f" % (
            f, n, nw, nw / max(1, n), nr / max(1, nw)))
    for k in sorted(C):
        print("  %s: %d" % (k, C[k]))
    json.dump({"families": stats, "total": tot, "counts": dict(C), "preview": dict(prev_stat), "seed": a.seed,
               "per_family": a.per_family, "hard_share": a.hard_share}, open(os.path.join(a.out, "build.json"), "w"),
              indent=1)
    print("COLDSTART_BUILD_DONE")


if __name__ == "__main__":
    main()
