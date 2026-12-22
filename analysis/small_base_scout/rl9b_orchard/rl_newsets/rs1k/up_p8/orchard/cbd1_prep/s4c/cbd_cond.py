"""cbd1 amendment 11 (stage 98v4c_cbd1data, directory cbd1_s4c): y+ and y- thoughts by condensation with the base 27B.

Replaces Gate 4's rationalisation (SFT_GEMINI.md amendment 11; instruction text GATE4_GEMINI.md section 5 with the
coordinator's edits of 12-22). Streams 1-2 only; Stream 3 pairs are taken as in stage 98v4b (forecast mask only).
Inputs: the turns of stage 98v4 (cbd1_s4/turns.jsonl) and the units of stage 98v4b (cbd1_s4b/gen/turns: x_t, y- = M_RL's
reply at x_t, the Gate 5 result; cbd1_s4b/gen/paired: Gate 2). A turn dropped by Gate 2 or Gate 5 stays dropped.

  cond      per turn, base Qwen3.8-27B in non-thinking mode (the model card's non-thinking sampling; 27B servers as in the
            digest step). y+: source = z_27B and the 27B's answer; up to 4 samples, the first passing kept. A turn whose
            z_27B ended at the 8,000 cap (think_end "budget"): the 27B's answer withheld, the addendum (rule 8) appended,
            temperature 0, one sample; kept only when the thought names every verb and every edited element of a+, and
            a+'s PARENT when it is not the latest design. y-: source = M_RL's own thought and answer, same instruction and
            length rule, up to 4 samples. TARGET_WORDS = min(W_q50(M_RL, f), words of the source), MAX_TOKENS = L_cap(f).
            Rejections: no <think> block or think over L_cap(f) tokens (M_RL tokenizer); no <rationale>; the thought does
            not name every verb and one edited element of the side's action; a reference to the instructions, inputs, a
            user, a rewrite or a given decision (cbd_common.cond_reference); UNDECIDED. y- without a parsed action, or
            either side failing all its samples: the pair is dropped.
            Each side = its condensed thought, '</think>', then rationale + the side's own ACTION / PARENT verbatim
            (dopt.parse.canonical_answer). Mask 0 on every sentence (think and rationale) that is a forecast or carries a
            number found in none of that side's inputs after rounding (cbd_common.sentence_mask).
  assemble  pairs (Streams 1-2 + Stream 3) and counts.json (per family: gates, passes and rejection reasons per side,
            masked tokens per side).
usage:
  python cbd_cond.py cond     --turns T --units U --paired P --out OUT --base-url URLS --tok9 TOK9 --lcapw LCAPW [--conc 128]
  python cbd_cond.py assemble --turns T --units U --paired P --out OUT --tok9 TOK9 [--s3 PAIRS_S3]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import traceback
from collections import Counter, defaultdict

from cbd_common import (Grounding, cond_reference, forecast_mask, names_action, names_all, names_parent,
                        read_jsonl, sentence_mask, side, span_tokens)

D_SAMPLING = dict(temperature=0.7, top_p=0.8, top_k=20, presence_penalty=1.5)   # Qwen3 non-thinking (model card)
N_SAMPLES = 4
_TOK = {}

INSTR = """You are rewriting a physical-design reasoning trace into a concise, self-contained forward thought and brief rationale for the exact problem state in PROBLEM_PROMPT.
Inputs: PROBLEM_PROMPT, SOURCE_THOUGHT, and (when provided) SOURCE_ANSWER.

Rules:
1. Write `<think>...</think>` in first-person present-tense forward reasoning, as if thinking live while solving PROBLEM_PROMPT. Do not write a retrospective summary, report headers, or numbered lists.
2. Keep every relevant simulator reading, active constraint/objective bottleneck, physical mechanism, candidate edit weighed, and concrete reason rejected alternatives are dropped; cut only repetition, dead-end loops, and redundant rechecks.
3. End `<think>` by committing explicitly to the exact PARENT design and every action verb (using exact verb names from PROBLEM_PROMPT), every edited element/parameter, and its exact chosen value(s).
4. Grounding: use only facts and numbers present in the inputs. Copy numeric readings and parameter values verbatim; do not invent new numbers, derived percentages, or numerical predictions of untried simulator outputs (state physical direction qualitatively only).
5. Never mention these instructions, PROBLEM_PROMPT, SOURCE_THOUGHT, SOURCE_ANSWER, a user, a rewrite, or a decision that was given or already made; reason towards the decision.
6. Length: aim for at most {TARGET_WORDS} words inside `<think>` (never pad or repeat to reach it if SOURCE_THOUGHT's non-repetitive content is shorter); stay strictly under {MAX_TOKENS} tokens.
7. Immediately after `</think>`, write `<rationale>...</rationale>` containing 1–2 plain sentences naming only the active bottleneck, physical mechanism, and chosen edit (no numerical forecasts, no meta-references). Do not emit PARENT or ACTION lines; the builder inserts the rationale into the harness answer format and appends PARENT and ACTION verbatim."""
ADDENDUM = """8. SOURCE_THOUGHT was truncated before finishing. If it did not clearly commit to one concrete final edit (exact verb(s), element(s), value(s), and parent), output the single word `UNDECIDED` and nothing else; never guess or complete an unfinished decision."""


def _tok(path):
    if path not in _TOK:
        from transformers import AutoTokenizer
        _TOK[path] = AutoTokenizer.from_pretrained(path)
    return _TOK[path]


def _key(s: str) -> str:
    return hashlib.sha1(s.encode()).hexdigest()[:16]


def _write(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f)
    os.replace(tmp, path)


def render_prompt(msgs) -> str:
    return "\n\n".join(f"[{(m.get('role') or '').upper()}]\n{m.get('content') or ''}" for m in msgs)


def build_request(x_text, src_think, src_answer, target_words, max_tokens, capped):
    ins = INSTR.replace("{TARGET_WORDS}", str(int(target_words))).replace("{MAX_TOKENS}", str(int(max_tokens)))
    if capped:
        ins += "\n" + ADDENDUM
    body = ins + "\n\nPROBLEM_PROMPT:\n" + x_text + "\n\nSOURCE_THOUGHT:\n" + (src_think or "")
    if src_answer is not None:
        body += "\n\nSOURCE_ANSWER:\n" + src_answer
    return body


def call(url, content, max_tokens, seed, greedy):
    from dopt.llm import auth_headers, post_json
    samp = dict(D_SAMPLING)
    if greedy:
        samp["temperature"] = 0.0
    body = {"model": os.environ.get("CBD_COND_MODEL", "rl9b"), "messages": [{"role": "user", "content": content}],
            "max_tokens": int(max_tokens), "seed": int(seed) & 0x7FFFFFFF, **samp,
            "chat_template_kwargs": {"enable_thinking": False}}
    r = post_json(url.rstrip("/") + "/chat/completions", body, auth_headers(), 1800.0, 3600.0)
    ch = r["choices"][0]
    return (ch["message"].get("content") or ""), ch.get("finish_reason")


_THINK = re.compile(r"<think>(.*?)</think>", re.S)
_RAT = re.compile(r"<rationale>(.*?)</rationale>", re.S)


def check(fam, out, tok9, cap, action_text, parent, latest, capped):
    """(think, rationale, [failing checks]) of one condenser output."""
    if out.strip().strip("`").strip() == "UNDECIDED":
        return None, None, ["UNDECIDED"]
    m = _THINK.search(out)
    r = _RAT.search(out[m.end():] if m else out)
    think = m.group(1).strip() if m else None
    rat = r.group(1).strip() if r else ""
    f = []
    if not think:
        f.append("no <think> block")
    else:
        n = len(tok9.encode(think + "\n", add_special_tokens=False))
        if n > cap:
            f.append("think over L_cap")
    if not rat:
        f.append("no <rationale>")
    if think:
        if capped:
            if not names_all(fam, think, action_text):
                f.append("capped: does not name every verb and every edited element")
            if parent is not None and latest is not None and int(parent) != int(latest) and not names_parent(think, parent):
                f.append("capped: does not name PARENT")
        elif not names_action(fam, think, action_text):
            f.append("does not name every verb and one edited element")
    h = cond_reference(think or "") or cond_reference(rat)
    if h:
        f.append(f"reference ({h})")
    return think, rat, f


def make_side(tok9, think, rat, action_text, parent, lead):
    from dopt.parse import canonical_answer
    te = tok9.convert_tokens_to_ids("</think>")
    ie = tok9.convert_tokens_to_ids("<|im_end|>")
    tids = tok9.encode(think.strip() + "\n", add_special_tokens=False)
    ans = list(lead) + tok9.encode(canonical_answer(rat, action_text, parent), add_special_tokens=False) + [ie]
    return side(tids, True, [], te, ans)


def _lead(tok9, neg):
    ti = neg.get("token_ids") or {}
    out = []
    if neg.get("think_end") == "closed":
        for t in ti.get("answer") or []:
            if tok9.decode([t]).strip() == "":
                out.append(int(t))
            else:
                break
    return out or tok9.encode("\n\n", add_special_tokens=False)


def cond_turn(t, u, url, tok9, cap, wq50, out_path):
    from dopt.parse import parse_answer
    fam = t["family"]
    res = {"turn_id": t["turn_id"], "family": fam, "stream": t["stream"], "phase": t["phase"], "label": t["label"],
           "root": t["root"], "capped": t.get("think_end") == "budget"}
    if (u.get("drop") or "").startswith("gate5"):
        res["drop"] = u["drop"]
        return res
    neg = u["neg"]
    pn = parse_answer(neg.get("answer") or "")
    if pn.get("error") or not pn.get("action_text"):
        res["drop"] = "y- has no parsed action"
        return res
    x_text = render_prompt(u["x"]["messages"])
    seed0 = int(_key(t["turn_id"]), 16)
    latest = int(t["node"]) - 1 if t.get("node") is not None else None
    lead = _lead(tok9, neg)
    # y+
    capped = res["capped"]
    z27, a27 = t.get("reasoning") or "", t.get("answer") or ""
    tw = min(int(wq50), len(z27.split()))
    content = build_request(x_text, z27, None if capped else a27, tw, cap, capped)
    pos_s = []
    for j in range(1 if capped else N_SAMPLES):
        out, fin = call(url, content, cap + 1024, seed0 + j, capped)
        th, rat, f = check(fam, out, tok9, cap, t["action_text"], t.get("parent"), latest, capped)
        pos_s.append({"j": j, "out": out, "finish": fin, "fails": f})
        if not f:
            break
    res["pos_samples"] = pos_s
    win = next((s for s in pos_s if not s["fails"]), None)
    if win is None:
        res["drop"] = "y+ fails all samples"
        return res
    pth, prat, _ = check(fam, win["out"], tok9, cap, t["action_text"], t.get("parent"), latest, capped)
    # y-
    zn, an = neg.get("reasoning") or "", neg.get("answer") or ""
    tw_n = min(int(wq50), len(zn.split()))
    content_n = build_request(x_text, zn, an, tw_n, cap, False)
    neg_s = []
    for j in range(N_SAMPLES):
        out, fin = call(url, content_n, cap + 1024, seed0 + 100 + j, False)
        th, rat, f = check(fam, out, tok9, cap, pn["action_text"], pn.get("parent"), latest, False)
        neg_s.append({"j": j, "out": out, "finish": fin, "fails": f})
        if not f:
            break
    res["neg_samples"] = neg_s
    winn = next((s for s in neg_s if not s["fails"]), None)
    if winn is None:
        res["drop"] = "y- fails all samples"
        return res
    nth, nrat, _ = check(fam, winn["out"], tok9, cap, pn["action_text"], pn.get("parent"), latest, False)
    # sides + masks (forecast or ungrounded sentences at 0)
    gx = [x_text]
    stp, stn = {}, {}
    pos = make_side(tok9, pth, prat, t["action_text"], t.get("parent"), lead)
    neg_side = make_side(tok9, nth, nrat, pn["action_text"], pn.get("parent"), lead)
    for sd, g, st in ((pos, Grounding(*gx, z27, *([] if capped else [a27])), stp),
                      (neg_side, Grounding(*gx, zn, an), stn)):
        fm = sentence_mask(fam, sd, tok9, g, st)
        sd["mask0"], sd["fmask"] = list(sd["mask"]), fm
        sd["mask"] = [int(a) * int(b) for a, b in zip(sd["mask"], fm)]
    res.update(pos=pos, neg_side=neg_side, pos_think=pth, pos_rationale=prat, neg_think=nth, neg_rationale=nrat,
               neg_action=pn["action_text"], neg_parent=pn.get("parent"), mask_pos=stp, mask_neg=stn,
               prompt_ids=u["x"]["prompt_ids"], ctx_hash=u["x"].get("hash"))
    return res


def _gate2_ok(t, p) -> bool:
    import beam_collect as BC
    if t["phase"] == "crossing":
        return p.get("X_27b") is not None and float(p["X_27b"]) > float(p.get("X_mrl") or 0.0)
    m, b = p.get("basin_mrl"), p.get("basin_27b")
    if b is None or b.get("value") is None:
        return False
    if m is None or m.get("value") is None:
        return True
    mv, bv = float(m["value"]), float(b["value"])
    if t["family"] == "T1pub":
        return bv > mv
    if t["family"] == "T4":
        r = b.get("residual")
        return (mv - bv) > (float(r) if r is not None else 0.0)
    s = float(b.get("s_P") or 0.0)
    return s > 0.0 and (mv - bv) / s > BC.T3_TOL


def _gate(t, a):
    """None when the turn goes to the condenser, else the reason it is dropped (Gate 2 / no unit)."""
    if t["stream"] == "s1":
        pp = os.path.join(a.paired, t["root"] + ".json")
        if not os.path.exists(pp):
            return "gate2 paired rollout missing"
        p = json.load(open(pp))
        if not p.get("ok"):
            return "gate2 paired rollout missing"
        if not _gate2_ok(t, p):
            return f"gate2 {t['phase']} not above M_RL"
    if not os.path.exists(os.path.join(a.units, _key(t["turn_id"]) + ".json")):
        return "no 98v4b unit"
    return None


def run_cond(a):
    from concurrent.futures import ThreadPoolExecutor, as_completed
    lw = json.load(open(a.lcapw))["families"]
    tok9 = _tok(a.tok9)
    T = [t for t in read_jsonl(a.turns) if t.get("stream") in ("s1", "s2")]
    random.Random(0).shuffle(T)                              # families interleaved: early turns cover every family
    od = os.path.join(a.out, "cond")
    os.makedirs(od, exist_ok=True)
    urls = a.base_url.split(",")
    todo = []
    for t in T:
        fp = os.path.join(od, _key(t["turn_id"]) + ".json")
        if os.path.exists(fp) or _gate(t, a):
            continue
        todo.append((t, fp))
    print(f"cond: {len(T)} turns, {len(todo)} to condense", flush=True)
    stop = os.environ.get("CBD_STOP_FILE")

    def one(i, t, fp):
        try:
            u = json.load(open(os.path.join(a.units, _key(t["turn_id"]) + ".json")))
            f = lw[t["family"]]
            r = cond_turn(t, u, urls[i % len(urls)], tok9, int(f["L_cap"]), float(f["W_q50"]), fp)
            _write(fp, r)
            return None
        except Exception:                                    # noqa: BLE001
            return f"{t['turn_id']}: {traceback.format_exc()[-800:]}"
    done = 0
    with ThreadPoolExecutor(a.conc) as ex:
        futs = [ex.submit(one, i, t, fp) for i, (t, fp) in enumerate(todo)]
        for g in as_completed(futs):
            err = g.result()
            if err:
                print("cond error", err, flush=True)
            done += 1
            if done % 20 == 0:
                print(f"cond: {done}/{len(todo)}", flush=True)
            if stop and os.path.exists(stop):
                print("cond: stop file present, cancelling the rest", flush=True)
                for h in futs:
                    h.cancel()
                break
    print("cond: end", flush=True)


def summarise(a, write_pairs: bool):
    tok9 = _tok(a.tok9)
    T = [t for t in read_jsonl(a.turns) if t.get("stream") in ("s1", "s2")]
    od = os.path.join(a.out, "cond")
    gate, side_st, msk = defaultdict(Counter), defaultdict(Counter), defaultdict(Counter)
    pairs = []
    for t in T:
        fam = t["family"]
        gate[fam]["turns"] += 1
        g = _gate(t, a)
        if g:
            gate[fam][g] += 1
            continue
        fp = os.path.join(od, _key(t["turn_id"]) + ".json")
        if not os.path.exists(fp):
            gate[fam]["not condensed yet"] += 1
            continue
        r = json.load(open(fp))
        cap = "capped" if r.get("capped") else "closed"
        for sd, key in (("pos", "pos_samples"), ("neg", "neg_samples")):
            ss = r.get(key)
            if ss is None:
                continue
            k = f"{fam}|{sd}|{cap}"
            side_st[k]["runs"] += 1
            side_st[k]["passed"] += int(any(not s["fails"] for s in ss))
            side_st[k]["samples"] += len(ss)
            for s in ss:
                for x in s["fails"]:
                    side_st[k]["fails: " + x.split(" (")[0]] += 1
        if r.get("drop"):
            gate[fam][f"{r['drop']} ({cap})" if r["drop"].startswith("y") else r["drop"]] += 1
            continue
        pos, neg = r["pos"], r["neg_side"]
        for sd, nm in ((pos, "pos"), (neg, "neg")):
            z = int(sd["z_len"])
            m0, fm = sd["mask0"], sd["fmask"]
            c = msk[f"{fam}|{t['stream']}|{nm}"]
            c["think tokens"] += sum(m0[:z])
            c["think tokens masked"] += sum(1 for x, y in zip(m0[:z], fm[:z]) if x and not y)
            c["answer tokens"] += sum(m0[z:])
            c["answer tokens masked"] += sum(1 for x, y in zip(m0[z:], fm[z:]) if x and not y)
            for kk, vv in (r.get("mask_pos" if nm == "pos" else "mask_neg") or {}).items():
                c[kk] += vv
        zp, ap = span_tokens(pos)
        zn, an = span_tokens(neg)
        if min(zp, ap, an) <= 0:
            gate[fam]["empty span after masking"] += 1
            continue
        gate[fam][f"kept ({cap})"] += 1
        pairs.append({"pair_id": f"{t['stream']}|{t['turn_id']}", "stream": t["stream"], "family": fam,
                      "phase": t["phase"], "label": t["label"], "root": t["root"], "prompt_ids": r["prompt_ids"],
                      "pos": pos, "neg": neg, "a_plus": ap,
                      "source": {"turn_id": t["turn_id"], "pos_kind": "cond27b", "capped": r.get("capped"),
                                 "ctx_hash": r.get("ctx_hash"), "action_text": t["action_text"], "parent": t["parent"],
                                 "neg_action": r.get("neg_action"), "neg_parent": r.get("neg_parent")}})
    if write_pairs and a.s3 and os.path.exists(a.s3):
        for p in read_jsonl(a.s3):
            f = p["family"]
            for nm in ("pos", "neg"):
                sd = p[nm]
                fm = forecast_mask(f, sd, tok9)
                m0 = list(sd.get("mask0") or sd["mask"])
                sd["mask0"], sd["fmask"] = m0, fm
                sd["mask"] = [int(x) * int(y) for x, y in zip(m0, fm)]
                z = int(sd["z_len"])
                c = msk[f"{f}|s3|{nm}"]
                c["think tokens"] += sum(m0[:z])
                c["think tokens masked"] += sum(1 for x, y in zip(m0[:z], fm[:z]) if x and not y)
                c["answer tokens"] += sum(m0[z:])
                c["answer tokens masked"] += sum(1 for x, y in zip(m0[z:], fm[z:]) if x and not y)
            zp, ap = span_tokens(p["pos"])
            zn, an = span_tokens(p["neg"])
            if min(zp, ap, an) <= 0:
                gate[f]["s3 empty span after the forecast mask"] += 1
                continue
            p["a_plus"] = ap
            gate[f]["s3 kept"] += 1
            pairs.append(p)
    fam_n = Counter(p["family"] for p in pairs)
    st_n = Counter(f"{p['family']}|{p['stream']}" for p in pairs)
    summ = {"pairs": len(pairs), "by_family": dict(fam_n), "by_family_stream": dict(st_n),
            "gates": {f: dict(sorted(c.items())) for f, c in sorted(gate.items())},
            "sides": {k: dict(sorted(c.items())) for k, c in sorted(side_st.items())},
            "masked": {k: dict(c) for k, c in sorted(msk.items())}}
    if write_pairs:
        tmp = os.path.join(a.out, "pairs.jsonl.tmp")
        with open(tmp, "w") as f:
            for p in pairs:
                f.write(json.dumps(p) + "\n")
        os.replace(tmp, os.path.join(a.out, "pairs.jsonl"))
        _write(os.path.join(a.out, "counts.json"), summ)
    print(json.dumps(summ, indent=1))
    return summ


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=["cond", "assemble", "summary"])
    p.add_argument("--turns", required=True)
    p.add_argument("--units", required=True)
    p.add_argument("--paired", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--base-url")
    p.add_argument("--tok9", required=True)
    p.add_argument("--lcapw")
    p.add_argument("--s3")
    p.add_argument("--conc", type=int, default=128)
    a = p.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    if a.phase == "cond":
        run_cond(a)
    else:
        summarise(a, a.phase == "assemble")


if __name__ == "__main__":
    sys.exit(main())
