"""cs4_rows.py SEL_DIR OUT_DIR (through cs4_env.sh): cs4's rows from the selected paths and the backbone, vetted by row checks.

Path rows  the request rebuilt from the log with the harness (Episode.from_log + build_messages at the stored k), its hash equal to the stored context
           hash; completion = reasoning + close + shown answer + <|im_end|> (cs3's completion).
Backbone   cs3 round 3 (13,578 rows: rows_s2.jsonl after its 1,189 screened lines) without its first-revision T4 rows, whose episodes enter once as the
           current-revision replay kept in lab27 step 8 (2,006 Flash rows); lab27 step 8 (11,416 rows).
All rows   forecast sentences (a number on a solver output after a prediction marker, sgo_forecast.py's rule) masked in thought and answer; identical
           prompt / reply rows kept once (path rows first, then lab27 step 8, then cs3).
Row checks (a row that fails is dropped and counted): split train, not a held-out problem; prompt and completion ids are the encoding of the stored
           text; ends in <|im_end|>; one closing tag; under 65,536 tokens; answer parses (dopt.parse) with an existing parent; its action parses in the
           family's grammar; the same action on the same parent is not already in the prompt; no other script or special token (dopt.accept); every checkable arithmetic identity correct (cs4_arith). A path with a failing turn is
           left out whole.
OUT_DIR/rows_cs4.jsonl, report.json (family x writer x source, own-row share, lengths, drops), prompts.json (the distinct instruction texts by family).
"""
import collections
import hashlib
import json
import multiprocessing as mp
import os
import re
import sys

import mpr1_env as E
from cs4_arith import check
from cs4_select import reply_of
from dopt import accept as AC
from dopt.context import TEMPLATE_KWARGS, build_messages, context_record, render_ids
from dopt.episode import Episode
from dopt.families import make_env
from dopt.parse import parse_answer
from dopt.replay import read_log
from dopt_rl import sgo_forecast as FC

R9 = "/project/community/wxu2/dopt_b1_9b"
S2 = R9 + "/lab27/step2/work/rows/rows_s2.jsonl"
S8 = R9 + "/lab27/step8/work/rows/rows_s8.jsonl"
FCQ = {"T1": "T1pub", "T1s": "T1pub"}
FC._QTY["T2pub"] = FC._QTY["T2"] = r"(\bcl\b|\bcd\b|\bcm\b|lift|drag|l/d|thickness|t/c|area|moment|counts?|camber|separation)"
CUT = re.compile(r"\n</think>\n\n")


def heldout():
    h = set()
    for f in ("T1pub", "T4", "T3"):
        h |= {json.loads(l)["problem_id"] for l in open(f"{R9}/rs1_prep/heldout/{f}.jsonl")}
    return h | {json.loads(l)["problem_id"] for l in open(f"{R9}/lab27/step5/data/T2pub_v1_heldout_lab.jsonl")}


HELD = heldout()


def mask_of(fam, text, ids):
    enc = E.HW.TOK(text, add_special_tokens=False, return_offsets_mapping=True)
    if list(enc["input_ids"]) != list(ids):
        return None
    m = CUT.search(text)
    fq = FCQ.get(fam, fam)
    sp = FC.forecast_char_spans(fq, text[:m.start()]) + [(a + m.end(), b + m.end()) for a, b in FC.forecast_char_spans(fq, text[m.end():])]
    return [0.0 if any(a < e and s < b for a, b in sp) else 1.0 for s, e in enc["offset_mapping"]]


def finish(r, grammar=None, nodes=None):
    """Mask and checks of one row; returns (row, None) or (None, why)."""
    fam = r["family_id"]
    a = r["messages"][-1]
    text = a["reasoning_content"] + "\n</think>\n\n" + a["content"] + "<|im_end|>"
    if r["split"] != "train" or r["problem_id"] in HELD:
        return None, "not a training problem"
    if len(CUT.findall(text)) != 1 or "<think>" in text:
        return None, "think tags"
    ids = r["completion_ids"]
    mk = mask_of(fam, text, ids)
    if mk is None:
        return None, "completion ids are not the text's"
    if not any(mk):
        return None, "nothing supervised"
    if len(r["prompt_ids"]) + len(ids) > 65536:
        return None, "over 65,536 tokens"
    if AC._SCRIPT.search(text):
        return None, "other script"
    pa = parse_answer(a["content"])
    if pa.get("error") or pa.get("parent") is None or not (pa.get("rationale") or "").strip():
        return None, "answer does not parse"
    hist = "\n".join(m["content"] for m in r["messages"][:-1])
    if nodes is not None and int(pa["parent"]) >= nodes:
        return None, "parent does not exist"
    if not re.search(rf"#{int(pa['parent'])}\b", hist):
        return None, "parent not in the prompt"
    for m in r["messages"][:-1]:
        if m["role"] == "assistant":
            q = parse_answer(m["content"])
            if not q.get("error") and q["parent"] == pa["parent"] and q["action_text"].strip() == pa["action_text"].strip():
                return None, "same action on the same parent in the prompt"
    r["mask"] = mk
    r["arith"] = [len(x) if isinstance(x, list) else x for x in check(text)]
    if r["arith"][1]:
        return None, "wrong arithmetic"
    r["fc_masked"] = int(len(mk) - sum(mk))
    r["row_hash"] = hashlib.sha1(json.dumps([r["prompt_ids"], ids]).encode()).hexdigest()
    r["sys_hash"] = hashlib.sha1(re.sub(r"[-+]?\d[\d.,e+-]*", "N", r["messages"][0]["content"]).encode()).hexdigest()[:10]
    return r, None


def path_rows(w):
    out = []
    try:
        recs = [dict(r) for r in read_log(w["log"])[0]]
        P = recs[0]["problem"]
        env = make_env(P["family"])
        D = [r for r in recs if r["type"] == "decision"]
        for t in w["turns"]:
            r = D[t]
            ep, mism = Episode.from_log(recs, env, upto=t, resolve=False)
            if mism:
                out.append((None, "restore mismatch"))
                continue
            msgs = build_messages(ep, int(r["context"]["k_used"]))
            if context_record(msgs)["hash"] != r["context"]["hash"]:
                out.append((None, "prompt differs from the stored request"))
                continue
            p = reply_of(r)
            rs, ct = p["reasoning"].strip(), (r["shown"] or "").strip()
            ids = E.HW.TOK.encode(rs + "\n</think>\n\n" + ct + "<|im_end|>", add_special_tokens=False)
            row = {"problem_id": P["problem_id"], "family": P["family"], "family_id": w["cell"].split("|")[0], "split": P["split"], "group_id": P.get("group_id"), "episode_id": recs[0]["episode_id"],
                   "sid": w["state"], "j": t, "call": r["outcome"]["call"], "phase": w["cell"].split("|")[1], "teacher_model": {"9b": "own:" + w["ckpt"], "27b": "Qwen3.8-27B", "flash": "Flash"}[w["writer"]],
                   "kind": r["outcome"]["kind"], "valid": True, "forced_close": False, "think_tokens": p.get("think_tokens"), "chat_template_kwargs": dict(TEMPLATE_KWARGS),
                   "messages": msgs + [{"role": "assistant", "reasoning_content": rs, "content": ct}], "supervise": "token_ids", "prompt_ids": [int(x) for x in render_ids(E.HW.TOK, msgs)],
                   "completion_ids": [int(x) for x in ids], "mask": None, "source": "cs4_" + w["src"], "domain": w["cell"].split("|")[0], "writer": w["writer"], "path": w["path"], "path_G": w["G"]}
            out.append(finish(row, nodes=len(ep.nodes)))
    except Exception as e:                                              # noqa: BLE001
        out.append((None, "error " + repr(e)[:100]))
    return [(None if a is None else json.dumps(a), None if a is None else meta(a), b, w["cell"].split("|")[0]) for a, b in out]


def meta(r):
    return {k: r.get(k) for k in ("family_id", "writer", "source", "row_hash", "sys_hash", "fc_masked", "arith", "problem_id", "phase")} | {"p": len(r["prompt_ids"]), "c": len(r["completion_ids"])}


def writer_of(r):
    m = str(r.get("teacher_model")).lower()
    return "flash" if "flash" in m else "27b" if "27b" in m else m


def back_row(a):
    src, line = a
    r = json.loads(line)
    fam = r.get("family_id") or r["family"]
    r["family_id"] = {"t1_analog": "T1"}.get(fam, fam)
    if src == "cs3_r3" and r["family_id"] == "T4":
        return None, None, "first-revision T4 row", "T4"
    r["writer"], r["source_file"], r["source"] = writer_of(r), src, src + ":" + str(r.get("source") or "")
    a, b = finish(r)
    return (None if a is None else json.dumps(a), None if a is None else meta(a), b, r["family_id"])


def backbone():
    for l in open(S8, encoding="utf-8"):
        yield "lab27s8", l
    for i, l in enumerate(open(S2, encoding="utf-8")):
        if i >= 1189:
            yield "cs3_r3", l


def main():
    sel, out = sys.argv[1:3]
    os.makedirs(out, exist_ok=True)
    E._init(R9 + "/merged_fcr1g17")
    W = [json.loads(l) for l in open(sel + "/paths.jsonl")]
    seen, drop, M, sysx = set(), collections.Counter(), [], collections.defaultdict(dict)
    with mp.get_context("fork").Pool(int(os.environ.get("NW", "16"))) as pool, open(out + "/rows_cs4.jsonl.tmp", "w", encoding="utf-8") as f:

        def put(line, m, why, fam, src):
            if line is None:
                drop[f"{src} | {fam} | {why}"] += 1
                return
            if m["row_hash"] in seen:
                drop[f"{src} | {fam} | identical row"] += 1
                return
            seen.add(m["row_hash"])
            if m["sys_hash"] not in sysx[m["family_id"]]:
                r = json.loads(line)
                sysx[m["family_id"]][m["sys_hash"]] = {"n": 0, "source": m["source"], "system": r["messages"][0]["content"], "user0": r["messages"][1]["content"][:3000]}
            sysx[m["family_id"]][m["sys_hash"]]["n"] += 1
            f.write(line + "\n")
            M.append(m)

        for L in pool.imap(path_rows, W, chunksize=4):
            if any(line is None for line, *_ in L):                      # every turn through hand-off must qualify: the whole path is left out
                drop[f"path | {L[0][3]} | paths left out"] += 1
                drop[f"path | {L[0][3]} | turns of paths left out"] += len(L)
                for w in {why for line, _m, why, _f in L if line is None}:
                    drop[f"path | {L[0][3]} | reason: {w}"] += 1
                continue
            for line, m, why, fam in L:
                put(line, m, why, fam, "path")
        n = 0
        for line, m, why, fam in pool.imap(back_row, backbone(), chunksize=8):
            n += 1
            put(line, m, why, fam, "backbone")
    os.replace(out + "/rows_cs4.jsonl.tmp", out + "/rows_cs4.jsonl")
    q = lambda v, p: sorted(v)[min(len(v) - 1, int(p * len(v)))]        # noqa: E731
    T, FW, PH = collections.Counter(), collections.Counter(), collections.Counter()
    for m in M:
        s = m["source"].split(":")[0]
        T[(m["family_id"], m["writer"], s)] += 1
        FW[(m["family_id"], m["writer"])] += 1
        PH[(m["family_id"], m["phase"], m["writer"])] += 1
    own = [m for m in M if m["writer"] == "9b"]
    rep = {"rows": len(M), "own_rows": len(own), "own_share": len(own) / len(M), "own_share_of_supervised_tokens": sum(m["c"] - m["fc_masked"] for m in own) / sum(m["c"] - m["fc_masked"] for m in M),
           "backbone_lines_read": n, "by_family_writer_source": {" | ".join(k): v for k, v in sorted(T.items())}, "by_family_writer": {" | ".join(k): v for k, v in sorted(FW.items())},
           "by_family_phase_writer": {" | ".join(map(str, k)): v for k, v in sorted(PH.items(), key=str)},
           "problems": {fm: len({m["problem_id"] for m in M if m["family_id"] == fm}) for fm in sorted({m["family_id"] for m in M})},
           "own_problems": {fm: len({m["problem_id"] for m in own if m["family_id"] == fm}) for fm in sorted({m["family_id"] for m in own})},
           "tokens": {"prompt": sum(m["p"] for m in M), "completion": sum(m["c"] for m in M), "forecast_masked": sum(m["fc_masked"] for m in M), "total_p50": q([m["p"] + m["c"] for m in M], .5),
                      "total_p90": q([m["p"] + m["c"] for m in M], .9), "total_max": max(m["p"] + m["c"] for m in M)},
           "arithmetic": {w: {"identities": sum(m["arith"][0] for m in M if m["writer"] == w), "wrong": sum(m["arith"][1] for m in M if m["writer"] == w),
                              "rows_with_a_wrong_one": sum(m["arith"][1] > 0 for m in M if m["writer"] == w)} for w in sorted({m["writer"] for m in M})},
           "drops": dict(sorted(drop.items())), "instruction_texts": {k: len(v) for k, v in sysx.items()}}
    json.dump(rep, open(out + "/report.json", "w"), indent=1)
    json.dump(sysx, open(out + "/prompts.json", "w"), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
