"""Cold-start stage A, the training rows (coordinator's build order 12-02): verified teacher traces -> rows that
llm_finetune/rl_dataxp/sft_rows.py trains (supervise 'token_ids', the think-row path kshot2's R rows used).

    python coldstart_rows.py --pool DIR/pool.jsonl.gz --kept DIR2/kept.jsonl --tokenizer MODEL --out rows.jsonl \\
        [--quota N] [--examples K]

Row:
  messages   [system, user (the pool question, unchanged), assistant{reasoning_content, content}]
  reasoning_content  the teacher's reasoning text, stripped of leading / trailing whitespace (the student prompt goes
             out unchanged, so there is no elicitation instruction to strip)
  content    the measurement layout re-rendered from the teacher's parsed answer (coldstart_verify's reading), as
             targets.render writes the 'dir' form: 'VERDICT: applied', 'FEASIBLE AFTER: yes|no', 'VIOLATED AFTER: <the
             constraints in the status block's order, or none>', 'CHANGES:', then one line '  %-22s <word>' per named
             metric with a simulated value, in sorted order (every named metric)
  tokens     conseq_format.encode (sft_rows' every_assistant layout): prompt_ids = apply_chat_template([system, user],
             add_generation_prompt=True), the prompt think_client sends at measurement (skill_client.prompt_ids, the
             template's default xhigh line, ending '<think>\\n'); completion = reasoning + '\\n</think>\\n\\n' + content
             + '<|im_end|>', the layout the student's answer follows at measurement (think, forced or own close, answer)
  mask       1 on every completion token except the tokens of the CHANGES lines of flagged metrics (kind 'flag:*' in the
             pool: label, categorical, exo, subthreshold, needs_solve; the v2 line flags), which weigh 0; those lines stay
             in the question and in the answer
--quota N: at most N rows per family, in the pool's draw order. --examples K: K rows printed with their answer read back
through phase0_score's reader (facets.pred_facets(text, 'dir', q) on the decoded answer tokens), and the read-back over
every row summarised.
"""
import argparse
import collections
import gzip
import importlib.util
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("CON1_LIB", HERE)
import facets as F  # noqa: E402
from targets import NL  # noqa: E402

REPO = os.path.abspath(os.path.join(HERE, "..", ".."))


def load_conseq_format():
    """llm_finetune/rl_dataxp/conseq_format.py by path (no package import)."""
    p = os.path.join(REPO, "llm_finetune", "rl_dataxp", "conseq_format.py")
    spec = importlib.util.spec_from_file_location("conseq_format", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def render(q, parsed):
    """(content, {metric: (start, end)} of each CHANGES line) from the parsed answer."""
    lines = ["VERDICT: applied", "FEASIBLE AFTER: " + ("yes" if parsed["feasible"] else "no"),
             "VIOLATED AFTER: " + (", ".join(q["violated"]) if q["violated"] else "none"), "CHANGES:"]
    spans, pos = {}, sum(len(x) + 1 for x in lines)
    for k in sorted(q["metrics0"]):
        if k not in q["truth"]:
            continue
        ln = "  %-22s %s" % (k, parsed["dir"][k])
        spans[k] = (pos, pos + len(ln))
        lines.append(ln)
        pos += len(ln) + 1
    return NL.join(lines), spans


def readback(tok, row, q):
    """phase0_score's reading of the row's answer tokens: (H right, H lines, feasible ok, violated ok)."""
    text = tok.decode(row["completion_ids"])
    ans = text.split("</think>", 1)[1] if "</think>" in text else ""
    ans = ans.replace("<|im_end|>", "").strip()
    pf = F.pred_facets(ans, "dir", {"metrics0": q["metrics0"]})
    w = dict(pf.get("dir") or {}) if pf["regime"].startswith("applied") else {}
    right = sum(w.get(k, "none") == td for k, td in q["H"].items())
    return (right, len(q["H"]), (pf["regime"] == "applied-feasible") == bool(q["feasible"]),
            set(pf.get("violated") or ()) == set(q["violated"]), ans)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True)
    ap.add_argument("--kept", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--quota", type=int, default=0)
    ap.add_argument("--examples", type=int, default=0)
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    CF = load_conseq_format()
    P = {}
    for l in gzip.open(a.pool, "rt", encoding="utf-8"):
        if l.strip():
            q = json.loads(l)
            P[q["qid"]] = q
    K = [json.loads(l) for l in open(a.kept, encoding="utf-8") if l.strip()]
    K.sort(key=lambda r: (P[r["qid"]]["variant"], P[r["qid"]]["draw_rank"]))
    C, per = collections.Counter(), collections.Counter()
    rb = collections.Counter()
    shown = 0
    with open(a.out, "w", encoding="utf-8") as fo:
        for r in K:
            q = P[r["qid"]]
            f = q["variant"]
            if a.quota and per[f] >= a.quota:
                C[f + " kept traces over the quota"] += 1
                continue
            content, spans = render(q, r["parsed"])
            zero = {k: q["kind"][k].split(":", 1)[1] for k in spans if q["kind"].get(k, "").startswith("flag:")}
            msg = {"role": "assistant", "reasoning_content": (r.get("reasoning") or "").strip(), "content": content,
                   "supervise_spans": [], "fixed_weight": 1.0, "zero_spans": [list(spans[k]) for k in sorted(zero)]}
            e = CF.encode(tok, [{"role": "system", "content": q["system"]}, {"role": "user", "content": q["user"]}, msg])
            row = {"supervise": "token_ids", "domain": f, "tier": "coldstart_a", "sid": q["qid"],
                   "instance": q["problem_id"], "prompt_ids": e["prompt_ids"], "completion_ids": e["completion_ids"],
                   "mask": [float(x) for x in e["mask"]],
                   "messages": [{"role": "system", "content": q["system"]}, {"role": "user", "content": q["user"]},
                                {"role": "assistant", "reasoning_content": msg["reasoning_content"],
                                 "content": content}],
                   "coldstart": {"move": q["move"], "state_sid": q["state_sid"], "t": q["t"], "draw": r["draw"],
                                 "think_tokens": r["think_tokens"], "H": q["H"], "minority": sorted(q["minority"]),
                                 "hard": q["hard"], "zero_lines": zero, "reply": r.get("reply") or {}}}
            fo.write(json.dumps(row, ensure_ascii=False) + "\n")
            per[f] += 1
            C["rows"] += 1
            C["completion tokens"] += len(e["completion_ids"])
            C["completion tokens at weight 0"] += sum(1 for x in e["mask"] if x == 0)
            for k, why in zero.items():
                C["zero-weight lines: " + why] += 1
            hr, hn, fe, vi, ans = readback(tok, row, q)
            rb["H lines"] += hn
            rb["H lines right"] += hr
            rb["rows"] += 1
            rb["feasible right"] += fe
            rb["violated right"] += vi
            if shown < a.examples:
                shown += 1
                print("=" * 20, "example %d: %s (%s, draw %d, think %d tokens, minority %s)" % (
                    shown, q["qid"], f, r["draw"], r["think_tokens"], sorted(q["minority"]) or "none"))
                print("  prompt tokens %d, completion tokens %d, weight-0 tokens %d (lines %s)" % (
                    len(e["prompt_ids"]), len(e["completion_ids"]), sum(1 for x in e["mask"] if x == 0), zero or "none"))
                print("  answer as decoded from the row's tokens:\n    " + ans.replace("\n", "\n    "))
                print("  phase0_score's reader on it: H %d / %d right | feasible %s | violated %s" % (
                    hr, hn, "right" if fe else "WRONG", "right" if vi else "WRONG"))
    print("rows per family: %s" % dict(per))
    for k in sorted(C):
        print("  %s: %d" % (k, C[k]))
    print("read-back over all rows: H %d / %d right, feasible right %d / %d, violated right %d / %d" % (
        rb["H lines right"], rb["H lines"], rb["feasible right"], rb["rows"], rb["violated right"], rb["rows"]))
    print("COLDSTART_ROWS_DONE")


if __name__ == "__main__":
    main()
