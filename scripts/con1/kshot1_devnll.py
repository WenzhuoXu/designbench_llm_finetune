"""kshot1: dev NLL by position (GPU, forward only). For each held-out kshot1 row, the weighted user-side tokens
(conseq_format.encode_user_spans) are split by which CHECK RESULT message they fall in (position 0..k-1 in the row);
reported per position: the mean NLL of the weight-1 tokens (the direction-bearing ones) and of all weighted tokens,
for the base model (fresh LoRA, B = 0) and for each given adapter; then positions 1..k-1 pooled vs position 0, and the
weight-1 NLL by message-index bucket (0, 1-3, 4-7, 8-11). With --shuf-rows the same on SHUF dev rows (each dev state
followed by another problem's results, kshot1_build.shuf_row).

    python kshot1_devnll.py --config CFG --rows dev.jsonl [--shuf-rows dev_shuf.jsonl] [--adapter NAME=DIR ...] --out R
"""
import argparse
import collections
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
BUCKETS = ((0, 0), (1, 3), (4, 7), (8, 11))       # message-index buckets (coordinator 11-30)


def positions(tok, row):
    """per completion token: the index of the CHECK RESULT message it falls in (-1 before the first)."""
    from llm_finetune.rl_dataxp.conseq_format import encode_user_spans
    msgs = row["messages"]
    e = encode_user_spans(tok, msgs)
    content = msgs[1]["content"]
    text = tok.apply_chat_template(msgs[:2], tokenize=False, add_generation_prompt=False)
    base = text.find(content)
    starts, i = [], row["kshot1"]["results_start"]
    while True:
        j = content.find("CHECK RESULT for ", i)
        if j < 0:
            break
        starts.append(base + j)
        i = j + 1
    offs = tok(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
    offs = offs[len(e["prompt_ids"]):]
    pos = []
    for s, _ in offs:
        p = -1
        for k, st in enumerate(starts):
            if s >= st:
                p = k
        pos.append(p)
    return e, pos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--rows", required=True)
    ap.add_argument("--shuf-rows", default=None, help="SHUF dev rows: each state with another problem's results")
    ap.add_argument("--adapter", action="append", default=[])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import torch
    from llm_finetune.rl_dataxp import trainer as TR
    cfg = TR.load_config(a.config, [])
    cfg["run_dir"] = "/tmp/kshot1_devnll"
    dev = torch.device("cuda", 0)
    policy = TR.Policy(cfg, dev)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(cfg["model"]["path"], trust_remote_code=True)
    sets = [("dev", a.rows)] + ([("SHUF", a.shuf_rows)] if a.shuf_rows else [])
    data = {}
    for lab, path in sets:
        rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
        data[lab] = (rows, [positions(tok, r) for r in rows])
    out = []
    for name, adir in [("base", None)] + [tuple(x.split("=", 1)) for x in a.adapter]:
        if adir:
            policy.load_adapter_weights(adir)
        for lab, (rows, prepared) in data.items():
            S = collections.defaultdict(lambda: [0.0, 0, 0.0, 0.0])     # pos -> [nll1 sum, n1, wnll sum, w sum]
            F = collections.defaultdict(lambda: collections.defaultdict(lambda: [0.0, 0]))
            with torch.no_grad():
                for r, (e, pos) in zip(rows, prepared):
                    lp, _ = policy.logprobs(e["prompt_ids"], e["completion_ids"], 1.0)
                    lp = lp.float().cpu().tolist()
                    for x, w, p in zip(lp, e["mask"], pos):
                        if w <= 0 or p < 0:
                            continue
                        s = S[p]
                        s[2] += -x * w
                        s[3] += w
                        if w >= 1.0:
                            s[0] += -x
                            s[1] += 1
                            F[r["domain"]][p][0] += -x
                            F[r["domain"]][p][1] += 1
            out.append("## %s on %s rows (%d)%s" % (name, lab, len(rows), (" (%s)" % adir) if adir else
                                                     " (fresh LoRA, B = 0: the base model)"))
            out.append("  position: mean NLL of weight-1 (direction) tokens (n) | weighted mean NLL")
            for p in sorted(S):
                s = S[p]
                out.append("    %2d  %.4f (%d) | %.4f" % (p, s[0] / max(1, s[1]), s[1], s[2] / max(1e-9, s[3])))
            n0 = S[0][0] / max(1, S[0][1])
            rest = [S[p] for p in S if p >= 1]
            nr = sum(s[0] for s in rest) / max(1, sum(s[1] for s in rest))
            out.append("  positions 1..%d vs 0 (weight-1 tokens): %.4f vs %.4f, difference %+.4f" % (max(S), nr, n0,
                                                                                                    nr - n0))
            bl = []
            for b0, b1 in BUCKETS:
                ss = [S[p] for p in range(b0, b1 + 1) if p in S]
                bl.append("%d-%d %.4f (%d)" % (b0, b1, sum(s[0] for s in ss) / max(1, sum(s[1] for s in ss)),
                                                sum(s[1] for s in ss)))
            out.append("  BUCKETS %s %s weight-1 NLL by message index: %s" % (name, lab, " | ".join(bl)))
            for f in sorted(F):
                d0 = F[f][0][0] / max(1, F[f][0][1])
                rr = [F[f][p] for p in F[f] if p >= 1]
                dr = sum(x[0] for x in rr) / max(1, sum(x[1] for x in rr))
                fb = []
                for b0, b1 in BUCKETS:
                    ss = [F[f][p] for p in range(b0, b1 + 1) if p in F[f]]
                    fb.append("%.3f" % (sum(x[0] for x in ss) / max(1, sum(x[1] for x in ss))))
                out.append("    %-10s 1..%d %.4f vs 0 %.4f (%+.4f) | buckets %s" % (f, max(S), dr, d0, dr - d0,
                                                                                   " ".join(fb)))
    open(a.out, "w").write("\n".join(out) + "\n")
    print("\n".join(out))
    print("KSHOT1_DEVNLL_DONE")


if __name__ == "__main__":
    main()
