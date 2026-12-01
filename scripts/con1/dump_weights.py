"""Per-token loss weights of one consequence row, as the trainer computes them (conseq_format.encode, the model's
tokenizer): the first answer token by token, then a summary over the whole row.

    python dump_weights.py ROWS.jsonl TOKENIZER_DIR [--line 0]
"""
import argparse
import collections
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rows")
    ap.add_argument("tokenizer")
    ap.add_argument("--line", type=int, default=0)
    a = ap.parse_args()
    from transformers import AutoTokenizer
    from llm_finetune.rl_dataxp.conseq_format import encode
    tok = AutoTokenizer.from_pretrained(a.tokenizer, trust_remote_code=True)
    with open(a.rows, encoding="utf-8") as f:
        for k, line in enumerate(f):
            if k == a.line:
                row = json.loads(line)
                break
    msgs = row["messages"]
    if row.get("supervise") in ("answer_nothink", "token_ids"):     # kshot2 P / R rows: through the trainer's own path
        from llm_finetune.rl_dataxp.sft_rows import row_sample
        e = row_sample(row, tok)
        ids, mask = e["completion_ids"], e["mask"]
        print("row %d: %s %s %s; prompt %d tokens (weight 0), completion %d tokens" % (
            a.line, row["supervise"], row["domain"], row["sid"], len(e["prompt_ids"]), len(ids)))
        print("prompt tail: %r" % tok.decode(e["prompt_ids"][-40:]))
        show = list(range(len(ids))) if len(ids) <= 160 else list(range(100)) + list(range(len(ids) - 30, len(ids)))
        print("completion, token by token (index weight token)%s:" % ("" if len(ids) <= 160 else
                                                                      ", first 100 and last 30"))
        for i in show:
            print("  %5d %-5s %r" % (i, "%g" % mask[i], tok.decode([ids[i]])))
        c = collections.Counter("%g" % w for w in mask)
        print("whole row: %d completion tokens; weights %s" % (len(mask), dict(sorted(c.items()))))
        return
    if row.get("supervise") == "user_spans":           # kshot1 rows: weights on the user-side result block
        from llm_finetune.rl_dataxp.conseq_format import encode_user_spans
        e = encode_user_spans(tok, msgs)
        ids, mask = e["completion_ids"], e["mask"]
        print("row %d: %s %s, %d results; prompt %d tokens (weight 0), weighted part %d tokens" % (
            a.line, row["domain"], row["sid"], len(row["kshot1"]["moves"]), len(e["prompt_ids"]), len(ids)))
        heads = [i for i in range(len(ids)) if tok.decode([ids[i]]).strip().startswith("CHECK")]
        cut = heads[1] if len(heads) > 1 else 0
        cut2 = heads[2] if len(heads) > 2 else len(ids)
        print("second result message, token by token (weight  token):")
        for t, w in zip(ids[cut:cut2], mask[cut:cut2]):
            print("  %-5s %r" % (("%g" % w), tok.decode([t])))
        c = collections.Counter("%g" % w for w in mask)
        print("whole row: %d weighted-part tokens; weights %s" % (len(mask), dict(sorted(c.items()))))
        return
    e = encode(tok, msgs)
    ids, mask = e["completion_ids"], e["mask"]
    first = msgs[2]
    print("row %d: %s %s, %d questions; answer keys %s; prefix_weight %s, fixed_weight %s" % (
        a.line, row["domain"], row["sid"], len(row["con1"]["moves"]), sorted(first), first.get("prefix_weight"),
        first.get("fixed_weight")))
    if len(msgs) > 3:
        print("second question: %r" % msgs[3]["content"])
    # the first answer = the completion of the row cut after it
    n_first = len(encode(tok, msgs[:3])["completion_ids"])
    print("first answer, token by token (weight  token):")
    for t, w in zip(ids[:n_first], mask[:n_first]):
        print("  %-5s %r" % (("%g" % w), tok.decode([t])))
    c = collections.Counter("%g" % w for w in mask)
    think = [w for t, w in zip(ids, mask) if tok.decode([t]) == "</think>"]
    print("whole row: %d completion tokens; weights %s; '</think>' tokens %d, their weights %s" % (
        len(mask), dict(sorted(c.items())), len(think), sorted(set(think))))


if __name__ == "__main__":
    main()
