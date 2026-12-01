"""kshot3 reward and credit (CPU, tokenizer only): rollouts -> training samples with per-token advantages + stats.

    python kshot3_score.py --prompts prompts.jsonl --rollouts rollouts.jsonl --model MODEL --out samples.jsonl \\
        --stats stats.json

Per sample: facets.pred_facets(answer text, 'dir', q) (lib_v9's reader). Per weight-1 line k of the question (the
prompt's truth): right = 1 when the reader reads the true word, else 0 (an unanswered line, a refused or unreadable
answer: 0). R = the mean over the question's weight-1 lines.
Group = the n samples of one prompt. A_line = right - the group mean on that line; A_s = R - the group mean of R; no
std scaling. A group is dropped only when R and every line are constant over its samples.
Per-token advantage (the trainer's loss weight, before the importance weight):
  A_line at weight 1 on every subword token of the occurrence the reader parsed (the last '<metric> <word>' of the
  CHANGES block giving the word the reader returned; if it cannot be located, as unanswered, counted);
  an unanswered line's A_line spread over the answer tokens at weight 1 / len(answer tokens), added;
  A_s at weight .1 on every other completion token (think, a sampled '</think>', answer, '<|im_end|>');
  0 on forced-close tokens (mask 0) and on the prompt (not in the completion).
lp_behav = vLLM's log-prob of every sampled token (0 placeholders on forced-close tokens, masked).
"""
import argparse
import collections
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.environ.get("CON1_LIB", HERE))


def offsets(tok, ids):
    """char offset of each token in tok.decode(ids) (len(ids) + 1 entries)."""
    pieces = [tok.decode([t], skip_special_tokens=False) for t in ids]
    full = tok.decode(ids, skip_special_tokens=False)
    if "".join(pieces) == full:
        out = [0]
        for p in pieces:
            out.append(out[-1] + len(p))
        return out, full
    out = [len(tok.decode(ids[:i], skip_special_tokens=False)) for i in range(len(ids) + 1)]
    return out, full


def locate(text, k, word):
    """(start, end) of the last '<k> <word>' in the CHANGES block (punctuation / markdown between allowed), or None."""
    i = text.find("CHANGES:")
    if i < 0:
        m = re.search(r"CHANGES\W{0,4}:", text)
        if not m:
            return None
        i = m.start()
    body_start = i
    best = None
    for m in re.finditer(r"(?<![\w.\-])%s(?![\w.\-])" % re.escape(k), text[body_start:]):
        j = body_start + m.end()
        n = 0
        while j < len(text) and text[j] in " \t:=*`-" and n < 12:
            j += 1
            n += 1
        if text.startswith(word, j) and (j + len(word) == len(text) or not text[j + len(word)].isalnum()):
            best = (j, j + len(word))
    return best


def main():
    ap = argparse.ArgumentParser()
    for x in ("prompts", "rollouts", "model", "out", "stats"):
        ap.add_argument("--" + x, required=True)
    a = ap.parse_args()
    import facets as F
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    Q = {}
    for l in open(a.prompts, encoding="utf-8"):
        if l.strip():
            q = json.loads(l)
            Q[q["sid"]] = q
    groups = collections.defaultdict(list)
    for l in open(a.rollouts, encoding="utf-8"):
        if l.strip():
            r = json.loads(l)
            groups[r["sid"]].append(r)
    C = collections.Counter()
    fam = collections.defaultdict(lambda: [0.0, 0])
    n_samples = n_dropped = 0
    with open(a.out, "w", encoding="utf-8") as fo:
        for sid in sorted(groups):
            q, rs = Q[sid], sorted(groups[sid], key=lambda r: r["sample"])
            lines = sorted(q["truth"])
            reads = []
            for r in rs:
                pf = F.pred_facets(r["text"], "dir", q)
                reg = pf["regime"]
                d = dict(pf.get("dir") or {}) if reg.startswith("applied") else {}
                right = {k: int(d.get(k) == q["truth"][k]) for k in lines}
                reads.append((pf, reg, d, right))
                C["samples"] += 1
                C["regime " + reg] += 1
                C["unparseable"] += reg == "unreadable"
                C["think " + r["think_end"]] += 1
                C["lines"] += len(lines)
                C["lines answered"] += sum(1 for k in lines if k in d)
                C["lines right"] += sum(right.values())
                C["completion tokens"] += len(r["think_ids"]) + len(r["close_ids"]) + len(r["answer_ids"])
            R = [sum(x[3].values()) / len(lines) for x in reads]
            mR = sum(R) / len(R)
            fam[q["variant"]][0] += sum(R)
            fam[q["variant"]][1] += len(R)
            mline = {k: sum(x[3][k] for x in reads) / len(reads) for k in lines}
            mixed = sum(1 for k in lines if 0 < mline[k] < 1)
            C["line groups"] += len(lines)
            C["line groups mixed"] += mixed
            C["prompts"] += 1
            if max(R) - min(R) <= 1e-12 and mixed == 0:
                n_dropped += 1
                continue
            for r, (pf, reg, d, right), Rs in zip(rs, reads, R):
                As = Rs - mR
                think, close, ans = r["think_ids"], r["close_ids"], r["answer_ids"]
                comp = think + close + ans
                adv = [0.1 * As] * len(think) + [0.0] * len(close) + [0.1 * As] * len(ans)
                mask = [1.0] * len(think) + [0.0] * len(close) + [1.0] * len(ans)
                lpb = list(r["think_lp"]) + [0.0] * len(close) + list(r["answer_lp"])
                base = len(think) + len(close)
                body = ans[:-1] if ans and ans[-1] == tok.convert_tokens_to_ids("<|im_end|>") else ans
                offs, full = offsets(tok, body)
                if full != r["text"]:
                    C["answer text differs from its ids' decode"] += 1
                spread = 0.0
                for k in lines:
                    Al = right[k] - mline[k]
                    span = locate(full, k, d[k]) if k in d else None
                    if k in d and span is None:
                        C["answered line not located (spread)"] += 1
                    if span is None:
                        spread += Al
                        continue
                    hit = [i for i in range(len(body)) if offs[i] < span[1] and span[0] < offs[i + 1]]
                    if not hit:
                        spread += Al
                        C["located line without tokens (spread)"] += 1
                        continue
                    for i in hit:
                        adv[base + i] = Al
                    C["line occurrences weighted"] += 1
                if spread and ans:
                    for i in range(len(ans)):
                        adv[base + i] += spread / len(ans)
                fo.write(json.dumps({"key": "%s|%d" % (sid, r["sample"]), "variant": q["variant"],
                                     "prompt_ids": r["prompt_ids"], "completion_ids": comp, "mask": mask,
                                     "adv_tok": [round(x, 6) for x in adv], "lp_behav": [round(x, 6) for x in lpb],
                                     "advantage": As, "R": Rs}) + "\n")
                n_samples += 1
    n = max(1, C["samples"])
    st = {"samples": C["samples"], "prompts": C["prompts"], "mean_R": C["lines right"] / max(1, C["lines"]),
          "mean_R_by_sample": sum(v[0] for v in fam.values()) / max(1, sum(v[1] for v in fam.values())),
          "mixed_group_share": C["line groups mixed"] / max(1, C["line groups"]),
          "unparseable_share": C["unparseable"] / n, "think_closed_share": C["think closed"] / n,
          "answered_line_share": C["lines answered"] / max(1, C["lines"]), "completion_tokens": C["completion tokens"],
          "groups_dropped": n_dropped, "train_samples": n_samples,
          "mean_R_by_family": {f: v[0] / max(1, v[1]) for f, v in sorted(fam.items())}, "counts": dict(C)}
    json.dump(st, open(a.stats, "w"), indent=1)
    print("SCORE mean R %.3f | mixed %.3f | unparseable %.3f | think closed %.3f | answered lines %.3f | tokens %d | "
          "dropped groups %d | train samples %d | by family %s" % (
              st["mean_R_by_sample"], st["mixed_group_share"], st["unparseable_share"], st["think_closed_share"],
              st["answered_line_share"], st["completion_tokens"], n_dropped, n_samples,
              {f: round(v, 3) for f, v in st["mean_R_by_family"].items()}))
    print("KSHOT3_SCORE_DONE")


if __name__ == "__main__":
    main()
