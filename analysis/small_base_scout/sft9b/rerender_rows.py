"""Re-render the v4 cold-start rows for another student tokenizer (small-model line, coordinator 12-03 23:35).

SRC = rows_v4.jsonl: `dopt.cli rows` on the 200 DeepSeek-V4.1-Flash teacher train episodes
(runs/harness/v4/teacher_T{1..4}/teacher_dsv41f), strata balance, quota 750 per family, repair first,
rendered with Qwen3.8-27B (sha1 13fe596b..., trace runs/harness/v4/rows, Drive copy). rows.py selects on
solver quantities only, so the selection does not depend on the tokenizer; this script redoes the
tokenizer-dependent part of rows.episode_rows exactly:
  prompt_ids     = dopt.context.render_ids(tok, messages[:-1])   (template default, preserve_thinking False:
                   the render the harness uses when it measures this model)
  completion_ids = tok.encode(reasoning + '\\n</think>\\n\\n' + content + '<|im_end|>')
  mask           = 1.0 per completion token
and drops rows whose prompt + completion exceeds --max-tokens (one GPU: 65,536).

usage: python rerender_rows.py SRC TOKENIZER_DIR OUT --tokenizer-id ID [--max-tokens 65536]
writes OUT, OUT.report.json and OUT.report.md
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict

from transformers import AutoTokenizer

from dopt.context import TEMPLATE_KWARGS, render_ids

END = "<|im_end|>"


def q(xs, p):
    if not xs:
        return None
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(p * (len(xs) - 1))))]


def stats(pl, cl):
    tl = [a + b for a, b in zip(pl, cl)]
    return {"n": len(pl),
            "prompt": {"p10": q(pl, .1), "p50": q(pl, .5), "p90": q(pl, .9), "max": max(pl, default=None)},
            "target": {"p10": q(cl, .1), "p50": q(cl, .5), "p90": q(cl, .9), "max": max(cl, default=None)},
            "total": {"p50": q(tl, .5), "p90": q(tl, .9), "max": max(tl, default=None)},
            "target_tokens": sum(cl), "all_tokens": sum(tl)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("tokenizer")
    ap.add_argument("out")
    ap.add_argument("--tokenizer-id", required=True)
    ap.add_argument("--max-tokens", type=int, default=65536)
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    think_open = tok.encode("<think>\n", add_special_tokens=False)
    kept = defaultdict(lambda: [[], []])
    src_len = defaultdict(lambda: [[], []])
    phase = defaultdict(Counter)
    dropped = Counter()
    same_completion = Counter()
    n = 0
    with open(a.out, "w") as f:
        for line in open(a.src, encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            n += 1
            fam = r["domain"]
            msgs, last = r["messages"][:-1], r["messages"][-1]
            if last.get("role") != "assistant":
                raise SystemExit(f"row {n}: last message is not the assistant turn")
            p = render_ids(tok, msgs)
            if p[-len(think_open):] != think_open:
                raise SystemExit(f"row {n}: the rendered prompt does not end with '<think>\\n': {tok.decode(p[-8:])!r}")
            c = tok.encode((last.get("reasoning_content") or "").strip() + "\n</think>\n\n"
                           + (last.get("content") or "").strip() + END, add_special_tokens=False)
            same_completion[fam] += c == r["completion_ids"]
            src_len[fam][0].append(len(r["prompt_ids"]))
            src_len[fam][1].append(len(r["completion_ids"]))
            if len(p) + len(c) > a.max_tokens:
                dropped[fam] += 1
                continue
            r["prompt_ids"], r["completion_ids"], r["mask"] = p, c, [1.0] * len(c)
            r["chat_template_kwargs"] = dict(TEMPLATE_KWARGS)
            r["student_tokenizer"] = a.tokenizer_id
            kept[fam][0].append(len(p))
            kept[fam][1].append(len(c))
            phase[fam][r.get("phase")] += 1
            f.write(json.dumps(r) + "\n")
    fams = sorted(set(kept) | set(dropped))
    rep = {"src": a.src, "tokenizer": a.tokenizer_id, "max_tokens": a.max_tokens, "rows_in": n,
           "rows_out": sum(len(kept[x][0]) for x in fams), "render_kwargs": dict(TEMPLATE_KWARGS),
           "families": {x: {"rows": len(kept[x][0]), "dropped_over_max": dropped[x], "phase": dict(phase[x]),
                            "completion_ids_same_as_src": same_completion[x], **stats(*kept[x]),
                            "src_27b": stats(*src_len[x])} for x in fams}}
    rep["all"] = stats(sum((kept[x][0] for x in fams), []), sum((kept[x][1] for x in fams), []))
    json.dump(rep, open(a.out + ".report.json", "w"), indent=1)
    L = [f"# Cold-start rows for {a.tokenizer_id} (re-rendered from rows_v4, drop > {a.max_tokens} tokens)", "",
         "| family | rows | repair / improve | dropped > max | prompt p10 / p50 / p90 / max | target p10 / p50 / p90 / max | longest row | target tokens |",
         "|---|---|---|---|---|---|---|---|"]
    for x in fams + ["all"]:
        s = rep["all"] if x == "all" else rep["families"][x]
        ph = "" if x == "all" else f"{s['phase'].get('repair', 0)} / {s['phase'].get('improve', 0)}"
        dr = sum(dropped.values()) if x == "all" else s["dropped_over_max"]
        L.append(f"| {x} | {s['n']} | {ph} | {dr} | {s['prompt']['p10']} / {s['prompt']['p50']} / {s['prompt']['p90']} / "
                 f"{s['prompt']['max']} | {s['target']['p10']} / {s['target']['p50']} / {s['target']['p90']} / "
                 f"{s['target']['max']} | {s['total']['max']} | {s['target_tokens']} |")
    L.append("")
    L.append("completion ids identical to the 27B rows: " + ", ".join(
        f"{x} {rep['families'][x]['completion_ids_same_as_src']}/{rep['families'][x]['rows'] + rep['families'][x]['dropped_over_max']}"
        for x in fams))
    open(a.out + ".report.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
