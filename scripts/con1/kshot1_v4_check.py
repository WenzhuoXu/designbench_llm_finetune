"""kshot1 rows_v4 build check (CPU, tokenizer only). Every token of the rows is weighted as the trainer weights it
(conseq_format.encode_user_spans); each weight-1 and weight-.1 token is put back on its line, its message's move and the
stored raw values (states file: metrics0, the move's metrics_after), independently of the printed numbers.

    python kshot1_v4_check.py --rows train.jsonl [dev.jsonl ...] --states states.jsonl.gz --model MODEL_PATH

Prints per family and pooled:
  - the share of weight-1 tokens that sit on a coupled line (a metric outside facets.DIRECT) whose raw value changes by
    0.1% or more (the coordinator's check: about 100%), and where the rest sit;
  - coverage: of the (message, coupled metric) pairs changing by 0.1% or more on lines with nonzero weight, the share
    with a weight-1 token;
  - the weight-.1 tokens and the share of them on coupled lines changing by less than 0.1%;
  - the weight mass: total weight on weight-1, weight-.1 and weight-.05 tokens;
  - the direction of the weight-1 lines (raw after vs before: up / down).
"""
import argparse
import bisect
import collections
import gzip
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
import facets  # noqa: E402
from kshot1_build import SOLVE_V1, LABEL, num  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", nargs="+", required=True)
    ap.add_argument("--states", nargs="+", required=True)
    ap.add_argument("--model", required=True)
    a = ap.parse_args()
    from transformers import AutoTokenizer
    from llm_finetune.rl_dataxp.conseq_format import encode_user_spans
    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    states = {}
    for p in a.states:
        op = gzip.open if p.endswith(".gz") else open
        for l in op(p, "rt", encoding="utf-8"):
            if l.strip():
                st = json.loads(l)
                states.setdefault(st["sid"], st)
    T = collections.defaultdict(collections.Counter)
    for rp in a.rows:
        for l in open(rp, encoding="utf-8"):
            if not l.strip():
                continue
            row = json.loads(l)
            fam = row["domain"]
            C = T[fam]
            st = states[row.get("shuf_from") or row["sid"]]
            moves = {}
            for m in st["moves"]:
                if m.get("result"):
                    moves.setdefault(m["move"], m)
            content = row["messages"][1]["content"]
            msgs = row["messages"]
            text = tok.apply_chat_template(msgs[:2], tokenize=False, add_generation_prompt=False)
            base = text.find(content)
            offs = tok(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
            e = encode_user_spans(tok, msgs)
            offs = offs[len(e["prompt_ids"]):]
            starts, i = [], row["kshot1"]["results_start"]
            while True:
                j = content.find("CHECK RESULT for ", i)
                if j < 0:
                    break
                starts.append(j)
                i = j + 1
            flag = set(SOLVE_V1.get(fam, ())) | set(LABEL.get(fam, ())) | set(row["kshot1"].get("exo", ()))
            direct = facets.DIRECT.get(fam, set())
            m0 = st["metrics0"]
            hit = collections.defaultdict(lambda: collections.Counter())    # (msg, metric) -> weight counts
            for (s, _), w in zip(offs, e["mask"]):
                C["w_mass_%s" % ("1" if w >= 1 else ".1" if w >= 0.1 else ".05" if w > 0 else "0")] += w
                if w < 0.1:
                    continue
                p = s - base
                k = bisect.bisect_right(starts, p) - 1
                ls = content.rfind("\n", 0, p) + 1
                le = content.find("\n", p)
                line = content[ls:le if le >= 0 else len(content)]
                metric = line.split()[0] if line.split() else ""
                key = "w1" if w >= 1 else "w.1"
                C[key] += 1
                if k < 0 or metric not in m0:
                    C[key + " not on a metric line"] += 1
                    continue
                mv = moves.get(row["kshot1"]["moves"][k])
                ma = (mv or {}).get("metrics_after") or {}
                b, af = m0.get(metric), ma.get(metric)
                if not (num(b) and num(af)):
                    C[key + " no raw values"] += 1
                    continue
                rel = abs(af - b) / abs(b) if b else (1.0 if af != b else 0.0)
                hit[(k, metric)][key] += 1
                if metric in direct:
                    C[key + " on DIRECT"] += 1
                elif rel >= 1e-3:
                    C[key + " on coupled >=0.1%"] += 1
                    if key == "w1":
                        C["w1 line up" if af > b else "w1 line down"] += 1
                elif rel > 0:
                    C[key + " on coupled <0.1%"] += 1
                else:
                    C[key + " on unchanged"] += 1
            # coverage over (message, coupled metric) pairs changing by >= 0.1%, unflagged
            for k, mtext in enumerate(row["kshot1"]["moves"]):
                ma = (moves.get(mtext) or {}).get("metrics_after") or {}
                for metric, b in m0.items():
                    af = ma.get(metric)
                    if metric in direct or metric in flag or not (num(b) and num(af)):
                        continue
                    rel = abs(af - b) / abs(b) if b else (1.0 if af != b else 0.0)
                    if rel >= 1e-3:
                        C["pairs coupled >=0.1%"] += 1
                        C["pairs coupled >=0.1% with a w1 token"] += hit[(k, metric)]["w1"] > 0
                        C["pairs coupled >=0.1% with 2+ w1 tokens"] += hit[(k, metric)]["w1"] > 1
            C["rows"] += 1
    tot = collections.Counter()
    for f in sorted(T):
        tot.update(T[f])
    for f in sorted(T) + ["ALL"]:
        C = tot if f == "ALL" else T[f]
        w1, w01 = max(1, C["w1"]), max(1, C["w.1"])
        mass = sum(C[x] for x in ("w_mass_1", "w_mass_.1", "w_mass_.05"))
        print("%-10s rows %4d | w1 tokens %6d (%.1f/row): on coupled >=0.1%% %.4f, coupled <0.1%% %.4f, DIRECT %.4f, "
              "unchanged %.4f, no raw %.4f, off metric lines %.4f | up %.3f down %.3f" % (
                  f, C["rows"], C["w1"], C["w1"] / max(1, C["rows"]), C["w1 on coupled >=0.1%"] / w1,
                  C["w1 on coupled <0.1%"] / w1, C["w1 on DIRECT"] / w1, C["w1 on unchanged"] / w1,
                  C["w1 no raw values"] / w1, C["w1 not on a metric line"] / w1,
                  C["w1 line up"] / w1, C["w1 line down"] / w1))
        print("%-10s   coverage: %d / %d coupled >=0.1%% (message, metric) pairs have a w1 token (%.4f; 2+ tokens %d)"
              " | w.1 tokens %d: on coupled <0.1%% %.4f, coupled >=0.1%% %.4f | weight mass: 1 %.3f, .1 %.3f, .05 %.3f" % (
                  "", C["pairs coupled >=0.1% with a w1 token"], C["pairs coupled >=0.1%"],
                  C["pairs coupled >=0.1% with a w1 token"] / max(1, C["pairs coupled >=0.1%"]),
                  C["pairs coupled >=0.1% with 2+ w1 tokens"], C["w.1"], C["w.1 on coupled <0.1%"] / w01,
                  C["w.1 on coupled >=0.1%"] / w01, C["w_mass_1"] / max(1e-9, mass), C["w_mass_.1"] / max(1e-9, mass),
                  C["w_mass_.05"] / max(1e-9, mass)))
    print("KSHOT1_V4_CHECK_DONE")


if __name__ == "__main__":
    main()
