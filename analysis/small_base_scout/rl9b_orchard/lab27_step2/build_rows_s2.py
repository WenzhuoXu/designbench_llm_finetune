"""lab27 step 2 rows (coordinator 12-11 23:10; recipe lab27_step2_recipe_20261211.md, sections 1-2). CPU only.

27B rows: every row of <score>/rows_g27_win.jsonl (one row per 27B reply of a winning continuation, already in the cs3
rounds' row format: dopt/rows.py fields, prompt = build_messages(ep at decision t, k_used) rendered with the 9B tokenizer
under {"preserve_thinking": false}, completion = reasoning.strip() + "\\n</think>\\n\\n" + shown.strip() + "<|im_end|>",
supervise token_ids, mask 1.0), then, in this order:
  E1 outcome kind not in {solve, divergence, archive}  (cs3 row eligibility, dopt/episode.py _record: refused, malformed,
     unfinished, revisit, stop dropped)
  E2 forced_close true                                  (dopt/rows.py: natural closes only)
  E3 empty reasoning or empty shown answer
  E4 prompt + completion > 65,536 tokens                (cs3 rounds' length rule)
  E5 duplicate (same prompt_ids and completion_ids)     (first in file order kept)
Mix-in: rows_r3.jsonl lines (cs3's own round rows, bytes unchanged) of family T1 and T2 (both phases) and the repair-phase
rows of T3 and T4. No cap (format v2 #9; round 3 quota 100000; no wall budget stated for this step).

  $DOPT_PY build_rows_s2.py --score DIR[,DIR2] --rows-r3 rows_r3.jsonl --out OUTDIR
Writes OUTDIR/rows_s2.jsonl (27B rows, then mix-in rows; the trainer shuffles), rows_s2_g27.jsonl, report.json,
report.md, heads.md.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os

KEEP_KINDS = ("solve", "divergence", "archive")
MAX_TOK = 65536
FAMS = ("T3", "T4")
BINS = ("6-10", "11-20", "21-30", "31-39")


def cbin(x):
    x = int(x)
    return "6-10" if x <= 10 else "11-20" if x <= 20 else "21-30" if x <= 30 else "31-39"


def q(xs, p):
    if not xs:
        return None
    s = sorted(xs)
    return s[min(len(s) - 1, int(round(p * (len(s) - 1))))]


def lstats(pl, cl):
    tot = [a + b for a, b in zip(pl, cl)]
    return {"rows": len(pl), "prompt_p50": q(pl, .5), "prompt_p90": q(pl, .9), "prompt_max": max(pl, default=None),
            "completion_p50": q(cl, .5), "completion_p90": q(cl, .9), "completion_max": max(cl, default=None),
            "total_p50": q(tot, .5), "total_max": max(tot, default=None), "tokens": sum(tot),
            "supervised_tokens": sum(cl)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--score", required=True)
    ap.add_argument("--rows-r3", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tokenizer", default=None, help="9B tokenizer dir: checks that every prompt ends with '<think>\\n'")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    tok = None
    if a.tokenizer:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.tokenizer)
    steps = ["start", "E1_kind", "E2_forced_close", "E3_empty", "E4_over_65536", "E5_duplicate"]
    cnt = {s: collections.Counter() for s in steps}
    drop_kinds = collections.Counter()
    seen = set()
    heads = []
    g_pl, g_cl = collections.defaultdict(list), collections.defaultdict(list)
    n_think_end_bad = 0
    out_g = open(os.path.join(a.out, "rows_s2_g27.jsonl"), "w", encoding="utf-8", newline="\n")
    for sd in [x for x in a.score.split(",") if x]:
        with open(os.path.join(sd, "rows_g27_win.jsonl"), encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                fam = r["family_id"]
                b = cbin(r["remaining0"])
                key = (fam, b)
                cnt["start"][key] += 1
                if r.get("kind") not in KEEP_KINDS:
                    drop_kinds[(fam, str(r.get("kind")))] += 1
                    continue
                cnt["E1_kind"][key] += 1
                if r.get("forced_close"):
                    continue
                cnt["E2_forced_close"][key] += 1
                asst = r["messages"][-1]
                if asst.get("role") != "assistant" or not (asst.get("reasoning_content") or "").strip() \
                        or not (asst.get("content") or "").strip():
                    continue
                cnt["E3_empty"][key] += 1
                pl, cl = len(r["prompt_ids"]), len(r["completion_ids"])
                if pl + cl > MAX_TOK:
                    continue
                cnt["E4_over_65536"][key] += 1
                h = hashlib.sha1((json.dumps(r["prompt_ids"]) + "|" + json.dumps(r["completion_ids"])).encode()).hexdigest()
                if h in seen:
                    continue
                seen.add(h)
                cnt["E5_duplicate"][key] += 1
                if len(r["mask"]) != cl or not cl:
                    raise SystemExit("row %s j %s: mask/completion length mismatch" % (r.get("sid"), r.get("j")))
                if tok is not None and not tok.decode(r["prompt_ids"][-4:]).endswith("<think>\n"):
                    n_think_end_bad += 1
                    raise SystemExit("row %s j %s: prompt does not end with '<think>\\n'" % (r.get("sid"), r.get("j")))
                r.pop("printout", None)
                d = r.pop("domain", fam)
                r["source"] = "lab27_g27_win"
                r["domain"] = d                                  # last key: sft_rows.RowFile reads the last "domain"
                out_g.write(json.dumps(r) + "\n")
                g_pl[fam].append(pl)
                g_cl[fam].append(cl)
                if len(heads) < 2:
                    msgs = r["messages"]
                    users = [m for m in msgs if m["role"] == "user"]
                    heads.append({"sid": r["sid"], "sample": r["sample"], "j": r["j"], "family": fam,
                                  "remaining0": r["remaining0"], "kind": r["kind"], "prompt_tokens": pl,
                                  "completion_tokens": cl,
                                  "system_head": msgs[0]["content"][:400],
                                  "last_user_tail": users[-1]["content"][-500:] if users else None,
                                  "reasoning_head": asst["reasoning_content"][:500],
                                  "content": asst["content"][:600]})
    out_g.close()
    # mix-in from rows_r3 (bytes unchanged)
    mix_cnt = collections.Counter()
    m_pl, m_cl = collections.defaultdict(list), collections.defaultdict(list)
    mix_path = os.path.join(a.out, "rows_s2_mix.jsonl")
    with open(a.rows_r3, "rb") as f, open(mix_path, "wb") as fo:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            fam = r.get("family_id") or r.get("domain")
            ph = r.get("phase")
            mix_cnt[("supply", fam, ph)] += 1
            if fam in ("T1", "T2") or (fam in ("T3", "T4") and ph == "repair"):
                fo.write(line if line.endswith(b"\n") else line + b"\n")
                mix_cnt[("kept", fam, ph)] += 1
                m_pl[fam].append(len(r["prompt_ids"]))
                m_cl[fam].append(len(r["completion_ids"]))
    # combined file: 27B rows then mix-in rows
    with open(os.path.join(a.out, "rows_s2.jsonl"), "wb") as fo:
        for p in ("rows_s2_g27.jsonl", "rows_s2_mix.jsonl"):
            with open(os.path.join(a.out, p), "rb") as f:
                for chunk in iter(lambda: f.read(1 << 24), b""):
                    fo.write(chunk)
    rep = {"exclusions": {s: {"%s|%s" % k: v for k, v in sorted(cnt[s].items())} for s in steps},
           "dropped_kinds": {"%s|%s" % k: v for k, v in sorted(drop_kinds.items())},
           "g27_lengths": {f: lstats(g_pl[f], g_cl[f]) for f in sorted(g_pl)},
           "mix": {"%s|%s|%s" % k: v for k, v in sorted(mix_cnt.items())},
           "mix_lengths": {f: lstats(m_pl[f], m_cl[f]) for f in sorted(m_pl)},
           "prompt_not_ending_think": n_think_end_bad if tok is not None else "not checked"}
    allp = [x for f in g_pl for x in g_pl[f]] + [x for f in m_pl for x in m_pl[f]]
    allc = [x for f in g_cl for x in g_cl[f]] + [x for f in m_cl for x in m_cl[f]]
    rep["all_lengths"] = lstats(allp, allc)
    json.dump(rep, open(os.path.join(a.out, "report.json"), "w"), indent=1)
    # markdown
    L = ["# lab27 step 2 rows: dry-run report", "", "## 27B rows after each exclusion (family x calls left)", "",
         "| step | " + " | ".join("%s %s" % (f, b) for f in FAMS for b in BINS) + " | T3 | T4 | all |",
         "|---|" + "---|" * (len(FAMS) * len(BINS) + 3)]
    for s in steps:
        c = cnt[s]
        row = [str(c[(f, b)]) for f in FAMS for b in BINS]
        tf = [sum(c[(f, b)] for b in BINS) for f in FAMS]
        L.append("| %s | %s | %d | %d | %d |" % (s, " | ".join(row), tf[0], tf[1], sum(tf)))
    L += ["", "Dropped by E1 (family|kind): " + ", ".join("%s|%s %d" % (k[0], k[1], v) for k, v in sorted(drop_kinds.items())),
          "", "## Mix-in from rows_r3", "", "| family | phase | supply | kept |", "|---|---|---|---|"]
    for f in ("T1", "T2", "T3", "T4"):
        for ph in ("repair", "improve"):
            L.append("| %s | %s | %d | %d |" % (f, ph, mix_cnt[("supply", f, ph)], mix_cnt[("kept", f, ph)]))
    L += ["", "## Lengths (tokens)", "", "| part | family | rows | prompt p50 / p90 / max | completion p50 / p90 / max | "
          "total p50 / max | tokens | supervised tokens |", "|---|---|---|---|---|---|---|---|"]
    for part, d in (("27B", rep["g27_lengths"]), ("mix", rep["mix_lengths"])):
        for f, s in d.items():
            L.append("| %s | %s | %d | %s / %s / %s | %s / %s / %s | %s / %s | %.1f M | %.1f M |" % (
                part, f, s["rows"], s["prompt_p50"], s["prompt_p90"], s["prompt_max"], s["completion_p50"],
                s["completion_p90"], s["completion_max"], s["total_p50"], s["total_max"], s["tokens"] / 1e6,
                s["supervised_tokens"] / 1e6))
    s = rep["all_lengths"]
    L.append("| all | | %d | | | | %.1f M | %.1f M |" % (s["rows"], s["tokens"] / 1e6, s["supervised_tokens"] / 1e6))
    L += ["", "Prompts not ending with '<think>\\n': %s" % rep["prompt_not_ending_think"]]
    open(os.path.join(a.out, "report.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    H = ["# First two rows of rows_s2.jsonl (27B rows lead the file)", ""]
    for h in heads:
        H += ["## %s sample %s decision %s (%s, %s calls left, %s; prompt %d tok, completion %d tok)" % (
            h["sid"], h["sample"], h["j"], h["family"], h["remaining0"], h["kind"], h["prompt_tokens"],
            h["completion_tokens"]), "", "System head:", "```", h["system_head"], "```", "Last user turn, tail:", "```",
            h["last_user_tail"] or "", "```", "Target, reasoning head:", "```", h["reasoning_head"], "```",
            "Target, answer:", "```", h["content"], "```", ""]
    open(os.path.join(a.out, "heads.md"), "w", encoding="utf-8").write("\n".join(H) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
