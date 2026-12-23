"""gpk1 text measures (STAGE14_GEMINI.md gate amendment 4), one definition for the quartiles of fcr1g17's own unguided
replies (quartiles_gpk1.py) and for the bridge filter (build_bridges.py).
  tok      think tokens (9B tokenizer, no special tokens)
  rep      repeated quantities: left-hand sides of '=' lines (not '=='), last 60 chars lower-cased, counted again
           (sgo1_cause/cause_text.py, unchanged)
  bullets  lines opening with '-', '*' or 'N.' (cbd1_cause.py FORM['bullets'], unchanged)
  fc_share share of think tokens inside a forecast sentence (dopt_rl.sgo_forecast.forecast_char_spans of impl_sgo1L)
  moves    distinct domain action calls written in the text, VERB(args) with an upper-case verb (cause_text.py, unchanged)
"""
from __future__ import annotations

import re
import sys

sys.path.insert(0, "/project/community/wxu2/dopt_b1_9b/impl_sgo1L")
from dopt_rl.sgo_forecast import forecast_char_spans  # noqa: E402

CALL = re.compile(r"\b([A-Z][A-Z0-9_]{2,})\(([^()\n]{0,160})\)")
BULLET = re.compile(r"^\s*([-*]|\d+\.)\s", re.M)
KEYS = ("tok", "rep", "bullets", "fc_share", "moves")


def fam_of(pid: str) -> str:
    return "T1pub" if pid.startswith("T1pub") else ("T4" if pid.startswith("T4") else pid.split("_")[0])


def measures(tok, fam: str, text: str) -> dict:
    eq = [l for l in text.split("\n") if "=" in l and "==" not in l]
    lhs = [re.sub(r"\s+", " ", l.split("=")[0]).strip().lower()[-60:] for l in eq]
    seen, rep = set(), 0
    for x in lhs:
        if len(x) >= 2:
            rep += x in seen
            seen.add(x)
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    offs = enc["offset_mapping"]
    spans = forecast_char_spans(fam, text)
    inf = 0
    if spans:
        j = 0
        for a, b in offs:
            while j < len(spans) and spans[j][1] <= a:
                j += 1
            if j < len(spans) and spans[j][0] < b and a < spans[j][1]:
                inf += 1
    n = len(offs)
    calls = {re.sub(r"\s+", "", v + "(" + a + ")") for v, a in CALL.findall(text)}
    return {"tok": n, "rep": rep, "bullets": len(BULLET.findall(text)), "fc_share": inf / n if n else 0.0,
            "moves": len(calls)}
