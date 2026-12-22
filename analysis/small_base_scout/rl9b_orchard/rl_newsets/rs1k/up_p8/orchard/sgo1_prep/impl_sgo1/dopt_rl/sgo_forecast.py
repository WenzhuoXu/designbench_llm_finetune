"""sgo1: the forecast-sentence mask of STAGE13_GEMINI_v2.md 3.4 (m^fc): impl_cbd1 amendment 10's deterministic rule, copied
verbatim from cbd1_prep/s4d/cbd_common.py lines 141-183 (md5 5653894a632e51b336fea756ac52cbcf), so the trainer does not import
the cbd1 build tree. forecast_char_spans(fam, text) gives the character spans whose tokens are not scored.
"""
from __future__ import annotations

import re
from typing import List, Tuple

_PRED = re.compile(r"\b(will|would|should|expect\w*|predict\w*|estimat\w*|likely|probably|anticipat\w*|project\w*|"
                   r"becomes?|end up|result in|bring\w* (?:it|the \w+) (?:to|down to|up to)|drop\w* to|ris\w* to|"
                   r"fall\w* to|go(?:es)? (?:down|up) to)\b|≈|~", re.I)
_QTY = {
    "T3": r"(kg|mass|fos|factor of safety|stress|mpa|gpa|deflection|mm\b|displacement|buckling|yield)",
    "T4": r"(°c|degc|\bc\b|temperature|tj\b|t_j|kelvin|\bk\b|cost|thermal resistance|k/w|w/mk|hot ?spot)",
    "T1pub": r"(db|gain|mhz|ghz|khz|hz|phase margin|pm\b|°|deg|μw|uw|mw|power|v/μs|v/us|slew|fom|ugf|ugbw|bandwidth|"
             r"settling|ns\b|μs|us\b|swing|offset|cmrr|psrr|noise)",
}
_NUM = r"[-+]?\d+(?:\.\d+)?(?:e[-+]?\d+)?"


def _sentence_spans(text: str) -> List[Tuple[int, int]]:
    """(start, end) of every sentence, split as before (after . ! ? ; or a newline), surrounding whitespace excluded."""
    out, i = [], 0
    cuts = [(m.start(), m.end()) for m in re.finditer(r"(?<=[.!?;\n])\s+", text or "")] + [(len(text or ""),) * 2]
    for a, b in cuts:
        seg = text[i:a]
        if seg.strip():
            lo = i + len(seg) - len(seg.lstrip())
            out.append((lo, lo + len(seg.strip())))
        i = b
    return out


def _is_forecast(q, s: str) -> bool:
    for m in _PRED.finditer(s):
        tail = s[m.start():]
        if re.search(_NUM, tail) and q.search(tail):
            return True
    return False


def forecast_char_spans(fam: str, text: str) -> List[Tuple[int, int]]:
    """Exact character spans of the sentences that put a number on a solver output after a prediction marker."""
    q = re.compile(_QTY.get(fam, r"$^"), re.I)
    return [(a, b) for a, b in _sentence_spans(text or "") if _is_forecast(q, text[a:b])]


def forecast_spans(fam: str, text: str) -> List[str]:
    """The forecast sentences themselves, whole (amendment 10: masked, not a reason to reject)."""
    return [text[a:b] for a, b in forecast_char_spans(fam, text)]

