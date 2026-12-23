"""gpk1 leak rules (pure re; shared by bridge_gen4.py and bridge_select4.py): no mention of a hint or of a given move, applied
to the thinking and to the rationale. LEAK (first build), LEAK2 (bridge_select2), LEAK3 (wording of the 08:10 hint), LEAK4 (two
further wordings found in kept v3 replies), LEAK5 (wording added by the final hint: a quoted factor range, a shift direction).
"""
import re

LEAK = re.compile(r"given action|target action|\bhint\b|instructed|\bspecified\b|verified move|as requested|I commit to|"
                  r"training note|the note|already decided|decided call|told to|was asked", re.I)
LEAK2 = re.compile(
    r"\b(suggest|propos|plann|given|decid|pre-?decid|provid|prescrib|recommend|intend|target)\w*\s+(next\s+)?"
    r"(action|call|move|step|bundle)\b"
    r"|\b(action|call|move)\s+(is|was)?\s*(already\s+)?(suggested|proposed|given|decided|provided|planned)\b"
    r"|\b(call|action|move)\s+suggested\b|pre-?decided|already provided|predetermined"
    r"|go with (the|this) (suggested|proposed|given|planned|decided)", re.I)
LEAK3 = re.compile(r"worth looking|\bhint|pointer|\bpointed (me|us|to)\b|\bsuggestion|\bsuggested\b|\brecommend|"
                   r"\bthe (prompt|user|message|instruction|guidance) (says|said|suggests|mentions|asks|wants|points)|"
                   r"as (indicated|mentioned|noted|suggested) (above|earlier|in the (prompt|message))|guidance|\btold\b|"
                   r"\binstruct", re.I)
LEAK4 = re.compile(r"looking at:? ?[A-Z][A-Z_]+ on\b|\b[Tt]he user( now| also)? suggests")
LEAK5 = re.compile(r"factor of \d[\d.]* to \d[\d.]*|toward (larger|smaller) [xy]\b", re.I)


def leak(text: str) -> bool:
    return any(rx.search(text or "") for rx in (LEAK, LEAK2, LEAK3, LEAK4, LEAK5))


# chain build (12-23): wording added by the chain hint (cell quarters and their legend)
LEAK6 = re.compile(r"\b[NS][EW] quarter\b|\bquarters? of (a |the )?cell\b|within the \w+ quarter", re.I)


def leak_chain(text: str) -> bool:
    return leak(text) or LEAK6.search(text or "") is not None
