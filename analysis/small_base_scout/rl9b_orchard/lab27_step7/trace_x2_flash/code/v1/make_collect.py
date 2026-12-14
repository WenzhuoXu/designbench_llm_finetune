"""fx_collect.py = the draft flash_collect_t1c.py (md5 6ae899f9, read in full 12-14) with five stated changes; the diff is printed.
  1. reasoning.effort is an argument (--effort), chosen by the cold-start rule on a first-draw pilot (dopt/pilot.py effort_report).
  2. A reply holding any reasoning block that is not open text (type != reasoning.text) carries reasoning "" (so the screen's
     E3 step drops its row); api.reasoning_withheld records it. Only reasoning the API returns openly can be a target.
  3. A reply whose reasoning or answer holds a fullwidth bar (U+FF5C, the mark of DeepSeek special-token text; 1 of the 18,532
     stored cold-start draws has one) carries reasoning "" too (api.provider_artefact): no provider artefact in a target.
  4. Once a call is refused at the cap no further state is admitted (cap_closed).
  5. Header text.
  python make_collect.py ../flash_collect_t1c.py fx_collect.py"""
import difflib
import hashlib
import sys

src_p, dst_p = sys.argv[1:3]
src = open(src_p, encoding="utf-8").read()
assert hashlib.md5(src.encode()).hexdigest().startswith("6ae899f9"), "draft md5 changed"
R = [
    ('          "usage": {"include": True}, "temperature": 1.0, "top_p": 1.0, "reasoning": {"effort": "high"}}',
     '          "usage": {"include": True}, "temperature": 1.0, "top_p": 1.0, "reasoning": {"effort": None}}   # set by --effort'),
    ('        reasoning = "".join(texts) if texts else (msg.get("reasoning") or "")\n'
     '        answer = (msg.get("content") or "").strip()\n',
     '        open_ok = all(t == "reasoning.text" for t in types)\n'
     '        reasoning = ("".join(texts) if texts else (msg.get("reasoning") or "")) if open_ok else ""\n'
     '        answer = (msg.get("content") or "").strip()\n'
     '        artefact = "\\uff5c" in reasoning or "\\uff5c" in answer      # DeepSeek special-token text (fullwidth bar)\n'
     '        if artefact:\n'
     '            reasoning = ""\n'),
    ('                        "reasoning_types": types, "reasoning_from": "reasoning_details" if texts else "message.reasoning",\n',
     '                        "reasoning_types": types, "reasoning_from": "reasoning_details" if texts else "message.reasoning",\n'
     '                        "reasoning_withheld": not open_ok, "provider_artefact": artefact,\n'),
    ('    ap.add_argument("--sids", default="")\n    a = ap.parse_args()\n',
     '    ap.add_argument("--sids", default="")\n'
     '    ap.add_argument("--effort", required=True, choices=("max", "xhigh", "high", "medium", "low"))\n'
     '    a = ap.parse_args()\n'
     '    PARAMS["reasoning"]["effort"] = a.effort\n'),
    ('                    if R.n["failed"] > 40 + R.n["done"]:\n'
     '                        money.halt = money.halt or "more failed unit attempts than finished units + 40"\n',
     '                    if R.n["failed"] > 40 + R.n["done"]:\n'
     '                        money.halt = money.halt or "more failed unit attempts than finished units + 40"\n'
     '            if R.n["cap_stopped"]:\n'
     '                cap_closed = True\n'),
    ('max_tokens 32768, reasoning.effort high, usage.include true.',
     'max_tokens 32768, reasoning.effort from --effort (the cold-start pilot rule), usage.include true.'),
    ('  reasoning   the reasoning the API returns openly: the reasoning.text blocks of message.reasoning_details in order, else\n'
     '              message.reasoning; verbatim, never truncated\n',
     '  reasoning   the reasoning the API returns openly: the reasoning.text blocks of message.reasoning_details in order, else\n'
     '              message.reasoning; verbatim, never truncated; "" when any block is not open text (api.reasoning_withheld)\n'
     '              or the reply holds DeepSeek special-token text (api.provider_artefact)\n'),
]
dst = src
for old, new in R:
    assert dst.count(old) == 1, old[:60]
    dst = dst.replace(old, new)
dst = "# fx_collect.py = flash_collect_t1c.py (draft 6ae899f9) + make_collect.py's five changes (12-14).\n" + dst
open(dst_p, "w", encoding="utf-8", newline="\n").write(dst)
print("".join(difflib.unified_diff(src.splitlines(True), dst.splitlines(True), src_p, dst_p, n=0)))
