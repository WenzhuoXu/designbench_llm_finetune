"""Build dataxp_policy_eval_v3re.py from dataxp_policy_eval_v3ra.py (sha1 0f377d78...): one opt-in flag,
--reasoning-effort E. Without the flag the file behaves as v3ra. Every replacement must match exactly once.
(api1 S0s, 2026-11-30.)

--reasoning-effort E (low / medium / high / xhigh): the chat template's reasoning_effort variable, sent in the
chat request's chat_template_kwargs beside enable_thinking, so the server renders the prompt with it (Qwen3.8's
template adds one paragraph, e.g. "Reasoning effort is set to low. Keep your thinking brief ..."). The prompt token
ids the server returns (and the record keeps with --keep-token-ids) are the rendered ones. Continuations after a
capped think block go through /v1/completions on token ids, so they carry the same prompt. The episode's api record
gets reasoning_effort.

usage: python make_v3re.py <v3ra> <out>
"""
import hashlib
import sys

src, dst = sys.argv[1], sys.argv[2]
s = open(src, encoding="utf-8").read()
assert hashlib.sha1(open(src, "rb").read()).hexdigest() == "0f377d78e7d5d13a189fdda7d0c14caa4fa7eecf", "not the expected v3ra"


def rep(old, new):
    global s
    assert s.count(old) == 1, "%d matches for %r" % (s.count(old), old[:70])
    s = s.replace(old, new)


# 1. the request
rep('''chat_template_kwargs={"enable_thinking": not a.no_think}, return_token_ids=True)''',
    '''chat_template_kwargs=api_template_kwargs(a), return_token_ids=True)''')
rep('''def api_reply(llm, msgs, seed=None):''',
    '''def api_template_kwargs(a):
    """chat_template_kwargs of a chat request: enable_thinking, and reasoning_effort when --reasoning-effort is set (v3re)."""
    kw = {"enable_thinking": not a.no_think}
    if getattr(a, "reasoning_effort", None):
        kw["reasoning_effort"] = a.reasoning_effort
    return kw


def api_reply(llm, msgs, seed=None):''')

# 2. the record
rep('''"max_replies": maxr, "think_cap": int(getattr(a, "think_cap", 0) or 0)}''',
    '''"max_replies": maxr, "think_cap": int(getattr(a, "think_cap", 0) or 0),
                  "reasoning_effort": getattr(a, "reasoning_effort", None)}''')

# 3. the flag
rep('''    ap.add_argument("--think-cap", type=int, default=3000,''',
    '''    ap.add_argument("--reasoning-effort", default=None, choices=("low", "medium", "high", "xhigh"),
                    help="with --budget: the chat template's reasoning_effort (v3re; default: unset, the template's own)")
    ap.add_argument("--think-cap", type=int, default=3000,''')

open(dst, "w", encoding="utf-8", newline="").write(s)
print("wrote %s (sha1 %s)" % (dst, hashlib.sha1(open(dst, "rb").read()).hexdigest()))
