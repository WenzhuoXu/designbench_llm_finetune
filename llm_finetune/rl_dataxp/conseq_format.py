"""con1 consequence rows: one token layout for training (sft_rows.py) and for asking a served model (skill test).

A consequence row is a conversation [system, user, assistant, user, assistant, ...]: the state as the harness serves
it plus a question about one move, the simulator's result message as the answer, then further questions about other
moves of the same state, each answered. Every assistant turn is supervised.

Layout (Qwen chat template for the first two messages, then the trainer's own single-turn convention for each turn):
    apply_chat_template([system, user], add_generation_prompt=True)        ... ends '<|im_start|>assistant\\n<think>\\n'
    answer      reasoning.strip() + '\\n</think>\\n\\n' + content.strip() + '<|im_end|>'        (supervised)
    next user   '\\n<|im_start|>user\\n' + content + '<|im_end|>\\n<|im_start|>assistant\\n<think>\\n'   (not supervised)
    answer      ...
So every answer is generated after '<think>\\n' exactly as a single-turn reply of the policy rows is (sft_rows.
completion_text), and a model asked the j-th question gets prompt = the layout up to and including the j-th 'next
user' piece. The pieces are tokenised separately, as sft_rows tokenises prompt and completion separately.
"""
from __future__ import annotations

END = "<|im_end|>"
GLUE = "\n<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n<think>\n"


def answer_text(message: dict) -> str:
    return (message.get("reasoning_content") or "").strip() + "\n</think>\n\n" + (message.get("content") or "").strip() + END


def _span_mask(tok, m: dict):
    """Tokens of an answer and per-token loss weights: 1 on tokens overlapping m['supervise_spans'] (character ranges
    of m['content']), on the think-closing piece before the content and on the end token; m['fixed_weight'] (default
    0: masked) on every other token (the fixed wording of the answer format)."""
    fixed = float(m.get("fixed_weight") or 0.0)
    content = m.get("content") or ""
    lead = len(content) - len(content.lstrip())
    prefix = (m.get("reasoning_content") or "").strip() + "\n</think>\n\n"
    body = content.strip()
    text = prefix + body + END
    # (start, end, weight) over `text`; a token takes the largest weight of the spans it overlaps, else `fixed`.
    # prefix_weight: the reasoning + think-closing piece (1 by default; P rows: 0, the model's own reasoning).
    # zero_spans: content ranges that weigh 0 whatever else (P rows: the model's own action line).
    pw = float(m.get("prefix_weight", 1.0))
    spans = [(0, len(prefix), pw), (len(prefix) + len(body), len(text), 1.0)]
    for a, b in m["supervise_spans"]:
        a, b = max(0, a - lead), min(len(body), b - lead)
        if b > a:
            spans.append((len(prefix) + a, len(prefix) + b, 1.0))
    zeros = []
    for a, b in m.get("zero_spans") or []:
        a, b = max(0, a - lead), min(len(body), b - lead)
        if b > a:
            zeros.append((len(prefix) + a, len(prefix) + b))
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, offs = list(enc["input_ids"]), enc["offset_mapping"]
    mask = []
    for s, e in offs:
        if any(s < b and a < e for a, b in zeros):
            mask.append(0.0)
            continue
        ws = [w for a, b, w in spans if s < b and a < e]
        mask.append(max(ws) if ws else fixed)
    return ids, mask


def _head_ids(tok, messages):
    ids = tok.apply_chat_template(messages[:2], tokenize=True, add_generation_prompt=True)
    ids = list(ids if isinstance(ids, list) else ids["input_ids"])
    if not tok.decode(ids[-4:]).endswith("<think>\n"):
        raise ValueError("the served prompt does not end with '<think>\\n': %r" % tok.decode(ids[-8:]))
    return ids


def check_roles(messages) -> None:
    roles = [m.get("role") for m in messages]
    if len(roles) < 2 or roles[0] != "system" or roles[1] != "user":
        raise ValueError("a consequence row starts with system, user: %s" % roles[:3])
    for k, r in enumerate(roles[2:]):
        if r != ("assistant" if k % 2 == 0 else "user"):
            raise ValueError("a consequence row alternates assistant / user after the first user turn: %s" % roles)


def encode(tok, messages: list) -> dict:
    """prompt_ids (system + first user + generation prompt), completion_ids (every later piece) and mask (1 on the
    tokens of assistant answers). A conversation that ends with a user turn ends with its '<think>\\n' piece (a
    prompt for the next answer)."""
    check_roles(messages)
    ids = _head_ids(tok, messages)
    comp, mask = [], []
    for m in messages[2:]:
        if m["role"] == "assistant" and m.get("supervise_spans") is not None:
            t, mk = _span_mask(tok, m)
            mask += mk
        elif m["role"] == "assistant":
            t = tok.encode(answer_text(m), add_special_tokens=False)
            mask += [1] * len(t)
        else:
            t = tok.encode(GLUE % m["content"], add_special_tokens=False)
            mask += [0] * len(t)
        comp += list(t)
    return {"prompt_ids": ids, "completion_ids": comp, "mask": mask}


def encode_user_spans(tok, messages: list) -> dict:
    """kshot1 rows (supervise 'user_spans', 11-30): [system, user] with no assistant turn; the loss sits on user-side
    text. messages[1]['supervise_spans'] = [(start, end, weight)] character ranges of the user content; a token that
    overlaps a weight-0 span weighs 0, any other token takes the largest weight of the spans it overlaps, 0 outside
    every span. The text is the chat template of [system, user]
    without a generation prompt (ends with the user's '<|im_end|>'), tokenised once with offsets (checked equal to the
    template's own token ids); prompt_ids = the tokens before the first token of nonzero weight, completion_ids = the
    rest, mask = their weights."""
    roles = [m.get("role") for m in messages]
    if roles != ["system", "user"]:
        raise ValueError("a user_spans row is [system, user]: %s" % roles)
    content = messages[1]["content"]
    text = tok.apply_chat_template(messages[:2], tokenize=False, add_generation_prompt=False)
    base = text.find(content)
    if base < 0 or text.find(content, base + 1) >= 0:
        raise ValueError("the user content is not found exactly once in the templated text")
    ref = tok.apply_chat_template(messages[:2], tokenize=True, add_generation_prompt=False)
    ref = list(ref if isinstance(ref, list) else ref["input_ids"])
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, offs = list(enc["input_ids"]), enc["offset_mapping"]
    if ids != ref:
        raise ValueError("tokenising the templated text does not give the template's token ids")
    spans = [(base + a, base + b, float(w)) for a, b, w in messages[1]["supervise_spans"] if b > a and w > 0]
    zeros = [(base + a, base + b) for a, b, w in messages[1]["supervise_spans"] if b > a and w <= 0]
    w = []
    for s, e in offs:
        if any(s < b and a < e for a, b in zeros):      # a weight-0 span (move strings, flagged lines) wins
            w.append(0.0)
            continue
        ws = [x for a, b, x in spans if s < b and a < e]
        w.append(max(ws) if ws else 0.0)
    first = next((i for i, x in enumerate(w) if x > 0), None)
    if first is None:
        raise ValueError("a user_spans row without a weighted token")
    return {"prompt_ids": ids[:first], "completion_ids": ids[first:], "mask": w[first:]}


NOTHINK_TAIL = "<think>\n\n</think>\n\n"


def encode_answer_nothink(tok, messages: list) -> dict:
    """kshot2 P rows (12-01): [system, user, assistant] rendered with enable_thinking=False, i.e. the generation prompt
    ends '<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n' (and the system turn carries no reasoning-effort line);
    completion = the assistant content + '<|im_end|>'. messages[2]['supervise_spans'] = [(start, end, weight)]
    character ranges of the content; a token overlapping a weight-0 span weighs 0, any other token the largest weight
    of the spans it overlaps, else messages[2]['fixed_weight'] (the wording, '<|im_end|>' included)."""
    roles = [m.get("role") for m in messages]
    if roles != ["system", "user", "assistant"]:
        raise ValueError("an answer_nothink row is [system, user, assistant]: %s" % roles)
    ids = tok.apply_chat_template(messages[:2], tokenize=True, add_generation_prompt=True, enable_thinking=False)
    ids = list(ids if isinstance(ids, list) else ids["input_ids"])
    if not tok.decode(ids[-8:]).endswith(NOTHINK_TAIL):
        raise ValueError("the no-think prompt does not end with the empty think block: %r" % tok.decode(ids[-8:]))
    m = messages[2]
    content = m["content"]
    fixed = float(m.get("fixed_weight") or 0.0)
    text = content + END
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    comp, offs = list(enc["input_ids"]), enc["offset_mapping"]
    spans = [(a, b, float(w)) for a, b, w in m["supervise_spans"] if b > a and w > 0]
    zeros = [(a, b) for a, b, w in m["supervise_spans"] if b > a and w <= 0]
    mask = []
    for s, e in offs:
        if any(s < b and a < e for a, b in zeros):
            mask.append(0.0)
            continue
        ws = [x for a, b, x in spans if s < b and a < e]
        mask.append(max(ws) if ws else fixed)
    if tok.decode(comp[-1:]) != END:
        raise ValueError("the answer does not end with '%s'" % END)
    return {"prompt_ids": ids, "completion_ids": comp, "mask": mask}


def prompt_ids(tok, messages: list) -> list:
    """Token ids that ask for the next answer: messages must end with a user turn."""
    if messages[-1]["role"] != "user":
        raise ValueError("a prompt ends with a user turn")
    e = encode(tok, messages)
    return e["prompt_ids"] + e["completion_ids"]
