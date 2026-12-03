"""Render a harness-shaped prompt with each tokenizer (render_ids, preserve_thinking False, template default)."""
import json, os, sys
sys.path.insert(0, "/trace/scratch/biosimmlab/wxu2/dopt/repo_scout")
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer
from dopt.context import CLOSE_TEXT, render_ids

msgs = [{"role": "system", "content": "SYS"}, {"role": "user", "content": "U0"},
        {"role": "assistant", "content": "R1\nACTION: X(1)\nPARENT: #0"},
        {"role": "user", "content": "U1"}]
msgs_rc = [dict(m) for m in msgs]
msgs_rc[2]["reasoning_content"] = "PAST THINKING"
out = {}
for repo in sys.argv[1:]:
    p = repo if os.path.isdir(repo) else snapshot_download(repo, local_files_only=True)
    tok = AutoTokenizer.from_pretrained(p)
    ids = render_ids(tok, msgs)
    txt = tok.decode(ids)
    ids_rc = render_ids(tok, msgs_rc)
    r = {
        "tail": txt[-160:],
        "pre_opens_think": txt.rstrip().endswith("<think>"),
        "past_reasoning_rendered_if_given": "PAST THINKING" in tok.decode(ids_rc),
        "think_end_id": tok.convert_tokens_to_ids("</think>"),
        "think_start_id": tok.convert_tokens_to_ids("<think>"),
        "im_end_id": tok.convert_tokens_to_ids("<|im_end|>"),
        "close_ids": tok.encode(CLOSE_TEXT, add_special_tokens=False),
        "eos": tok.eos_token, "vocab": len(tok),
    }
    out[repo] = r
for k in ("Qwen/Qwen3.8-27B",):
    pass
print(json.dumps(out, indent=1))
