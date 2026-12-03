"""Re-render stored Flash request messages (the rows' prefixes) with each candidate tokenizer.
Reports per family: prompt tokens under each tokenizer, whether the ids equal the Qwen3.8-27B ids,
and the completion encoding (reasoning + close + content + end) equality."""
import glob, json, os, random, sys
sys.path.insert(0, "/trace/scratch/biosimmlab/wxu2/dopt/repo_scout")
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer
from dopt.context import render_ids

R = "/trace/scratch/biosimmlab/wxu2/dopt/runs/harness/v4"
toks = {"qwen38_27b": "/trace/scratch/biosimmlab/wxu2/dopt/hf/Qwen3.8-27B-tok",
        "qwen35_9b": snapshot_download("Qwen/Qwen3.5-9B", local_files_only=True),
        "mimo26d_9b": snapshot_download("XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B", local_files_only=True)}
T = {k: AutoTokenizer.from_pretrained(v) for k, v in toks.items()}
rng = random.Random(0)
out = {}
for F in ("T1", "T2", "T3", "T4"):
    files = sorted(glob.glob(f"{R}/teacher_{F}/teacher_dsv41f/*__s0.jsonl"))
    rows = []
    for p in rng.sample(files, 5):
        recs = [json.loads(l) for l in open(p)]
        ds = [r for r in recs if r.get("type") == "decision" and r.get("eligible")]
        for d in rng.sample(ds, min(2, len(ds))):
            dr = d["reply"]["draws"][d["executed_draw"]]
            rows.append((d["context"]["messages"], (dr.get("reasoning") or "").strip(), (d["shown"] or "").strip()))
    st = {k: {"prompt_tokens": [], "prompt_equal_27b": 0, "completion_equal_27b": 0} for k in T}
    for msgs, rea, con in rows:
        ref = render_ids(T["qwen38_27b"], msgs)
        cref = T["qwen38_27b"].encode(rea + "\n</think>\n\n" + con + "<|im_end|>", add_special_tokens=False)
        for k, tok in T.items():
            ids = render_ids(tok, msgs)
            st[k]["prompt_tokens"].append(len(ids))
            st[k]["prompt_equal_27b"] += ids == ref
            st[k]["completion_equal_27b"] += tok.encode(rea + "\n</think>\n\n" + con + "<|im_end|>", add_special_tokens=False) == cref
    for k in st:
        pt = st[k]["prompt_tokens"]
        st[k] = {"n": len(pt), "prompt_tokens_mean": round(sum(pt) / len(pt)), "prompt_tokens_max": max(pt),
                 "prompt_ids_equal_27b": st[k]["prompt_equal_27b"], "completion_ids_equal_27b": st[k]["completion_equal_27b"]}
    out[F] = st
print(json.dumps(out, indent=1))
