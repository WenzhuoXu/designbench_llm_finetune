import difflib, glob, json, sys
sys.path.insert(0, "/trace/scratch/biosimmlab/wxu2/dopt/repo_scout")
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer
from dopt.context import render_ids
p = sorted(glob.glob("/trace/scratch/biosimmlab/wxu2/dopt/runs/harness/v4/teacher_T2/teacher_dsv41f/*__s0.jsonl"))[0]
recs = [json.loads(l) for l in open(p)]
msgs = [r for r in recs if r.get("type") == "decision"][5]["context"]["messages"]
a = AutoTokenizer.from_pretrained("/trace/scratch/biosimmlab/wxu2/dopt/hf/Qwen3.8-27B-tok")
for repo in ("Qwen/Qwen3.5-9B", "XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B"):
    b = AutoTokenizer.from_pretrained(snapshot_download(repo, local_files_only=True))
    ta, tb = a.decode(render_ids(a, msgs)), b.decode(render_ids(b, msgs))
    print("==", repo, len(ta), len(tb))
    for l in difflib.unified_diff(ta.splitlines(), tb.splitlines(), lineterm="", n=0):
        print(l[:200])
