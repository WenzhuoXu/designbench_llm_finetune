"""Qwen4 measurement prep: the reference tokenizer (trust_remote_code, tiktoken) in the harness env vs the Jinja
compat tokenizer, on the harness's own prompts (context messages logged in the base-27B heldout episodes).
usage: PYTHONPATH=/storage/wxu/qwen4/pylib:<harness> python test_tok.py <snapshot> <max prompts> <episode dirs...>"""
import glob, json, sys, time
from transformers import AutoTokenizer
from dopt.context import render_ids, TEMPLATE_KWARGS

snap, nmax, dirs = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
ref = AutoTokenizer.from_pretrained(snap, trust_remote_code=True)
cpt = AutoTokenizer.from_pretrained(snap + "/tokenizer-compat")
print("ref class", type(ref).__name__, "| compat class", type(cpt).__name__, "| TEMPLATE_KWARGS", TEMPLATE_KWARGS)
for t in ("<think>", "</think>", "<|im_end|>", "<|im_start|>", "<|endoftext|>"):
    print(f"{t!r}: ref id {ref.convert_tokens_to_ids(t)} compat id {cpt.convert_tokens_to_ids(t)}")
for s in ("</think>", "\n</think>\n\n"):
    print(f"encode({s!r}): ref {ref.encode(s, add_special_tokens=False)} compat {cpt.encode(s, add_special_tokens=False)}")
msgs_all = []
for d in dirs:
    for p in sorted(glob.glob(d + "/**/*.jsonl", recursive=True)):
        for line in open(p):
            try:
                r = json.loads(line)
            except Exception:
                continue
            m = (r.get("context") or {}).get("messages") if isinstance(r, dict) else None
            if m:
                msgs_all.append((p.split("/")[-2] + "/" + p.split("/")[-1], m))
step = max(1, len(msgs_all) // nmax)
sample = msgs_all[::step][:nmax]
print(f"{len(msgs_all)} logged prompts, testing {len(sample)}", flush=True)
same = diff = 0; lens = []; t0 = time.time()
for i, (src, m) in enumerate(sample):
    a = render_ids(ref, m); b = render_ids(cpt, m); lens.append(len(a))
    if i == 0:
        print("roles:", [x["role"] for x in m])
        print("ref head:", repr(ref.decode(a[:24])))
        print("ref tail:", repr(ref.decode(a[-12:])), a[-4:])
    if a == b:
        same += 1
    else:
        diff += 1
        k = next((j for j in range(min(len(a), len(b))) if a[j] != b[j]), min(len(a), len(b)))
        if diff <= 5:
            print(f"DIFF {src}: len ref {len(a)} compat {len(b)} first at {k}: ref {a[k:k+6]} {ref.decode(a[max(0,k-8):k+6])!r} | compat {b[k:k+6]} {cpt.decode(b[max(0,k-8):k+6])!r}")
print(f"identical {same}, different {diff}; prompt tokens min {min(lens)} median {sorted(lens)[len(lens)//2]} max {max(lens)}; {time.time()-t0:.0f} s")
