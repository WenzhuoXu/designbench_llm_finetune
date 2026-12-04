#!/bin/bash
# one-line status of a scout arm: time, job state, decisions done, finished episodes per family, vLLM load
S=${1:-qwen35_9b}
D=/trace/scratch/biosimmlab/wxu2/dopt/scout/runs/$S
JOB=$(squeue -u wxu2 -h -n scout_$S -o '%i %T %M' | head -1)
/trace/scratch/biosimmlab/wxu2/dopt/envs/harness/bin/python - "$D" <<'EOF'
import glob, json, os, sys
from collections import Counter
d = sys.argv[1] + "/episodes"
dec, fin, fail = 0, Counter(), 0
for p in glob.glob(d + "/*/*.jsonl") + glob.glob(d + "/*/*.jsonl.partial"):
    n = 0; foot = None
    for l in open(p):
        if '"type": "decision"' in l[:40] or '"type":"decision"' in l[:40]:
            n += 1
        elif '"footer"' in l[:40]:
            foot = json.loads(l)
    dec += n
    if p.endswith(".jsonl"):
        fam = os.path.basename(p).split("_")[0]
        fam = "EB" if fam == "engibench" else fam
        fin[fam] += 1
        fail += bool(foot and foot.get("failed"))
print(f"decisions {dec}/1640 | finished {sum(fin.values())}/41 {dict(sorted(fin.items()))} | failed {fail}")
EOF
echo "job: ${JOB:-not in queue} | $(grep -E 'throughput' $D/logs/vllm.log 2>/dev/null | tail -1 | sed -E 's/.*generation throughput: ([0-9.]+) tokens\/s, Running: ([0-9]+) reqs, Waiting: ([0-9]+) reqs, GPU KV cache usage: ([0-9.]+)%, Prefix cache hit rate: ([0-9.]+)%.*/gen \1 tok\/s, run \2, wait \3, KV \4%, hit \5%/')"
