#!/bin/bash
# rs1 build check on Orchard (login node, about a minute, no solver call, no model weights, no GPU): the installed code,
# config, pool and harness load together.
#   1. envs/verl python: DoptPrefixDataset on pool_rs1 with the data section of impl_rs1/configs/b1_9b.yaml; one update's
#      128 draws -> starts per cell and per source; one drawn entry per family is written for step 2
#   2. the solver bundle's python: dopt_rl.harness_worker (harness_rs1) answers hello and opens those entries
#      (Episode.from_log, resolve=False: the prefix is restored from its log, the first prompt is rendered)
# Prints one line per part; writes nothing outside /tmp.
set -uo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; IMPL=$R9/impl_rs1; H=$R9/harness_rs1; POOL=$R9/pool_rs1
B=$W/dopt/solvers; T=$(mktemp -d /tmp/rs1_open_XXXX)
MODEL=${1:-$R9/merged_run3}
PYTHONPATH=$IMPL $W/envs/verl/bin/python - $IMPL/configs/b1_9b.yaml $POOL/pool.jsonl $T/entries.json <<'PY'
import collections, json, sys
from omegaconf import OmegaConf
from dopt_rl.pool import DoptPrefixDataset
data = OmegaConf.to_container(OmegaConf.load(sys.argv[1]).data, resolve=False)   # plain keys only are read here
data["dopt_init_state"] = ""
ds = DoptPrefixDataset(sys.argv[2], config=data)
cells, srcs, one = collections.Counter(), collections.Counter(), {}
for i in range(128):
    it = ds[i]["extra_info"]
    cells[it["stratum"]] += 1; srcs[it["family_id"] + "|" + it["source"]] += 1
    one.setdefault(it["family_id"], it)
print("draws by stratum", dict(sorted(cells.items())))
print("draws by family|source", dict(sorted(srcs.items())), "| draw_src", ds.draw_src, "| target strata", ds.target_strata)
json.dump(list(one.values()), open(sys.argv[3], "w"))
PY
[ -s $T/entries.json ] || { echo "part 1 failed"; exit 1; }
source $B/env.sh; [ -f $B/env_pinned.sh ] && source $B/env_pinned.sh
export DOPT_CODE=$H PYTHONPATH=$H:$IMPL PYTHONNOUSERSITE=1 DOPT_AGFEAS=$R9/lab27/t1c/stack/agfeas AGF_TMP=$T
$DOPT_PYTHON - $T/entries.json $MODEL <<'PY'
import json, subprocess, sys
ents = json.load(open(sys.argv[1]))
p = subprocess.Popen([sys.executable, "-m", "dopt_rl.harness_worker", "--tokenizer", sys.argv[2]],
                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
def call(i, op, **kw):
    p.stdin.write(json.dumps(dict(id=i, op=op, **kw)) + "\n"); p.stdin.flush()
    return json.loads(p.stdout.readline())
h = call(0, "hello")
print("hello", {k: h["res"][k] for k in ("max_len", "transformers")} if h.get("ok") else h)
meta = {"kind": "llm", "actor_id": "b1_learner", "model": "b1_learner", "answer_cap": 1024, "max_model_len": h["res"]["max_len"]}
for n, e in enumerate(ents, 1):
    r = call(n, "open", key=f"k{n}", info=e, meta=meta, k_calls=2, k_dec_max=3, answer_cap=1024)
    if not r.get("ok"):
        print("open FAILED", e["prefix_id"], str(r.get("error"))[-600:]); continue
    res = r["res"]; nx = res.get("next") or {}
    print("open", e["family_id"], e["prefix_id"], "s_P", e["s_P"], "->", {k: res.get(k) for k in ("mismatch", "phase0", "think_budget")},
          "prompt_len", nx.get("prompt_len"), "why", nx.get("why"))
    call(100 + n, "close", key=f"k{n}")
p.stdin.close(); p.wait(timeout=30)
PY
rm -rf $T
