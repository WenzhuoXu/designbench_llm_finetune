#!/bin/bash
# small-base scout: EngiBench client env and harness records, plus candidate weights.
#  1. overlay venv: own site-packages first (transformers for the shared render), then the benchmark env's
#     site-packages through a .pth (engibench pin, cvxopt, numpy); the benchmark env is not modified.
#  2. harness records (B 40, think 8,000) for Beams2D / HeatConduction2D, one per distinct test condition.
#  3. one wrapper check per simulator (load, apply, solve, render).
#  4. candidate weights + tokenizers into the dopt HF cache.
set -uo pipefail
S=/trace/scratch/biosimmlab/wxu2/dopt
B=/trace/scratch/biosimmlab/wxu2/dopt_bench
O=$S/scout
CODE=$S/repo_scout
export PIP_CACHE_DIR=$B/cache/pip XDG_CACHE_HOME=$B/cache/xdg TMPDIR=$S/tmp CONTAINER_RUNTIME=apptainer
export APPTAINER_CACHEDIR=$B/cache/apptainer HF_HOME=$S/hf/home HF_HUB_DISABLE_XET=1
unset PYTHONPATH PYTHONHOME
mkdir -p $O/env $O/data $O/logs $TMPDIR
# 4 (background): weights
( for R in Qwen/Qwen3.5-9B XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B; do
    $S/envs/harness/bin/hf download $R --exclude "*.pth" --exclude "original/*" > $O/logs/dl_$(basename $R).log 2>&1 \
      && echo "download $R ok" || echo "download $R FAILED"
  done ) &
DL=$!
BASEPY=$B/envs/engibench_py310/bin/python
E=$O/env/ebclient
rm -rf $E
$BASEPY -m venv $E || exit 2
SP=$E/lib/python3.10/site-packages
echo "$B/envs/engibench_py310/lib/python3.10/site-packages" > $SP/zz_engibench_env.pth
$E/bin/python -m pip install -q --no-deps "transformers==5.20.2" "tokenizers==0.23.3" "regex" "pyyaml" 2>&1 | tail -2
PY=$E/bin/python
$PY -c "import transformers, engibench, numpy, huggingface_hub as h; from engibench.utils.all_problems import BUILTIN_PROBLEMS; print('transformers', transformers.__version__, 'hub', h.__version__, 'numpy', numpy.__version__, 'problems', len(BUILTIN_PROBLEMS))" \
  || { echo "transformers --no-deps does not import; installing its deps into the overlay"; $PY -m pip install -q "transformers==5.20.2" 2>&1 | tail -2;
       $PY -c "import transformers, engibench, huggingface_hub as h; from engibench.utils.all_problems import BUILTIN_PROBLEMS; print('transformers', transformers.__version__, 'hub', h.__version__, 'problems', len(BUILTIN_PROBLEMS))" || exit 4; }
cd $CODE
export PYTHONPATH=$CODE ENGIBENCH_WORKDIR=$O/hc2d_work ENGIBENCH_SIF=$B/images/pyadjoint_master.sif
$PY - <<'EOF' || exit 5
import json
from dopt.families.engibench2d import to_harness_record
src = "/trace/scratch/biosimmlab/wxu2/dopt_bench/data/engibench"
out = "/trace/scratch/biosimmlab/wxu2/dopt/scout/data"
for fam in ("beams2d", "heatconduction2d"):
    rows = [json.loads(l) for l in open(f"{src}/engibench_{fam}_v2.jsonl") if l.strip()]
    seen, keep = set(), []
    for r in rows:                      # distinct test conditions, spec draw order
        c = json.dumps(r["conditions"], sort_keys=True)
        if c in seen:
            continue
        seen.add(c)
        keep.append(to_harness_record(r))
    with open(f"{out}/engibench_{fam}_harness_all.jsonl", "w") as f:
        for r in keep:
            f.write(json.dumps(r) + "\n")
    print(fam, len(rows), "draws ->", len(keep), "distinct conditions")
EOF
$PY - <<'EOF' || exit 6
import json, time
from dopt.families import load_env
from dopt.parse import parse_action
out = "/trace/scratch/biosimmlab/wxu2/dopt/scout/data"
for fam, act in (("beams2d", "BUNDLE[ADD_MEMBER(0, 50, 100, 0, 4, 1); MATCH_VOLUME(%s)]"),
                 ("heatconduction2d", "BUNDLE[ADD_CHANNEL(0.5, 0, 0.5, 1, 0.05, 1); MATCH_VOLUME(%s)]")):
    r = json.loads(open(f"{out}/engibench_{fam}_harness_all.jsonl").readline())
    env = load_env(r)
    tgt = r["conditions"].get("volfrac", r["conditions"].get("volume"))
    a, err = parse_action(act % tgt, env.grammar())
    assert err is None, err
    d, why = env.apply(r["design0"], a)
    assert d is not None, why
    t0 = time.time(); res = env.solve(d)
    print(fam, "design0:", r["reading0"]["text"].replace("\n", " | "))
    print(fam, "edited :", env.render(res).replace("\n", " | "), f"({time.time()-t0:.1f} s)")
    print(env.describe(d).splitlines()[0])
EOF
wait $DL
du -sh $HF_HOME/hub/models--* 2>/dev/null
echo "prep done"
