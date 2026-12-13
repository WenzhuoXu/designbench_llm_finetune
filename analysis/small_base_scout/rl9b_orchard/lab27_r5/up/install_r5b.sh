#!/bin/bash
# lab27 round 5 install, second part: install_r5.sh from the line after make_gen_r5.sh (the first run stopped at a grep for
# SFT_NAME, a name the measurement copy sets from BASE_NAME = rl9b, the served name). New files only.
set -euo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; L=$R9/lab27; R5=$L/r5; U=$L/r5_upload; D=$W/dopt_sft; HR=$R5/harness_r5
[ -e $D/stages/81_lab27r5_9b.sh ] && { echo "81 already present"; exit 1; }
source $W/dopt/solvers/env.sh >/dev/null 2>&1; source $W/dopt/solvers/env_pinned.sh >/dev/null 2>&1
export DOPT_CODE=$HR PYTHONPATH=$HR
cp $U/install_r5.sh $R5/install_r5.sh; cp $U/install_r5b.sh $R5/
grep -n '^BASE_NAME=' $R5/measure_orch_lab27r5gen.sh   # served name rl9b (r5_gen.sh --served-model-name)
bash $R5/make_pool_r5.sh
bash $R5/make_chain_r5.sh
for f in $R5/r5_gen.sh $R5/r5_merge.sh $R5/r5_states.sh $R5/81_lab27r5_9b.sh; do bash -n $f; done
cd $HR
PYTHONPATH=$HR:$R9/impl $DOPT_PY -c "
import importlib.util, sys
s = importlib.util.spec_from_file_location('r5_pool', '$R5/r5_pool.py'); m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
assert 'torch' not in sys.modules, 'torch imported'
print('r5_pool imports ok; build', m.build.__code__.co_argcount, 'args')" 2>&1 | grep -v 'PyTorch was not found'
cd $R5
md5sum r5_gen.sh r5_merge.sh measure_orch_lab27r5gen.sh make_gen_r5.sh harness_r5/dopt/cli.py harness_r5/dopt/solver_check.py \
  harness_r5/dopt/families/__init__.py harness_r5/dopt/families/t4_thermal_r2/env.py harness_r5/dopt/families/t4_thermal_r2/__init__.py \
  harness_r5/dopt/families/t2pub_airfoil/env.py harness_r5/dopt/families/t2pub_airfoil/__init__.py \
  data/T4_v42_train_prelim.jsonl data/T2pub_v1_train.jsonl > .MD5SUMS_r5a.new && mv .MD5SUMS_r5a.new MD5SUMS_r5a && md5sum -c --quiet MD5SUMS_r5a && echo r5a_md5ok
md5sum r5_states.sh r5_pool.py lab27_draw_r4.py r5_merge.sh ../lab27_chain_r5.sh > .MD5SUMS_r5.new && mv .MD5SUMS_r5.new MD5SUMS_r5 && md5sum -c --quiet MD5SUMS_r5 && echo r5_md5ok
touch $R5/PHASES_READY
cp $R5/81_lab27r5_9b.sh $D/stages/.81_lab27r5_9b.tmp && chmod +x $D/stages/.81_lab27r5_9b.tmp && mv $D/stages/.81_lab27r5_9b.tmp $D/stages/81_lab27r5_9b.sh
cp $R5/81_lab27r5_9b.sh $R5/81_lab27r5_9b.sh.installed
echo "installed $(date '+%F %T') md5 $(md5sum < $D/stages/81_lab27r5_9b.sh | cut -c1-8)"
ls -la $D/stages | tail -4; df -h $L | tail -1
