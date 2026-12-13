#!/bin/bash
# lab27 round 5 install (coordinator 12-13 02:0x): new files only. harness_r5 = cp -a of dopt_b1_9b/harness (55159df, only
# read) + t4_thermal_r2 (t4rev2/v42, env.py 7006f690) + t2pub_airfoil (00ebe37) + r5_harness_edit.py; checks that T4 maps
# to ThermalEnvR2 and the header the client writes names rev2; solver checks on both train files; builds the measurement,
# pool and chain copies; MD5SUMS_r5a / MD5SUMS_r5; PHASES_READY; stage 81 last, by temp name + mv.
set -euo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; L=$R9/lab27; R5=$L/r5; U=$L/r5_upload; D=$W/dopt_sft
[ -e $D/stages/81_lab27r5_9b.sh ] && { echo "81 already present"; exit 1; }
cd $U && sed -i 's/\r$//' *.sh *.py *.txt t2pub_airfoil/*.py
mkdir -p $R5/data $L/r5work $L/run5
echo "68c7bae335c85b68  data/T4_v42_train_prelim.jsonl
987734e06753b911  data/T2pub_v1_train.jsonl" | while read h f; do [ "$(sha256sum < $f | cut -c1-16)" = $h ] || { echo "ABORT: $f sha256"; exit 2; }; done
cp data/* $R5/data/
# ---- harness copy
[ -e $R5/harness_r5 ] && { echo "ABORT: $R5/harness_r5 exists"; exit 1; }
[ "$(cat $R9/harness/COMMIT)" = 55159df ] || { echo "ABORT: harness not 55159df"; exit 2; }
[ "$(md5sum < $W/t4rev2/v42/t4_thermal_r2/env.py | cut -c1-8)" = 7006f690 ] && [ "$(md5sum < $W/t4rev2/v42/t4_thermal_r2/__init__.py | cut -c1-8)" = e5a3a68e ] || { echo "ABORT: t4_thermal_r2 md5"; exit 2; }
[ "$(md5sum < t2pub_airfoil/env.py | cut -c1-8)" = e8a26fb1 ] && [ "$(md5sum < t2pub_airfoil/__init__.py | cut -c1-8)" = 9ca94ed7 ] || { echo "ABORT: t2pub_airfoil md5"; exit 2; }
cp -a $R9/harness $R5/harness_r5.tmp
mkdir -p $R5/harness_r5.tmp/dopt/families/t4_thermal_r2 $R5/harness_r5.tmp/dopt/families/t2pub_airfoil
cp $W/t4rev2/v42/t4_thermal_r2/env.py $W/t4rev2/v42/t4_thermal_r2/__init__.py $R5/harness_r5.tmp/dopt/families/t4_thermal_r2/
cp t2pub_airfoil/env.py t2pub_airfoil/__init__.py $R5/harness_r5.tmp/dopt/families/t2pub_airfoil/
source $W/dopt/solvers/env.sh >/dev/null 2>&1; source $W/dopt/solvers/env_pinned.sh >/dev/null 2>&1
$DOPT_PY -I $U/r5_harness_edit.py $R5/harness_r5.tmp $U/families_init_r5.py
mv $R5/harness_r5.tmp $R5/harness_r5
HR=$R5/harness_r5
cd $HR
export DOPT_CODE=$HR PYTHONPATH=$HR
$DOPT_PY -c "
import json
from dopt.families import make_env, family_of
for f in ('$R5/data/T4_v42_train_prelim.jsonl', '$R5/data/T2pub_v1_train.jsonl'):
    rs = [json.loads(l) for l in open(f)]
    fams = sorted({r['family'] for r in rs})
    for r in rs:
        e = make_env(r['family']); e.load(r)
    print(f.split('/')[-1], len(rs), 'family', fams, '-> family_of', sorted({family_of(x) for x in fams}), type(e).__name__, 'solver', e.solver_id().get('revision') or e.solver_id().get('name'))
" 2>&1 | grep -v 'PyTorch was not found'
$DOPT_PY $U/r5_header_check.py pre $R5/data/T4_v42_train_prelim.jsonl
for F in T4_v42_train_prelim T2pub_v1_train; do
  $DOPT_PY -m dopt.solver_check $R5/data/$F.jsonl --per source --n 1 --out /tmp/r5chk_$F.json 2>&1 | tail -1 | cut -c1-200
done
# ---- scripts
cd $U
cp r5_gen.sh r5_merge.sh make_gen_r5.sh r5_pool_head.txt r5_pool_tail.txt make_pool_r5.sh r5_states.sh make_chain_r5.sh \
   install_r5.sh r5_harness_edit.py families_init_r5.py r5_header_check.py 81_lab27r5_9b.sh $R5/
cp $L/r4/lab27_draw_r4.py $R5/lab27_draw_r4.py
bash $R5/make_gen_r5.sh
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
