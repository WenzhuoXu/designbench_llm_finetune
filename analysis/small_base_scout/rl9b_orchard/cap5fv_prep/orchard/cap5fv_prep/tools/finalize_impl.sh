#!/bin/bash
# cap5fv phase 1: after an upload into impl_cap5fv, strip CR, compile-check, rebuild MD5SUMS (cap4v's list + the new files).
set -uo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; I=$R9/impl_cap5fv; P=$R9/cap5fv_prep
cd $I || exit 2
NEW="dopt_vm/finisher.py dopt_vm/handoff.py scripts/build_cap5fv_seed.sh configs/b1_9b_cap5fv.yaml configs/agent_loops_9b_cap5fv.yaml"
for f in $(awk '{print $2}' $R9/impl_cap4v/MD5SUMS | sed 's|^\./||') $NEW; do
  [ -f "$f" ] && grep -q $'\r' "$f" && sed -i 's/\r$//' "$f" && echo "CR stripped: $f"
done
if [ -f $P/draft66/66_cap5fv_9b.sh ]; then
  sed -i 's/\r$//' $P/draft66/66_cap5fv_9b.sh && mv $P/draft66/66_cap5fv_9b.sh $P/66_cap5fv_9b.sh.tmp && mv $P/66_cap5fv_9b.sh.tmp $P/66_cap5fv_9b.sh && rmdir $P/draft66
fi
source $W/dopt/solvers/env.sh >/dev/null 2>&1
for f in dopt_vm/finisher.py dopt_vm/handoff.py dopt_vm/prover.py dopt_vm/prover_hook.py dopt_rl/adv.py dopt_rl/trainer.py; do
  PYTHONNOUSERSITE=1 $DOPT_PYTHON -c "import ast, sys; ast.parse(open(sys.argv[1]).read(), sys.argv[1])" $f && echo "parse ok (bundle): $f" || echo "PARSE FAIL: $f"
done
$W/envs/verl/bin/python -I -c "import ast, sys; [ast.parse(open(f).read(), f) for f in sys.argv[1:]]; print('parse ok (verl): trainer adv prover_hook handoff')" dopt_rl/trainer.py dopt_rl/adv.py dopt_vm/prover_hook.py dopt_vm/handoff.py
PYTHONPATH=$R9/harness:$I PYTHONNOUSERSITE=1 $DOPT_PYTHON -c "import dopt_rl.harness_worker, dopt_vm.finisher, dopt_vm.handoff, dopt_vm.prover, scipy.optimize; print('imports ok (bundle)')"
PYTHONPATH=$R9/harness:$I $W/envs/verl/bin/python -c "import dopt_vm.prover_hook, dopt_vm.handoff, dopt_rl.adv; print('imports ok (verl)')"
for f in scripts/b1_stage_9b.sh scripts/build_cap5fv_seed.sh scripts/prover_companion.sbatch $P/66_cap5fv_9b.sh; do bash -n $f && echo "bash -n ok: $f"; done
$W/envs/verl/bin/python -I -c "
import sys, yaml
for f in sys.argv[1:]:
    d = yaml.safe_load(open(f))
    print('yaml ok:', f, list(d)[:6])
y = yaml.safe_load(open('configs/b1_9b_cap5fv.yaml'))
print('dopt finisher', y['dopt']['finisher_cells'], y['dopt']['finisher_cfg'], y['dopt']['gae_lambda_cells'])
cc = y['data']['dopt_cell_counts']; print('cell counts', sum(cc.values()), cc)
print('fix_lrn sums', {k: sum(v) for k, v in y['data']['dopt_cell_fix_lrn'].items()} == cc)
a = yaml.safe_load(open('configs/agent_loops_9b_cap5fv.yaml'))
print('cell_windows', a[0]['cell_windows'])
" configs/b1_9b_cap5fv.yaml configs/agent_loops_9b_cap5fv.yaml
( awk '{print $2}' $R9/impl_cap4v/MD5SUMS; for f in $NEW; do echo ./$f; done ) | sort -u | xargs md5sum > MD5SUMS.tmp && mv MD5SUMS.tmp MD5SUMS
md5sum -c --quiet MD5SUMS && echo "impl_cap5fv MD5SUMS ok: $(wc -l < MD5SUMS) files, md5 $(md5sum < MD5SUMS | cut -c1-8)"
(cd $R9/impl_cap4v && md5sum -c --quiet MD5SUMS) && [ "$(md5sum < $R9/impl_cap4v/MD5SUMS | cut -c1-32)" = 317053382d5cdaad492988067963597e ] && echo "impl_cap4v byte-identical (MD5SUMS 31705338)"
diff -rq $R9/impl_cap4v $I | sed 's|/project/community/wxu2/dopt_b1_9b/||g'
