#!/bin/bash
# cap5fv2 build (coordinator 12-11 late morning; nothing installed into dopt_sft/stages, nothing of the running stage 66 edited):
# places the uploaded files ($P/up_cap5fv2), builds harness_cap5fv2 / repo_meas_cap5fv2 (tools/make_harness_cap5fv2.sh),
# impl_cap5fv2 (= impl_cap5fv + dopt_vm/handoff.py, dopt_vm/finisher.py, dopt_rl/trainer.py, scripts/prover_companion.sbatch),
# its MD5SUMS (impl_cap5fv's file list), parse / import checks, and the run dir $R9/cap5fv2 with its own seed (cap5fv's pair).
set -uo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; P=$R9/cap5fv_prep; U=$P/up_cap5fv2; I0=$R9/impl_cap5fv; I=$R9/impl_cap5fv2
EV=$R9/rl9beval_orch/drc
die() { echo "ABORT: $*"; exit 4; }
state() {
  echo "impl_cap5fv MD5SUMS $(md5sum < $I0/MD5SUMS | cut -c1-32) check $(cd $I0 && md5sum -c --quiet MD5SUMS >/dev/null 2>&1 && echo ok || echo FAIL);" \
       "harness_cap5fv list $(md5sum < $R9/harness_cap5fv/HARNESS_CAP5FV.md5 | cut -c1-32) check $(cd $R9/harness_cap5fv && md5sum -c --quiet HARNESS_CAP5FV.md5 >/dev/null 2>&1 && echo ok || echo FAIL);" \
       "repo_meas_cap5fv list $(md5sum < $EV/repo_meas_cap5fv/HARNESS_CAP5FV.md5 | cut -c1-32) check $(cd $EV/repo_meas_cap5fv && md5sum -c --quiet HARNESS_CAP5FV.md5 >/dev/null 2>&1 && echo ok || echo FAIL);" \
       "harness_patch $(cd $P/harness_patch && find . -type f | sort | xargs md5sum | md5sum | cut -c1-32);" \
       "cap5fv SEED.md5 $(md5sum < $R9/cap5fv/SEED.md5 | cut -c1-32) check $(cd $R9/cap5fv && md5sum -c --quiet SEED.md5 >/dev/null 2>&1 && echo ok || echo FAIL)"
}
BEFORE=$(state); echo "before: $BEFORE"
# 1. uploaded files: CR, then into place (new names only)
for f in $(find $U -type f); do grep -q $'\r' "$f" && sed -i 's/\r$//' "$f" && echo "CR stripped: $f"; done
for p in harness_patch2 eval_cap5fv2 68_cap5fv2_9b.sh 69_evalcap5fv2_9b.sh tools/make_harness_cap5fv2.sh; do [ -e $P/$p ] && die "$P/$p exists"; done
cmp -s $U/harness_patch2/dopt/cli.py $P/harness_patch/dopt/cli.py || die "harness_patch2/dopt/cli.py differs from harness_patch's"
[ "$(md5sum < $U/eval_cap5fv2/measure_orch_cap5fv2.sh | cut -d' ' -f1)" = "$(cat $U/eval_cap5fv2/measure_orch_cap5fv2.sh.md5)" ] || die "measure_orch_cap5fv2.sh.md5"
cp -a $U/harness_patch2 $P/harness_patch2 && cp -a $U/eval_cap5fv2 $P/eval_cap5fv2 && chmod 755 $P/eval_cap5fv2/*.sh \
  && cp $U/68_cap5fv2_9b.sh $U/69_evalcap5fv2_9b.sh $P/ && chmod 755 $P/68_cap5fv2_9b.sh $P/69_evalcap5fv2_9b.sh \
  && cp $U/tools/make_harness_cap5fv2.sh $P/tools/ && chmod 755 $P/tools/make_harness_cap5fv2.sh || die "placing the files"
echo "--- context.py harness_patch -> harness_patch2:"; diff $P/harness_patch/dopt/context.py $P/harness_patch2/dopt/context.py
# 2. harness copies
bash $P/tools/make_harness_cap5fv2.sh || die "make_harness_cap5fv2.sh"
# 3. impl_cap5fv2
[ -e $I ] && die "$I exists"
T=$I.tmp.$$
cp -a $I0 $T && find $T -name __pycache__ -type d -prune -exec rm -rf {} + || die "copy of $I0"
for f in dopt_vm/handoff.py dopt_vm/finisher.py dopt_rl/trainer.py scripts/prover_companion.sbatch; do
  echo "--- $f: $(diff $I0/$f $U/impl_cap5fv2/$f | grep -c '^[<>]') changed lines"; cp $U/impl_cap5fv2/$f $T/$f || die "cp $f"
done
echo "--- trainer.py diff:"; diff $I0/dopt_rl/trainer.py $T/dopt_rl/trainer.py
echo "--- prover_companion.sbatch diff:"; diff $I0/scripts/prover_companion.sbatch $T/scripts/prover_companion.sbatch
(cd $T && awk '{print $2}' $I0/MD5SUMS | xargs md5sum > MD5SUMS.tmp && mv MD5SUMS.tmp MD5SUMS && md5sum -c --quiet MD5SUMS) || die "MD5SUMS of $T"
mv $T $I || die "mv $T $I"
echo "--- diff -rq impl_cap5fv impl_cap5fv2:"; diff -rq -x __pycache__ $I0 $I | sed "s|$R9/||g"
source $W/dopt/solvers/env.sh >/dev/null 2>&1
cd $I
for f in dopt_vm/finisher.py dopt_vm/handoff.py dopt_rl/trainer.py; do
  PYTHONNOUSERSITE=1 $DOPT_PYTHON -c "import ast, sys; ast.parse(open(sys.argv[1]).read(), sys.argv[1])" $f && echo "parse ok (bundle): $f" || echo "PARSE FAIL: $f"
done
$W/envs/verl/bin/python -I -c "import ast, sys; [ast.parse(open(f).read(), f) for f in sys.argv[1:]]; print('parse ok (verl): trainer handoff')" dopt_rl/trainer.py dopt_vm/handoff.py
PYTHONPATH=$R9/harness_cap5fv2:$I PYTHONNOUSERSITE=1 $DOPT_PYTHON -c "import dopt_rl.harness_worker, dopt_vm.finisher, dopt_vm.handoff, dopt_vm.prover, scipy.optimize; from dopt_vm import handoff; print('imports ok (bundle);', handoff.VERSION)"
PYTHONPATH=$R9/harness_cap5fv2:$I $W/envs/verl/bin/python -c "import dopt_vm.prover_hook, dopt_vm.handoff, dopt_rl.adv; print('imports ok (verl)')"
PYTHONPATH=$R9/harness_cap5fv2 PYTHONNOUSERSITE=1 $DOPT_PYTHON -c "from dopt import context; print('T4 sentence:', context.T4_HANDOFF_TEXT)"
for f in scripts/b1_stage_9b.sh scripts/build_cap5fv_seed.sh scripts/prover_companion.sbatch $P/68_cap5fv2_9b.sh $P/69_evalcap5fv2_9b.sh $P/eval_cap5fv2/*.sh; do bash -n $f && echo "bash -n ok: $(basename $f)"; done
echo "impl_cap5fv2 MD5SUMS: $(wc -l < MD5SUMS) files, md5 $(md5sum < MD5SUMS | cut -c1-32)"
cd $P
# 4. run dir + seed (cap5fv's start pair)
read -r SM BE < <(python3 -c "import json, sys; d = json.load(open(sys.argv[1])); print(d['start_model'], d['baseline_episodes'])" $R9/cap5fv/SEEDED_FROM.json) || die "cap5fv pair"
[ -e $R9/cap5fv2 ] && die "$R9/cap5fv2 exists"
(cd $SM && sha1sum -c --quiet $SM.SHA1SUMS) || die "$SM differs from its SHA1SUMS"
RUN=$R9/cap5fv2 START_MODEL=$SM BASELINE_EPISODES=$BE VF_EXT=$R9/vm_data/ext_v4 bash $I/scripts/build_cap5fv_seed.sh || die "seed"
(cd $R9/cap5fv2 && md5sum -c --quiet SEED.md5) && echo "cap5fv2 seed: $(cat $R9/cap5fv2/SEEDED_FROM.json)"
# 5. the running stage's files after
AFTER=$(state); echo "after:  $AFTER"; [ "$BEFORE" = "$AFTER" ] && echo "running stage's files unchanged" || echo "CHANGED"
