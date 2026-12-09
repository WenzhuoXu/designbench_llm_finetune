#!/bin/bash
# V_F v4 (roundtable 20261209-162936-8b24, adopted P7 (3)): eight instances (4 families x repair / improve), fitted
# independently and concurrently, then fit_report.md and the deploy to vm_data/V_F_v4 (V_F_v2 untouched).
# Device from VM_DEVICE (cuda on a GPU job; cpu on the preempt CPU job, coordinator 12-09 17:2x: OMP_NUM_THREADS each).
# Restart-safe: fit4 skips an instance whose report exists and resumes finished folds, so a requeued job reruns only
# what is missing.
R9=/project/community/wxu2/dopt_b1_9b
export PYTHONPATH=$R9/vm_prep PYTHONNOUSERSITE=1
PY=/project/community/wxu2/envs/verl/bin/python
D=$R9/vm_data/ext_v4
O=$R9/vm_data/fit_v4
DEP=$R9/vm_data/V_F_v4
mkdir -p $O
echo "[fit_v4] start $(date) device ${VM_DEVICE:-cuda} threads ${OMP_NUM_THREADS:-}"
pids=()
for F in T3 T2 T4 T1; do
  for P in improve repair; do
    $PY -m dopt_vm.fit4 --data $D --out $O --family $F --phase $P >> $O/log_${F}_${P}.txt 2>&1 &
    pids+=($!)
  done
done
rc=0
for p in "${pids[@]}"; do wait $p || rc=1; done
echo "[fit_v4] fits done rc=$rc $(date)"
grep -h "\] done\|Error\|Traceback" $O/log_*.txt | tail -20
n=$(ls $O/T?_*_report.json 2>/dev/null | wc -l)
if [ "$n" = 8 ]; then
  $PY -m dopt_vm.fit4 --out $O --report > $O/report_stdout.txt 2>&1
  mkdir -p $DEP.tmp && cp $O/V_T?_*.pt $O/T?_*_report.json $O/fit_report.md $DEP.tmp/ && (cd $DEP.tmp && sha1sum V_T?_*.pt > SHA1SUMS)
  rm -rf $DEP && mv $DEP.tmp $DEP && touch $O/DONE
  echo "[fit_v4] deployed $DEP"; cat $DEP/SHA1SUMS
fi
echo "[fit_v4] end $(date) reports $n"
