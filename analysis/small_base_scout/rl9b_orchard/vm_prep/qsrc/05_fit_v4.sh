#!/bin/bash
# V_F v4 (roundtable 20261209-162936-8b24, adopted P7 (3)): eight instances (4 families x repair / improve), fitted
# independently and concurrently on the one H100; then fit_report.md. Each fit waits for nothing but its own data.
R9=/project/community/wxu2/dopt_b1_9b
export PYTHONPATH=$R9/vm_prep PYTHONNOUSERSITE=1
PY=/project/community/wxu2/envs/verl/bin/python
D=$R9/vm_data/ext_v4
O=$R9/vm_data/fit_v4
mkdir -p $O
echo "[fit_v4] start $(date)"
pids=()
for F in T1 T2 T3 T4; do
  for P in repair improve; do
    $PY -m dopt_vm.fit4 --data $D --out $O --family $F --phase $P > $O/log_${F}_${P}.txt 2>&1 &
    pids+=($!)
  done
done
rc=0
for p in "${pids[@]}"; do wait $p || rc=1; done
echo "[fit_v4] fits done rc=$rc $(date)"
grep -h "done\|Error\|Traceback" $O/log_*.txt | tail -20
$PY -m dopt_vm.fit4 --out $O --report > $O/report_stdout.txt 2>&1
ls $O/V_*.pt | wc -l
[ "$rc" = 0 ] && touch $O/DONE
echo "[fit_v4] end $(date)"
