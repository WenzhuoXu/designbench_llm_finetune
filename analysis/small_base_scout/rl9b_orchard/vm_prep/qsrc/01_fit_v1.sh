# Value model V_F, first fit: four family instances in parallel on the one H100 (Set Transformer), then the report.
R9=/project/community/wxu2/dopt_b1_9b
export PYTHONPATH=$R9/vm_prep PYTHONNOUSERSITE=1
VPY=/project/community/wxu2/envs/verl/bin/python
D=$R9/vm_data/ext_v2
O=$R9/vm_data/fit_v1
while [ ! -f $D/DONE ]; do sleep 10; done
mkdir -p $O
cd $R9/vm_prep
for F in T1 T2 T3 T4; do
  $VPY -m dopt_vm.fit --data $D --out $O --family $F > $O/fit_$F.log 2>&1 &
done
wait
$VPY -m dopt_vm.fit --out $O --report > $O/report.log 2>&1
touch $O/DONE
