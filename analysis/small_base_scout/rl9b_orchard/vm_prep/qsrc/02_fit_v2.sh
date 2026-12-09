# Value model V_F, fit variant v2 (12-09 16:16): stage 1 = 6 epochs (floor 500 steps, was 1500), stage 2 batches half
# rl rows of cap2 / cap3, half complete stored rows (the refresh form). Deployed per family: the variant (v1 or v2) with
# the higher out-of-fold EV within problem at equal calls used, row-weighted over the two heads (rule fixed before v2).
R9=/project/community/wxu2/dopt_b1_9b
export PYTHONPATH=$R9/vm_prep PYTHONNOUSERSITE=1
VPY=/project/community/wxu2/envs/verl/bin/python
D=$R9/vm_data/ext_v2
O=$R9/vm_data/fit_v2
mkdir -p $O
cd $R9/vm_prep
for F in T1 T2 T3 T4; do
  $VPY -m dopt_vm.fit --data $D --out $O --family $F --min1 500 --s2-replay > $O/fit_$F.log 2>&1 &
done
wait
$VPY -m dopt_vm.fit --out $O --report > $O/report.log 2>&1
touch $O/DONE
