# Value model V_F, v3 (coordinator 12-09 16:4x).
# T1: improve value relative to the incumbent's level (--rel-scale). Cause of the v1 T1 improve failure:
#   T1_Peng_IAC_Pin_3_0105's reward unit s_P is the objective of its infeasible design #0 (33.9 uW), 7-20x below every
#   feasible objective in its trajectories (234-695 uW), so its improve targets reach 16 S_fit; that one problem is 96%
#   of the out-of-fold squared error (EV without it .703). T2-T4 keep the deployed parametrization (no such problem).
# All families: folds hold out whole (source, problem) groups and whole RL restored-start groups (--group-folds);
#   alpha from left-out RL sibling groups. Per-family settings as deployed in V_F_v1 (T3: the v2 settings).
R9=/project/community/wxu2/dopt_b1_9b
export PYTHONPATH=$R9/vm_prep PYTHONNOUSERSITE=1
VPY=/project/community/wxu2/envs/verl/bin/python
D=$R9/vm_data/ext_v3
O=$R9/vm_data/fit_v3
while [ ! -f $D/DONE ]; do sleep 10; done
mkdir -p $O
cd $R9/vm_prep
$VPY -m dopt_vm.fit --data $D --out $O --family T1 --rel-scale --group-folds > $O/fit_T1.log 2>&1 &
for F in T2 T4; do
  $VPY -m dopt_vm.fit --data $D --out $O --family $F --group-folds > $O/fit_$F.log 2>&1 &
done
$VPY -m dopt_vm.fit --data $D --out $O --family T3 --group-folds --min1 500 --s2-replay > $O/fit_T3.log 2>&1 &
wait
$VPY -m dopt_vm.fit --out $O --report > $O/report.log 2>&1
touch $O/DONE
