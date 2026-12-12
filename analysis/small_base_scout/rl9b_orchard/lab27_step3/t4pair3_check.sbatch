#!/bin/bash
#SBATCH -J lab27s3_t4p3
#SBATCH -p preempt
#SBATCH --requeue
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 00:10:00
#SBATCH -o /project/community/wxu2/dopt_b1_9b/lab27/step3/logs/t4pair3_%j.out
# t4pair3.py run on stored episodes (step 2 as both arms against cs3) before stage 77 uses it; its per-arm numbers must equal
# step2/work/meas/pair3_T4/t4pair_lab27s2_vs_cs3.json. Writes only under step3/work/t4pair3_run.
WO=/project/community/wxu2; R9=$WO/dopt_b1_9b; S3=$R9/lab27/step3; W=$R9/rl9beval_orch/drc; S=$W/rl9beval/seed3
C=$W/rl9beval/meas_cs3_s12/runs/sft/episodes_T4/cs3_qwen35_9b; X2=$R9/lab27/step2/work/meas/runs/sft/episodes_T4/lab27s2_qwen35_9b
P4=$W/meas/data/v4.1/T4/heldout_rev2.jsonl; O=$S3/work/t4pair3_run; mkdir -p $O
source $WO/dopt/solvers/env.sh; source $WO/dopt/solvers/env_pinned.sh
export DOPT_CODE=$W/repo_meas PYTHONPATH=$S3:$W/repo_meas:$S PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 HOME=$S3/work/cache/home
$DOPT_PY $S3/t4pair3.py --ref "$C/*__s{k}.jsonl" --arm "lab27s2=$X2/*__s{k}.jsonl" --arm "lab27s2b=$X2/*__s{k}.jsonl" \
  --problems $P4 --drop T4_board_0044 --out $O/t4pair3 || exit 1
$DOPT_PY -I -c "
import json
a = json.load(open('$O/t4pair3.json')); b = json.load(open('$R9/lab27/step2/work/meas/pair3_T4/t4pair_lab27s2_vs_cs3.json'))
for nm in ('lab27s2', 'lab27s2b'):
    q = a['pairs'][nm]
    print(nm, 'cells equal:', q['cells'] == b['cells'], 'per_problem d equal:',
          all(q['per_problem'][p]['seeds'][k]['d'] == b['per_problem'][p]['seeds'][k]['d'] for p in b['per_problem'] for k in q['per_problem'][p]['seeds']))
"
head -30 $O/t4pair3.md
