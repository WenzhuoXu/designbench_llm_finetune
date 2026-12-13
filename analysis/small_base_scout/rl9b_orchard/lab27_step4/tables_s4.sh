#!/bin/bash
# lab27 step 4 tables (coordinator 12-12 19:0x: "the held-out T4 stage with the paired table carrying steps 4, 3 and 2
# against cs3 from stored episodes"): tables_s3.sh with the step-4 arm added in front. The three-seed paired table of the
# step-4, step-3 and step-2 arms against cs3's stored three-seed episodes (meas_cs3_s12: seed 0 = meas_r3 copies, seeds
# 1-2) on held-out T4, pair3_T4 format (t4pair3.py: t4pair.py's numbers per arm side by side: d, (a) before both episodes
# of a pair are feasible, (b) from then on plus the .3 final term, per seed and per problem; discrete edits per episode),
# all ten problems and without T4_board_0044; plus the readout_seed3 restatement (readout_seed3_t4.py) with the four arms.
# No new generation for cs3, step 3 or step 2. Current held-out T4 file (heldout_rev2.jsonl). CPU only; stored episodes.
set -uo pipefail
WO=/project/community/wxu2; R9=$WO/dopt_b1_9b; S4=$R9/lab27/step4; W=$R9/rl9beval_orch/drc; S=$W/rl9beval/seed3
C=$W/rl9beval/meas_cs3_s12/runs/sft/episodes_T4/cs3_qwen35_9b; T=${S4_WORK:-$S4/work}; MS=$T/meas
X=$MS/runs/sft/episodes_T4/lab27s4_qwen35_9b
X3=$R9/lab27/step3/work/meas/runs/sft/episodes_T4/lab27s3_qwen35_9b
X2=$R9/lab27/step2/work/meas/runs/sft/episodes_T4/lab27s2_qwen35_9b
P4=$W/meas/data/v4.1/T4/heldout_rev2.jsonl
source $WO/dopt/solvers/env.sh; source $WO/dopt/solvers/env_pinned.sh
export DOPT_CODE=$W/repo_meas PYTHONPATH=$S4:$W/repo_meas:$S PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 HOME=$T/cache/home
mkdir -p $HOME
[ -f $MS/EVAL_DONE ] || { echo "measurement not finished ($MS/EVAL_DONE missing)"; exit 3; }
echo "T4 problem file $P4 (sha256 $(sha256sum < $P4 | cut -c1-16)); step-3 episodes $(ls $X3 | wc -l) files, step-2 episodes $(ls $X2 | wc -l) files"
$DOPT_PY $S4/t4pair3.py --ref "$C/*__s{k}.jsonl" --arm "lab27s4=$X/*__s{k}.jsonl" --arm "lab27s3=$X3/*__s{k}.jsonl" \
  --arm "lab27s2=$X2/*__s{k}.jsonl" --problems $P4 --drop T4_board_0044 --out $MS/t4pair_lab27s4_s3_s2_vs_cs3 \
  && echo "TABLE $MS/t4pair_lab27s4_s3_s2_vs_cs3.md"
EP=()
for k in 0 1 2; do EP+=(--ep "cs3:$k=$C/*__s$k.jsonl" --ep "lab27s4:$k=$X/*__s$k.jsonl" --ep "lab27s3:$k=$X3/*__s$k.jsonl" --ep "lab27s2:$k=$X2/*__s$k.jsonl"); done
$DOPT_PY $S4/readout_seed3_t4.py --ref cs3 "${EP[@]}" --problems $P4 --drop T4_board_0044 \
  --out $MS/seed3_vs_cs3_T4_current && echo "TABLE $MS/seed3_vs_cs3_T4_current.md"
