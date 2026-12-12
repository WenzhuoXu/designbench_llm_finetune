#!/bin/bash
#SBATCH -p general
#SBATCH -N 1
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 01:00:00
#SBATCH -J lab27s2_pair3
#SBATCH -o /project/community/wxu2/dopt_b1_9b/lab27/step2/work/meas/pair3_T4/pair3_%j.log
# lab27 step 2 against cs3 on held-out T4, three seeds paired (coordinator 12-12 11:15). CPU only; stored episodes
# (cs3: meas_cs3_s12 seeds 0-2; lab27s2: stage 73's episodes); current held-out file heldout_rev2.jsonl (the rebuilt
# 12-12 reference file is not used). Writes only under step2/work/meas/pair3_T4.
#   t4pair.py            per seed and per problem: d, split (a)/(b), Fb; discrete edits (sheets, rotations) per episode
#   readout_seed3_t4.py  tables_s2.sh's readout, family cells without problems left out
set -u
WO=/project/community/wxu2; R9=$WO/dopt_b1_9b; S2=$R9/lab27/step2; W=$R9/rl9beval_orch/drc; S=$W/rl9beval/seed3
C=$W/rl9beval/meas_cs3_s12/runs/sft/episodes_T4/cs3_qwen35_9b; MS=$S2/work/meas; X=$MS/runs/sft/episodes_T4/lab27s2_qwen35_9b
H=$MS/pair3_T4; P4=$W/meas/data/v4.1/T4/heldout_rev2.jsonl
source $WO/dopt/solvers/env.sh; source $WO/dopt/solvers/env_pinned.sh
export DOPT_CODE=$W/repo_meas PYTHONPATH=$H:$W/repo_meas:$S PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1
cd $H && md5sum -c --quiet MD5SUMS || { echo "md5 mismatch"; exit 2; }
echo "[pair3] $(date +%FT%T) $(hostname) job ${SLURM_JOB_ID:-x}; T4 file $P4 (sha256 $(sha256sum < $P4 | cut -c1-16))"
$DOPT_PY $H/t4pair.py --ref "$C/*__s{k}.jsonl" --arm "$X/*__s{k}.jsonl" --problems $P4 --drop T4_board_0044 \
  --out $H/t4pair_lab27s2_vs_cs3 && echo "TABLE $H/t4pair_lab27s2_vs_cs3.md"
EP=()
for k in 0 1 2; do EP+=(--ep "cs3:$k=$C/*__s$k.jsonl" --ep "lab27s2:$k=$X/*__s$k.jsonl"); done
$DOPT_PY $H/readout_seed3_t4.py --ref cs3 "${EP[@]}" --problems $P4 --drop T4_board_0044 \
  --out $H/seed3_vs_cs3_T4_current && echo "TABLE $H/seed3_vs_cs3_T4_current.md"
echo "[pair3] $(date +%FT%T) done"
