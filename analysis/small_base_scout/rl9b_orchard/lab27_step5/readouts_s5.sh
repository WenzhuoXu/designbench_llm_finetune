#!/bin/bash
# lab27 step 5 readouts (stage 83, after the measurement): per-episode readouts (readout_s5.py) of the step-5 episodes and of
# cs3's episodes, then the paired step-5 minus cs3 raw quantities per family (pair_s5.py: valid share, first feasible call,
# feasible designs, best / design0, best / ordinary).
# T4 (coordinator 12-13 10:1x): the final v4.2 held-out file (data/T4_v42_heldout_final.jsonl, stdeval labels final, with
# `better`); cs3 = its stored episodes (drc j3522, Drive copy in lab27/step5/cs3_ref/T4) on the nine problems the final file
# shares with the prelim one, plus this stage's cs3 episodes on T4_board_0108 (eval_lab27s5.sh, meas/cs3_0108); j3522's
# T4_board_0060 episodes are not used. Then the three-seed paired S_B table step 5 - cs3 on the ten problems with the before /
# after-feasibility split (lab27/step4/t4pair3.py, as tables_s4.sh: (a) = calls before both episodes of a pair are feasible,
# (b) = calls from then on plus the .3 final term; se over problems and over seeds), record scale (T4 log).
# T2pub (coordinator 12-13 12:1x): cs3 = drc j3517 (cs3_ref/T2pub); the labelled held-out file data/T2pub_v1_heldout_lab.jsonl
# (the earlier file plus witnesses_private.better on all ten); raw quantities and the three-seed paired S_B table step 5 -
# cs3 with the before / after-feasibility split (pair3_fam.py = t4pair3.py's numbers under the family's name and scale).
set -uo pipefail
WO=/project/community/wxu2; R9=$WO/dopt_b1_9b; S5=$R9/lab27/step5; S4=$R9/lab27/step4; T=${S5_WORK:-$S5/work}; MS=$T/meas
PY=$WO/envs/kshot/bin/python; H5=$R9/lab27/r5/harness_r5; SEED3=$R9/rl9beval_orch/drc/rl9beval/seed3
[ -f $MS/EVAL_DONE ] || { echo "measurement not finished ($MS/EVAL_DONE missing)"; exit 3; }
[ -f $MS/cs3_0108/DONE ] || { echo "cs3 on T4_board_0108 not finished ($MS/cs3_0108/DONE missing)"; exit 3; }
for F in T4 T2pub; do
  X=$MS/runs/sft/episodes_$F/lab27s5_qwen35_9b
  case $F in
    T4) PF=$S5/data/T4_v42_heldout_final.jsonl; D="T4 v4.2 held-out (final, rev2)"; CR=$MS/cs3_T4_final
        rm -rf $CR; mkdir -p $CR
        for p in $($PY -c "import json, sys; print(' '.join(json.loads(l)['problem_id'] for l in open(sys.argv[1]) if l.strip()))" $PF); do
          for k in 0 1 2; do
            f=$S5/cs3_ref/T4/${p}__s$k.jsonl; [ -s $f ] || f=$MS/cs3_0108/runs/sft/episodes_T4/cs3_qwen35_9b/${p}__s$k.jsonl
            cp $f $CR/ 2>/dev/null || echo "cs3 episode missing: $p seed $k"
          done
        done;;
    T2pub) PF=$S5/data/T2pub_v1_heldout_lab.jsonl; D="T2pub held-out (labelled)"; CR=$S5/cs3_ref/T2pub;;
  esac
  echo "$F: step-5 episodes $(ls $X/*.jsonl 2>/dev/null | wc -l), cs3 episodes $(ls $CR/*.jsonl | wc -l); problems $PF (sha256 $(sha256sum < $PF | cut -c1-16))"
  TITLE="# lab27 step 5 on $D (10 problems x seeds 0-2, B 40), stored episodes" $PY -I $S5/readout_s5.py $X $PF $MS/readout_s5_$F \
    && TITLE="# cs3 on $D (10 problems x seeds 0-2, B 40), stored episodes" $PY -I $S5/readout_s5.py $CR $PF $MS/readout_cs3_$F \
    && A=cs3 B=s5 TITLE="# lab27 step 5 minus cs3 on $D" $PY -I $S5/pair_s5.py $MS/readout_cs3_$F.json $MS/readout_s5_$F.json $MS/pair_s5_cs3_$F \
    && echo "TABLE $MS/pair_s5_cs3_$F.md"
  if [ $F = T4 ]; then
    ( source $WO/dopt/solvers/env.sh; source $WO/dopt/solvers/env_pinned.sh
      export DOPT_CODE=$H5 PYTHONPATH=$S4:$H5:$SEED3 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1
      $DOPT_PY $S4/t4pair3.py --ref "$CR/*__s{k}.jsonl" --arm "lab27s5=$X/*__s{k}.jsonl" --problems $PF \
        --drop T4_board_0044 --out $MS/t4pair_lab27s5_vs_cs3_T4final ) && echo "TABLE $MS/t4pair_lab27s5_vs_cs3_T4final.md"
  fi
  if [ $F = T2pub ]; then
    ( source $WO/dopt/solvers/env.sh; source $WO/dopt/solvers/env_pinned.sh
      export DOPT_CODE=$H5 PYTHONPATH=$S5:$S4:$H5:$SEED3 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1
      $DOPT_PY $S5/pair3_fam.py --family T2pub --ref "$CR/*__s{k}.jsonl" --arm "lab27s5=$X/*__s{k}.jsonl" --problems $PF \
        --out $MS/pair3_lab27s5_vs_cs3_T2pub ) && echo "TABLE $MS/pair3_lab27s5_vs_cs3_T2pub.md"
  fi
done
