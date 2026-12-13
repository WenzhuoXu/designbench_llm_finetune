#!/bin/bash
# lab27 step 5 readouts (stage 83, after the measurement): per-episode readouts (readout_s5.py) of the step-5 episodes and of
# cs3's stored episodes (drc j3522: T4 v4.2 held-out; drc j3517: T2pub held-out; Drive copies in lab27/step5/cs3_ref), then
# the paired step-5 minus cs3 raw quantities per family (pair_s5.py: valid share, first feasible call, feasible designs,
# best / design0, best / ordinary). Stored episodes only; S_B and the before / after-feasibility split wait for `better`.
set -uo pipefail
WO=/project/community/wxu2; S5=$WO/dopt_b1_9b/lab27/step5; T=${S5_WORK:-$S5/work}; MS=$T/meas; PY=$WO/envs/kshot/bin/python
[ -f $MS/EVAL_DONE ] || { echo "measurement not finished ($MS/EVAL_DONE missing)"; exit 3; }
for F in T4 T2pub; do
  case $F in
    T4) PF=$S5/data/T4_v42_heldout_prelim.jsonl; D="T4 v4.2 held-out (rev2)";;
    T2pub) PF=$S5/data/T2pub_v1_heldout.jsonl; D="T2pub held-out";;
  esac
  X=$MS/runs/sft/episodes_$F/lab27s5_qwen35_9b
  echo "$F: step-5 episodes $(ls $X/*.jsonl 2>/dev/null | wc -l), cs3 episodes $(ls $S5/cs3_ref/$F/*.jsonl | wc -l); problems $PF (sha256 $(sha256sum < $PF | cut -c1-16))"
  TITLE="# lab27 step 5 on $D (10 problems x seeds 0-2, B 40), stored episodes" $PY -I $S5/readout_s5.py $X $PF $MS/readout_s5_$F \
    && TITLE="# cs3 on $D (drc, 10 problems x seeds 0-2, B 40), stored episodes" $PY -I $S5/readout_s5.py $S5/cs3_ref/$F $PF $MS/readout_cs3_$F \
    && A=cs3 B=s5 TITLE="# lab27 step 5 minus cs3 on $D" $PY -I $S5/pair_s5.py $MS/readout_cs3_$F.json $MS/readout_s5_$F.json $MS/pair_s5_cs3_$F \
    && echo "TABLE $MS/pair_s5_cs3_$F.md"
done
