#!/bin/bash
# lab27 step 8 (Orchard adapter 053da832) on held-out T4 v4.2 against cs3, stored episodes, CPU only (coordinator 12-15
# 09:55). Step 8's episodes were measured on drc on heldout_prelim.jsonl (ten boards, 0060 among them); Orchard's
# held-out file (rs1_prep/heldout/T4.jsonl, md5 6b967bd3) has 0108 in its place. Both scorers pair on the problems of
# Orchard's file that both sides have at every seed: 9 problems x 3 seeds (the same problem_sha on both sides).
#   1. the T4 v4.2 scorer of t4d1c2_eval/tables (t4d1_prep/score_t4d1.sh, kit t4d1_score.py): raw / final-incumbent
#      finish / best-class finished S_40 per arm and the paired table with the (a) / (b) split; start_rule_t4d1.py adds
#      the standard errors over problems and over seeds to the stage (b) line. Scorer arm lab27s8p9 (the name lab27s8
#      stays free for the full set of ten).
#   2. the three-seed paired S_B table of lab27 step 4 (t4pair3.py, as stage 98b runs it, --drop T4_board_0044), with
#      readout_s5.py / pair_s5.py per-episode readouts (feasible counts).
#   3. think budget reached per decision (rs1_genread/think_heldout.py) on the paired problems.
# Run on the chain job's node at nice 19: srun --overlap --jobid <chain job> nice -n 19 bash s8_t4_table.sh
set -uo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; P=$R9/rs1_prep; T4P=$R9/t4d1_prep
S5=$R9/lab27/step5; S4=$R9/lab27/step4; H=$R9/harness_rs1; SEED3=$R9/rl9beval_orch/drc/rl9beval/seed3
PY=$W/envs/kshot/bin/python
X=$P/start_ref/lab27s8/T4; CR=$P/start_ref/cs3/T4; PF=$P/heldout/T4.jsonl
OUT=${OUT:-$R9/lab27/step8/meas_t4}; T=$OUT/tables; mkdir -p $T $OUT/logs $OUT/common
ARM=lab27s8p9
log() { echo "$(date '+%F %T') [s8 T4 table] $*" | tee -a $OUT/LOG.txt; }
log "start on $(hostname -s), nice $(nice), WORKERS ${WORKERS:-8}; step 8 files $(ls $X/*.jsonl | wc -l), cs3 files $(ls $CR/*.jsonl | wc -l); problems $PF (md5 $(md5sum < $PF | cut -c1-8))"
# the paired problems: links to step 8's episodes of the problems Orchard's file has
for f in $X/*.jsonl; do
  pid=$(basename $f | sed 's/__s[0-9]*\.jsonl$//')
  grep -q "\"$pid\"" $PF && ln -sf $f $OUT/common/$(basename $f)
done
log "paired problems: $(ls $OUT/common | sed 's/__s.*//' | sort -u | tr '\n' ' ')($(ls $OUT/common | wc -l) episodes)"
export SCD=$R9/t4d1_score WORKERS=${WORKERS:-8}
bash $T4P/score_t4d1.sh cs3 "$CR/*.jsonl" > $OUT/logs/score_cs3.log 2>&1 || { log "ABORT: $(tail -1 $OUT/logs/score_cs3.log | cut -c1-300)"; exit 6; }
bash $T4P/score_t4d1.sh $ARM "$OUT/common/*.jsonl" cs3 > $OUT/logs/score_$ARM.log 2>&1 || { log "ABORT: $(tail -1 $OUT/logs/score_$ARM.log | cut -c1-300)"; exit 6; }
cp $SCD/tables/score_cs3.md $SCD/tables/score_${ARM}_vs_cs3.md $T/
cp $SCD/t4rev/finn/t4d1/score_$ARM.json $SCD/t4rev/finn/t4d1/pair_${ARM}_cs3.json $T/
python3 $T4P/start_rule_t4d1.py $SCD/t4rev/finn/t4d1 $ARM cs3 > $T/target_${ARM}_vs_cs3.json 2> $OUT/logs/target.err
log "TABLE $T/score_${ARM}_vs_cs3.md; target line: $(cut -c1-400 $T/target_${ARM}_vs_cs3.json)"
D="T4 v4.2 held-out (9 of Orchard's 10 problems: step 8 was measured on drc's prelim file, 0060 for 0108)"
TITLE="# lab27 step 8 (Orchard adapter 053da832) on $D, seeds 0-2, B 40, stored episodes" $PY -I $S5/readout_s5.py $OUT/common $PF $T/readout_lab27s8_T4 > $OUT/logs/readout.log 2>&1 \
  && TITLE="# cs3 on T4 v4.2 held-out (10 problems), seeds 0-2, B 40, stored episodes" $PY -I $S5/readout_s5.py $CR $PF $T/readout_cs3_T4 >> $OUT/logs/readout.log 2>&1 \
  && A=cs3 B=lab27s8 TITLE="# lab27 step 8 minus cs3 on $D" $PY -I $S5/pair_s5.py $T/readout_cs3_T4.json $T/readout_lab27s8_T4.json $T/pair_lab27s8_cs3_T4 >> $OUT/logs/readout.log 2>&1 \
  && log "TABLE $T/pair_lab27s8_cs3_T4.md" || log "readout_s5 / pair_s5 failed ($(tail -1 $OUT/logs/readout.log | cut -c1-300))"
( source $W/dopt/solvers/env.sh; source $W/dopt/solvers/env_pinned.sh
  export DOPT_CODE=$H PYTHONPATH=$S5:$S4:$H:$SEED3 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1
  $DOPT_PY $S4/t4pair3.py --ref "$CR/*__s{k}.jsonl" --arm "lab27s8=$OUT/common/*__s{k}.jsonl" --problems $PF \
    --drop T4_board_0044 --out $T/pair3_lab27s8_vs_cs3_T4 ) > $OUT/logs/pair3.log 2>&1 \
  && log "TABLE $T/pair3_lab27s8_vs_cs3_T4.md ($(tail -1 $OUT/logs/pair3.log | cut -c1-300))" || log "t4pair3.py failed ($(tail -1 $OUT/logs/pair3.log | cut -c1-300))"
python3 ~/rs1_genread/think_heldout.py "lab27s8=$OUT/common/*.jsonl" "cs3=$CR/*.jsonl" > $T/think_lab27s8_cs3_T4.txt 2> $OUT/logs/think.err
log "think budget: $(grep -E '^==|^  all' $T/think_lab27s8_cs3_T4.txt | cut -c1-90 | tr '\n' ' ')"
log "done"
