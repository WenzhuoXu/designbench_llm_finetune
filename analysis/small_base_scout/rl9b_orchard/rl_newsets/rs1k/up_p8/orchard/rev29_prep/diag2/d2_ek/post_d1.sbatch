#!/bin/bash
#SBATCH -J post_@A@
#SBATCH -p general
#SBATCH -N1 -n1 -c 32
#SBATCH --mem=96G
#SBATCH -t 12:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
# CPU work after eval_d1.sh (D1_EVD, D1_N, D1_ARM, D1_FAMS with + between names): finished T4 S_40 (v4.2 scorer) against fcr1g17 and cs3 on seeds 0-8 and tlc17b on 0-2,
# the reading (tables/READING_@A@.{json,md}), then the replay check of every episode (meas/runs/sft/verify_<F>.json), Drive copy.
set -uo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; H=$R9/harness_rs1; X=$R9/@A@_ek; E=$D1_EVD; T=/tmp/post_@A@_$SLURM_JOB_ID; mkdir -p $T/agf; trap 'rm -rf $T' EXIT
FAMS=${D1_FAMS//+/ }; LOG=$E/POST_LOG.txt; L=$R9/t4d1_score/t4rev/finn/t4d1
log() { echo "$(date '+%F %T') [post @A@] $*" | tee -a $LOG; }
(cd $X && md5sum -c --quiet MD5_stage.txt) || { log "ABORT: $X fails MD5_stage.txt"; exit 3; }
log "start, job $SLURM_JOB_ID, families $FAMS"
case " $FAMS " in *" T4 "*)
  export SCD=$R9/t4d1_score WORKERS=$SLURM_CPUS_ON_NODE; EP=$E/meas/runs/sft/episodes_T4/$D1_ARM
  for ref in fcr1g17x9 cs3x9 tlc17bg112; do
    if bash $R9/t4d1_prep/score_t4d1.sh @A@g$D1_N "$EP/*.jsonl" $ref > $E/logs/score_@A@_vs_$ref.log 2>&1; then
      cp $SCD/tables/score_@A@g${D1_N}_vs_$ref.md $L/score_@A@g$D1_N.json $E/tables/; log "TABLE $E/tables/score_@A@g${D1_N}_vs_$ref.md"
    else log "T4 scorer against $ref failed ($(tail -1 $E/logs/score_@A@_vs_$ref.log | cut -c1-300))"; fi
  done ;;
esac
( source $W/dopt/solvers/env.sh; source $W/dopt/solvers/env_pinned.sh; PYTHONPATH=$H PYTHONNOUSERSITE=1 $DOPT_PY $X/read_d1.py $L $E/tables @A@ $D1_N ) > $E/tables/READING_@A@.md.tmp 2> $E/logs/read_d1.err \
  && mv $E/tables/READING_@A@.md.tmp $E/tables/READING_@A@.md && log "reading: $E/tables/READING_@A@.md" || log "reading failed ($(tail -1 $E/logs/read_d1.err | cut -c1-300))"
~/bin/gbk.sh $E orchard/project/dopt_b1_9b/$(basename $E) keep 2>&1 | tail -1
export DOPT_CODE=$H; source $W/dopt/solvers/env.sh; source $W/dopt/solvers/env_pinned.sh
export DOPT_CODE=$H PYTHONPATH=$H DOPT_AGFEAS=$R9/lab27/t1w/stack/agfeas AGF_TMP=$T/agf TMPDIR=$T OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore
pf() { case $1 in T2pub) echo $R9/lab27/step5/data/T2pub_v1_heldout_lab.jsonl;; *) echo $R9/rs1_prep/heldout/$1.jsonl;; esac; }
rc=0
for F in $(for F in $FAMS; do [ $F = T1pub ] || echo $F; done) $(case " $FAMS " in *" T1pub "*) echo T1pub;; esac); do
  V=$E/meas/runs/sft/verify_$F.json; [ -s $V ] && continue
  $DOPT_PY -m dopt.cli verify --episodes $E/meas/runs/sft/episodes_$F --problems $(pf $F) --workers $SLURM_CPUS_ON_NODE --out $V.tmp > $E/logs/verify_$F.log 2>&1 && mv $V.tmp $V || rc=1
  log "$F replay: $(head -c 160 $V 2>/dev/null | tr -d '\n')"
done
V=$E/meas_tr24/runs/sft/verify_T4.json      # the 24 T4 training boards of Job 4
if [ -d $E/meas_tr24/runs/sft/episodes_T4 ] && [ ! -s $V ]; then
  $DOPT_PY -m dopt.cli verify --episodes $E/meas_tr24/runs/sft/episodes_T4 --problems $X/data/T4train24_run.jsonl --workers $SLURM_CPUS_ON_NODE --out $V.tmp > $E/logs/verify_tr24.log 2>&1 && mv $V.tmp $V || rc=1
  log "T4 training boards replay: $(head -c 160 $V 2>/dev/null | tr -d '\n')"
fi
~/bin/gbk.sh $E orchard/project/dopt_b1_9b/$(basename $E) keep 2>&1 | tail -1
log "END rc=$rc"; exit $rc
