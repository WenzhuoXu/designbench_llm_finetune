#!/bin/bash
# read_d2u.sh NAME EPDIR OUT "REF REF ...": Job 4's reading of one more line on the 24 T4 training boards x seeds 0-2 (JOB1_SPEC_final.md 4.3), CPU.
# Same steps and programs as job4/chain_read.sh, everything written under OUT; Job 4's files are only read. Labels stay as Job 4 left them
# (data/T4train24_score.jsonl; its md5 is in OUT/LOG.txt): the new line's designs do not enter the labels.
# NAME=d2u, EPDIR = the copy of d2u_eval/meas_tr24/runs/sft/episodes_T4/<method> from Drive.
set -uo pipefail
NM=$1; EP=$2; O=$3; REFS=$4
D=/storage/wxu/done_c2; C=$D/code; J=$D/rev1229/job4; T=$J/tables
mkdir -p $O/fin; cd $O
log() { echo "$(date '+%F %T') [$NM tr24] $*" | tee -a $O/LOG.txt; }
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 WORKERS=${WORKERS:-4}
source /storage/wxu/dopt/solvers/env.sh >/dev/null 2>&1; HPY=$DOPT_PY
declare -A METH=([fcr1g17]=fcr1_qwen35_9b_g17 [mpr1]=mpr1_qwen35_9b_s72 [cs3]=cs3_qwen35_9b [base27b]=base_qwen38)
n=$(ls $EP/*__s[012].jsonl 2>/dev/null | wc -l); [ "$n" = 72 ] || { log "ABORT: $n of 72 episodes in $EP"; exit 3; }
PF=$O/T4train24_score.jsonl; [ -s $PF ] || cp $J/data/T4train24_score.jsonl $PF
log "start: $EP; scoring file md5 $(md5sum < $PF | cut -c1-8); references $REFS"
python3 /storage/wxu/dopt/t4rev/finn/leaders.py T4 $EP $O/leaders_$NM.json > $O/leaders.log 2>&1 || { log "ABORT leaders"; exit 4; }
( cd /storage/wxu/dopt/t4rev && PYTHONPATH=harness:../fin_t4 nice -n 10 ./env/bin/python $C/fin_c2_t3t4.py T4 $J/data/T4train24_run.jsonl $O/leaders_$NM.json $O/fin $NM > $O/fin.log 2>&1 ) || { log "ABORT finisher"; exit 5; }
( cd $J && PYTHONPATH=/storage/wxu/dopt/repo/harness python3 $C/score_c2.py T4 $PF $O/leaders_$NM.json $O/fin $NM $O/score_$NM.json > $O/score_$NM.out 2>&1 ) || { log "ABORT score_c2"; exit 8; }
L="--line $NM=$EP=$O/score_$NM.json"; PR=""
for R in $REFS; do
  # references re-scored on the same scoring file, from their stored leaders and finished designs
  ( cd $J && PYTHONPATH=/storage/wxu/dopt/repo/harness python3 $C/score_c2.py T4 $PF fin/leaders/T4_$R.json fin/T4 $R $O/score_$R.json > $O/score_$R.out 2>&1 ) || { log "ABORT score_c2 $R"; exit 8; }
  L="$L --line $R=$J/meas_$R/runs/episodes_T4/${METH[$R]}=$O/score_$R.json"; PR="$PR --pair $NM:$R"
done
( cd $D && PYTHONPATH=code/pair3k:code:/storage/wxu/dopt/repo/harness nice -n 10 $HPY $J/read_job4.py --problems $PF --boards $J/data/boards.json $L $PR --out $O/read_$NM > $O/read.log 2>&1 ) \
  || { log "ABORT read ($(tail -2 $O/read.log | tr '\n' ' ' | cut -c1-300))"; exit 9; }
log "END: $O/read_$NM.md"
