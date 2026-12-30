#!/bin/bash
# Review 12-29, Tasks 10.18 / 10.20 R1 interim (CPU, drc, nice 19).  Reads Job 4 and the stored held-out lines; writes only
# under $O.  Members file from t1018.sh.  usage: t1020.sh TAG
set -uo pipefail
TAG=${1:?tag}
D=/storage/wxu/done_c2; C=$D/code; J=$D/rev1229/job4; O=$D/rev1229/r10/r1_$TAG; REL=rev1229/r10/r1_$TAG
[ -e $O ] && { echo "ABORT $O exists"; exit 1; }
mkdir -p $O/eps $O/fin/leaders $O/fin/T4
log() { echo "$(date '+%F %T') [r1 $TAG] $*" | tee -a $O/LOG.txt; }
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 WORKERS=${WORKERS:-4}
source /storage/wxu/dopt/solvers/env.sh >/dev/null 2>&1; HPY=$DOPT_PY
cd $D
for f in $J/meas_base27b/runs/episodes_T4/base_qwen38/*__s[012].jsonl; do ln -s $f $O/eps/; done
cp $J/data/T4train24_score.jsonl $O/T4train24_score.jsonl
log "snapshot: $(ls $O/eps | wc -l) finished base 27B episodes; labels $(md5sum < $J/labels/labels_table.json | cut -c1-8); score file $(md5sum < $O/T4train24_score.jsonl | cut -c1-8)"
fin() {  # TAG EPDIR PROBLEMS
  python3 /storage/wxu/dopt/t4rev/finn/leaders.py T4 $2 $O/fin/leaders/T4_$1.json && \
  ( cd /storage/wxu/dopt/t4rev && PYTHONPATH=harness:../fin_t4 ./env/bin/python $C/fin_c2_t3t4.py T4 $3 $O/fin/leaders/T4_$1.json $O/fin/T4 $1 > $O/fin_$1.log 2>&1 )
}
fin base27b $O/eps $J/data/T4train24_run.jsonl || { log "ABORT finisher base27b"; exit 2; }
fin mpr1h $J/mpr1_heldout_T4 $D/data/T4.jsonl || { log "ABORT finisher mpr1 held-out"; exit 3; }
log "finishes: base27b $(find $O/fin/T4 -name 'base27b__*.json' | wc -l), mpr1 held-out $(find $O/fin/T4 -name 'mpr1h__*.json' | wc -l)"
t42() {  # OUT PROBLEMS FINPATTERN LINES BOARDS SEEDS
  T42_FIN="$3" T42_LINES="$4" BOARDS="$5" T42_SEEDS="$6" PYTHONPATH=code/pair3k:code:/storage/wxu/dopt/repo/harness $HPY $C/r9/task42.py $2 $O/t42_$1 > $O/t42_$1.log 2>&1 \
    || { log "ABORT task42 $1: $(tail -1 $O/t42_$1.log)"; exit 4; }
}
ids() { $HPY -c "import json,sys; print(' '.join(json.loads(l)['problem_id'][-4:] for l in open(sys.argv[1]) if l.strip()))" $1; }
EPJ=rev1229/job4
FC=$EPJ/meas_fcr1g17/runs/episodes_T4/fcr1_qwen35_9b_g17/T4_board_%s__s%d.jsonl
MP=$EPJ/meas_mpr1/runs/episodes_T4/mpr1_qwen35_9b_s72/T4_board_%s__s%d.jsonl
CS=$EPJ/meas_cs3/runs/episodes_T4/cs3_qwen35_9b/T4_board_%s__s%d.jsonl
B27=$REL/eps/T4_board_%s__s%d.jsonl
HF=seeds_ext/meas_fcr1g17_T4/runs/episodes_T4/fcr1_qwen35_9b_g17/T4_board_%s__s%d.jsonl
HC=seeds_ext/meas_cs3_T4/runs/sft/episodes_T4/cs3_qwen35_9b/T4_board_%s__s%d.jsonl
HB=meas_27b/runs/episodes_T4/base_qwen38/T4_board_%s__s%d.jsonl
HM=$EPJ/mpr1_heldout_T4/T4_board_%s__s%d.jsonl
t42 train9b $O/T4train24_score.jsonl "$EPJ/fin/T4/T4_board_%s/%s__T4_board_%s__*__s%d.json" "fcr1g17=$FC=fcr1g17;cs3=$CS=cs3;mpr1=$MP=mpr1" "$(ids $O/T4train24_score.jsonl)" "0 1 2"
BL=""
for s in 0 1 2; do
  bs=$(ls $O/eps | sed -n "s/^T4_board_\([0-9]*\)__s$s\.jsonl$/\1/p" | tr '\n' ' ')
  [ -n "$bs" ] && { t42 train27_s$s $O/T4train24_score.jsonl "$REL/fin/T4/T4_board_%s/%s__T4_board_%s__*__s%d.json" "base27b=$B27=base27b" "$bs" "$s"; BL="$BL $O/t42_train27_s$s.json"; }
done
t42 ho $D/data/T4.jsonl "fin/T4/T4_board_%s/%s__T4_board_%s__*__s%d.json" "fcr1g17=$HF=fcr1g17;cs3=$HC=cs3;base27b=$HB=27b" "$(ids data/T4.jsonl)" "0 1 2"
t42 ho_mpr1 $D/data/T4.jsonl "$REL/fin/T4/T4_board_%s/%s__T4_board_%s__*__s%d.json" "mpr1=$HM=mpr1h" "$(ids data/T4.jsonl)" "0 1 2"
$HPY - $O "$FC" "$CS" "$MP" "$B27" "$HF" "$HC" "$HM" "$HB" $D/rev1229/r10/t1018_members/members.json $BL <<'PY'
import json, sys
O, FC, CS, MP, B, HF, HC, HM, HB, mem = sys.argv[1:11]; bl = sys.argv[11:]
t = O + "/t42_train9b.json"; h = O + "/t42_ho.json"
json.dump({"train": O + "/T4train24_score.jsonl", "heldout": "data/T4.jsonl", "members": mem, "lines": {
    "train": {"fcr1g17": {"task42": [t], "episodes": FC}, "cs3": {"task42": [t], "episodes": CS}, "mpr1": {"task42": [t], "episodes": MP}, "base27b": {"task42": bl, "episodes": B}},
    "ho": {"fcr1g17": {"task42": [h], "episodes": HF}, "cs3": {"task42": [h], "episodes": HC}, "mpr1": {"task42": [O + "/t42_ho_mpr1.json"], "episodes": HM}, "base27b": {"task42": [h], "episodes": HB}}}},
    open(O + "/config.json", "w"), indent=1)
PY
PYTHONPATH=code/pair3k:code:/storage/wxu/dopt/repo/harness $HPY $C/r10/t1020.py $O/config.json $O/tables > $O/t1020.log 2>&1 || { log "ABORT t1020.py: $(tail -3 $O/t1020.log)"; exit 5; }
log "DONE $O/tables.md"
