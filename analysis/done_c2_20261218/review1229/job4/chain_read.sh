#!/bin/bash
# Job 4 reading chain (CPU, drc): as each line's DONE marker appears (run_job4.sh), in line order:
#   1. leaders (t4rev/finn/leaders.py) and the stored T4 finisher (fin_c2_t3t4.py T4, hw) on the design held at call 40;
#   2. the line's designs on the 9 stage-6 boards join the label stores (job4_labels.py collect/solve/fin/label);
#   3. scoring file = run file with the current labels of the 9 boards; score_c2.py for every finished line;
#   4. read_job4.py over the finished lines (pairs whose lines are both finished), tables/read_after_<line>.{json,md}.
# Labels of the 9 boards change as lines are added; every table names the label state it used (labels_table.json md5).
set -uo pipefail
D=/storage/wxu/done_c2; C=$D/code; J=$D/rev1229/job4; L=$J/labels; T=$J/tables
mkdir -p $T $J/fin/leaders $J/fin/T4 $J/logs
log() { echo "$(date '+%F %T') [job4 read] $*" | tee -a $J/READ_LOG.txt; }
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 WORKERS=${WORKERS:-4}
source /storage/wxu/dopt/solvers/env.sh >/dev/null 2>&1; HPY=$DOPT_PY
declare -A METH=([fcr1g17]=fcr1_qwen35_9b_g17 [mpr1]=mpr1_qwen35_9b_s72 [cs3]=cs3_qwen35_9b [base27b]=base_qwen38)
declare -A HO=([fcr1g17]="$D/seeds_ext/meas_fcr1g17_T4/runs/episodes_T4/fcr1_qwen35_9b_g17=$D/tables/T4_fcr1g17.json"
               [mpr1]="$J/mpr1_heldout_T4"
               [cs3]="$D/seeds_ext/meas_cs3_T4/runs/sft/episodes_T4/cs3_qwen35_9b=$D/tables/T4_cs3.json"
               [base27b]="$D/meas_27b/runs/episodes_T4/base_qwen38=$D/tables/T4_27b.json")
PAIRS="mpr1:fcr1g17 fcr1g17:cs3 base27b:fcr1g17"
[ -f $J/mpr1_heldout_T4/.ok ] || { /usr/bin/rclone copy gdrive:dopt_backup/xfer_rev1229/mpr1_heldout_T4 $J/mpr1_heldout_T4 && \
  /usr/bin/rclone check gdrive:dopt_backup/xfer_rev1229/mpr1_heldout_T4 $J/mpr1_heldout_T4 --one-way && touch $J/mpr1_heldout_T4/.ok; } || { log "ABORT mpr1 held-out copy"; exit 2; }
LBL="env/bin/python $J/job4_labels.py $J/src/t4train_added9_headers.jsonl $L"
while pgrep -u wxu -f "job4_labels.py .* (solve|fin|collect|label)" > /dev/null; do sleep 60; done   # label pass 1
[ -s $L/labels_table.json ] || { log "ABORT: label pass 1 did not finish"; exit 3; }
log "label pass 1 done: $(md5sum < $L/labels_table.json | cut -c1-8)"
DONE_LINES=""
for LN in fcr1g17 mpr1 cs3 base27b; do
  until [ -f $J/$LN.DONE ]; do sleep 120; done
  EP=$J/meas_$LN/runs/episodes_T4/${METH[$LN]}
  log "$LN ended; reading ($(ls $EP/*__s[012].jsonl | wc -l) episodes)"
  python3 /storage/wxu/dopt/t4rev/finn/leaders.py T4 $EP $J/fin/leaders/T4_$LN.json || { log "ABORT leaders $LN"; exit 4; }
  ( cd /storage/wxu/dopt/t4rev && PYTHONPATH=harness:../fin_t4 ./env/bin/python $C/fin_c2_t3t4.py T4 $J/data/T4train24_run.jsonl \
      $J/fin/leaders/T4_$LN.json $J/fin/T4 $LN > $J/logs/fin_$LN.log 2>&1 ) || { log "ABORT finisher $LN"; exit 5; }
  log "$LN finisher done ($(find $J/fin/T4 -name "${LN}__*.json" | wc -l) files)"
  ( cd /storage/wxu/dopt/t4rev && export PYTHONPATH=/storage/wxu/dopt/t4rev:/storage/wxu/dopt/t4rev/harness:/storage/wxu/dopt/fin_t4 && \
    $LBL collect "job4_$LN=$EP/*.jsonl" && $LBL solve && $LBL fin && $LBL label ) > $J/logs/labels_$LN.log 2>&1 || { log "ABORT labels $LN"; exit 6; }
  LMD5=$(md5sum < $L/labels_table.json | cut -c1-8)
  log "labels after $LN: $LMD5 ($(grep -c . $L/labels.json) file)"
  $HPY - $J/data/T4train24_run.jsonl $L/labels.json $J/data/T4train24_score.jsonl <<'EOF' || { log "ABORT score file"; exit 7; }
import json, sys
lab = json.load(open(sys.argv[2]))
with open(sys.argv[3], "w") as o:
    for l in open(sys.argv[1]):
        r = json.loads(l)
        if "job4_better" in r["relabel"]:
            pid = r["problem_id"]
            if pid in lab:
                r["witnesses_private"]["better"] = {"objective": lab[pid]["objective"], "design": lab[pid]["design"], "source": "job4 label: " + lab[pid]["source"]}
                r["relabel"]["job4_better"] = "job4_labels.py (v4.2 label rule on the stored designs of the board)"
            else:
                r["relabel"]["job4_better"] = "no stored design below ordinary: better = ordinary (degenerate pair)"
        o.write(json.dumps(r) + "\n")
EOF
  DONE_LINES="$DONE_LINES $LN"
  LARGS=""; HARGS=""; PARGS=""
  for X in $DONE_LINES; do
    ( cd $J && PYTHONPATH=/storage/wxu/dopt/repo/harness python3 $C/score_c2.py T4 data/T4train24_score.jsonl fin/leaders/T4_$X.json fin/T4 $X \
        tables/score_$X.json > tables/score_$X.out 2>&1 ) || { log "ABORT score_c2 $X"; exit 8; }
    LARGS="$LARGS --line $X=$J/meas_$X/runs/episodes_T4/${METH[$X]}=$T/score_$X.json"; HARGS="$HARGS --heldout $X=${HO[$X]}"
  done
  for P in $PAIRS; do
    case " $DONE_LINES " in *" ${P%%:*} "*) case " $DONE_LINES " in *" ${P##*:} "*) PARGS="$PARGS --pair $P" ;; esac ;; esac
  done
  ( cd $D && PYTHONPATH=code/pair3k:code:/storage/wxu/dopt/repo/harness $HPY $J/read_job4.py --problems $J/data/T4train24_score.jsonl \
      --boards $J/data/boards.json $LARGS $HARGS $PARGS --out $T/read_after_$LN > $J/logs/read_after_$LN.log 2>&1 ) \
      || { log "ABORT read_job4 after $LN ($(tail -2 $J/logs/read_after_$LN.log | tr '\n' ' ' | cut -c1-300))"; exit 9; }
  cp $L/labels_table.json $T/labels_table_after_$LN.json
  log "tables after $LN: $T/read_after_$LN.md (labels $LMD5)"
done
log "END"
