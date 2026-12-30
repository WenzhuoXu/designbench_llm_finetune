#!/bin/bash
# run_exp12.sh: Task 10.14 parts (1), (2) and the C7 reference file, drc, nice 19, no GPU.
set -u
C=/storage/wxu/done_c2/code/r10; STG=/storage/wxu/done_c2/rev1229/exp_cs5; mkdir -p $STG/cs5_ref
J4=/storage/wxu/done_c2/rev1229/job4
FCR=$J4/meas_fcr1g17/runs/episodes_T4/fcr1_qwen35_9b_g17
TEA=/home/wxu/dopt_9b/s5_teacher_T4
echo "$(date '+%F %T') [ref] start" >> $STG/EXPORT_LOG.txt
if [ ! -s $STG/cs5_ref/cs5_ref_T4.json ]; then
  nice -n 19 python3 -I $C/mk_cs5_ref.py $FCR $J4/data/boards.json /storage/wxu/dopt/t4rev/v42_final/train.jsonl $TEA \
    $STG/cs5_ref/cs5_ref_T4.json.tmp >> $STG/EXPORT_LOG.txt 2>&1 && mv $STG/cs5_ref/cs5_ref_T4.json.tmp $STG/cs5_ref/cs5_ref_T4.json \
    || { echo "$(date '+%F %T') [ref] ABORT" >> $STG/EXPORT_LOG.txt; exit 2; }
fi
bash $C/exp_cs5.sh fcr1g17_job4_T4 $FCR 72
bash $C/exp_cs5.sh s5_teacher_T4 $TEA 220
bash $C/exp_cs5.sh cs5_ref $STG/cs5_ref 1 '*.json'
echo "$(date '+%F %T') [run_exp12] END" >> $STG/EXPORT_LOG.txt
