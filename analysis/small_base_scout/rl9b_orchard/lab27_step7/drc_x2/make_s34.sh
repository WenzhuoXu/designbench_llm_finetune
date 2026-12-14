#!/bin/bash
# Builds code_s4train/eval_s4_t1pub_train_s34.sh (coordinator 12-14 10:3x: drc GPU 4 stays on T1pub collection for the round
# after step 7; the prefix pool of seeds 1-2 has no eligible state left outside the 375 + 237, so new source episodes first):
# eval_s4_t1pub_train.sh (md5 01bdc78f, j3543) with seeds 3-4 in place of 0-2. Output dir meas_s4train_s34, which starts
# with copies of j3543's 27 finished seed-0..2 episodes so that `dopt.cli llm --seeds 5` skips them and runs seeds 3-4 only
# (18 episodes at once, CONC 18); own log, vLLM log and measure log names; waits for chain4 (pid $1) to end before taking
# the GPU-4 lock; the Drive copy is the new output dir only. The original is only read.
set -euo pipefail
T=/home/wxu/dopt_9b/t1pub; S=$T/code/eval_s4_t1pub_train.sh; O=$T/code_s4train/eval_s4_t1pub_train_s34.sh
[ "$(md5sum < $S | cut -c1-8)" = 01bdc78f ] || { echo "ABORT: $S md5"; exit 2; }
sed -e '1a # COPY (12-14 10:3x, make_s34.sh): seeds 3-4 on the 9 T1pub train circuits, output meas_s4train_s34 (seeded with copies of the 27 finished seed-0..2 episodes so --seeds 5 runs seeds 3-4 only), CONC 18; waits for drc chain4 (pid $1) to end before the GPU-4 lock; Drive copy of the new output dir only.' \
    -e 's#^W=/home/wxu/dopt_9b; T=\$W/t1pub; M=\$T/meas_s4train$#W=/home/wxu/dopt_9b; T=$W/t1pub; M=$T/meas_s4train_s34; P4=${1:?chain4 pid}#' \
    -e 's#\[s4 t1pub-train\]#[s4 t1pub-train s34]#' \
    -e 's#\$T/logs/eval_s4_t1pub_train\.log#$T/logs/eval_s4_t1pub_train_s34.log#' \
    -e 's#\$T/logs/vllm_s4_t1pub_train\.log#$T/logs/vllm_s4_t1pub_train_s34.log#g' \
    -e 's#\$T/logs/measure_s4_t1pub_train\.log#$T/logs/measure_s4_t1pub_train_s34.log#' \
    -e 's#\$T/logs/check/T1pub_train9\.out#$T/logs/check/T1pub_train9_s34.out#g' \
    -e 's#^exec 9>"\$W/gpu4.lock"$#E0=$T/meas_s4train/runs/sft/episodes_T1pub/lab27s4_qwen35_9b; E=$M/runs/sft/episodes_T1pub/lab27s4_qwen35_9b\nif [ ! -d $E ]; then mkdir -p $E.tmp \&\& cp -p $E0/*__s[012].jsonl $E.tmp/ \&\& [ $(ls $E.tmp | wc -l) -eq 27 ] \&\& mv $E.tmp $E || { log "ABORT: seed-0..2 episode copies"; exit 4; }; fi\nlog "output $M: $(ls $E | wc -l) finished seed-0..2 episodes copied from meas_s4train (skipped by --seeds 5); waiting for chain4 (pid $P4)"\nwhile kill -0 $P4 2>/dev/null; do sleep 60; done\nexec 9>"$W/gpu4.lock"#' \
    -e 's#CONC=27 SEED_PHASES=3#CONC=18 SEED_PHASES=5#' \
    -e 's#~/bin/gbk.sh \$T drc/home/dopt_9b/t1pub keep >> \$T/logs/backup_t1pub_s4train.log#~/bin/gbk.sh $M drc/home/dopt_9b/t1pub/meas_s4train_s34 keep >> $T/logs/backup_t1pub_s4train_s34.log#' \
    -e 's#&& log "t1pub backed up (gdrive:dopt_backup/drc/home/dopt_9b/t1pub)"#\&\& log "meas_s4train_s34 backed up (gdrive:dopt_backup/drc/home/dopt_9b/t1pub/meas_s4train_s34)"#' \
    $S > $O.tmp
diff $S $O.tmp > $O.diff || true
grep '^[<>]' $O.diff | cut -c1-220
n=$(grep -c '^>' $O.diff)
bash -n $O.tmp
mv $O.tmp $O
echo "changed/added lines: $n; $(md5sum < $O | cut -c1-8)"
