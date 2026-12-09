#!/bin/bash
# Coordinator 12-09 (V_F v4 order): the general H100 job is submitted only when it can start at once. One scheduler
# query every 120 s (sbatch --test-only with the job's own request); when the reported start is within 60 s the fit job
# is submitted; if it has not started 90 s later it is cancelled and the watch goes on. vm_prep/WATCH_STOP ends it.
R9=/project/community/wxu2/dopt_b1_9b
L=$R9/vm_data/logs/gpu_watch.log
S=$R9/vm_prep/fit_v4.sbatch
echo "$(date +%FT%T) watch start pid $$" >> $L
while [ ! -f $R9/vm_prep/WATCH_STOP ]; do
  out=$(sbatch --test-only -p general --gres=gpu:1 -c 32 --mem=200G -t 06:00:00 --wrap true 2>&1)
  st=$(echo "$out" | grep -oE 'to start at [0-9T:-]+' | awk '{print $4}')
  now=$(date +%s); ts=$(date -d "$st" +%s 2>/dev/null || echo 9999999999)
  echo "$(date +%FT%T) earliest start $st" >> $L
  if [ $((ts - now)) -le 60 ]; then
    jid=$(sbatch --parsable $S)
    echo "$(date +%FT%T) submitted $jid" >> $L
    sleep 90
    stt=$(squeue -h -j $jid -o %T)
    if [ "$stt" = "PENDING" ]; then
      scancel $jid; echo "$(date +%FT%T) $jid still pending: cancelled" >> $L
    else
      echo $jid > $R9/vm_data/fit4_jobid; echo "$(date +%FT%T) $jid $stt" >> $L; exit 0
    fi
  fi
  sleep 120
done
echo "$(date +%FT%T) WATCH_STOP" >> $L
