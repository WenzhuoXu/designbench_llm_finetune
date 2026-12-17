#!/bin/bash
# imp1d (coordinator 12-16 18:35): touch imp1/STOP_REQUEST as soon as update 3's checkpoint is complete
# (ckpt_gpg/latest_checkpointed_iteration.txt >= 3 and ckpt_gpg/global_step_3 present). Polls every 20 s; never
# touches when imp1/DONE exists; exits after touching or after 3 h. Run detached on the chain node:
#   (nohup srun --overlap --jobid 187461 -n 1 -c 1 nice -n 19 bash stop_watch.sh > stop_watch.log 2>&1 < /dev/null &)
R=/project/community/wxu2/dopt_b1_9b/imp1
T_END=$(( $(date +%s) + 10800 ))
echo "=== $(date '+%F %T') [watch] on $(hostname -s); latest $(cat $R/ckpt_gpg/latest_checkpointed_iteration.txt 2>/dev/null)"
while [ $(date +%s) -lt $T_END ]; do
  N=$(tr -dc 0-9 < $R/ckpt_gpg/latest_checkpointed_iteration.txt 2>/dev/null)
  if [ -n "$N" ] && [ "$N" -ge 3 ] && [ -d $R/ckpt_gpg/global_step_3 ]; then
    if [ -e $R/DONE ]; then echo "=== $(date '+%F %T') [watch] imp1/DONE exists: STOP_REQUEST not touched"; exit 1; fi
    touch $R/STOP_REQUEST
    echo "=== $(date '+%F %T') [watch] latest_checkpointed_iteration $N: touched imp1/STOP_REQUEST"; exit 0
  fi
  sleep 20
done
echo "=== $(date '+%F %T') [watch] 3 h passed without checkpoint 3: nothing touched"; exit 2
