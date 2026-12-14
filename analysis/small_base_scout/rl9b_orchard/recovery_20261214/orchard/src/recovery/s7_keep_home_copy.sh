#!/bin/bash
# Recovery 12-14: when stage 94 has written lab27/step7/work/TRAIN_DONE, a copy of work/keep (final adapter + reports)
# goes to $HOME/dopt_stack/backup/lab27s7_keep, so the step-7 model also survives a sweep of /project/community while
# the Drive authorisation is expired. Reads the run directory only. Skipped when keep/ is over 1500 MB.
set -uo pipefail
W=/project/community/wxu2; T=$W/dopt_b1_9b/lab27/step7/work; HS=$HOME/dopt_stack; DS=$W/dopt_sft/stages
log() { echo "=== $(date '+%F %T') [s7 keep copy] $*" | tee -a $HS/RECOVERY_LOG.txt; }
while [ ! -e $T/TRAIN_DONE ]; do
  [ -e $DS/94_lab27s7_train_9b.failed ] && { log "stage 94 failed: nothing copied"; exit 0; }
  sleep 120
done
for i in $(seq 1 30); do [ -s $T/keep/final/adapter_model.safetensors ] && [ -s $T/keep/SHA1SUMS ] && break; sleep 60; done
[ -s $T/keep/final/adapter_model.safetensors ] || { log "keep/final missing after TRAIN_DONE: nothing copied"; exit 0; }
sleep 120
MB=$(du -sm $T/keep | cut -f1)
[ "$MB" -le 1500 ] || { log "keep/ is $MB MB: not copied to \$HOME"; exit 0; }
D=$HS/backup/lab27s7_keep
rm -rf $D.tmp && cp -r $T/keep $D.tmp && [ "$(sha1sum < $D.tmp/final/adapter_model.safetensors)" = "$(sha1sum < $T/keep/final/adapter_model.safetensors)" ] \
  && [ ! -e $D ] && mv $D.tmp $D && log "copied keep/ ($MB MB) to $D; adapter sha1 $(sha1sum < $D/final/adapter_model.safetensors | cut -c1-40)" \
  || log "copy to $D failed or $D exists"
