#!/bin/bash
# Deletes the four merged model copies no queued or running stage reads (coordinator 12-13: regenerable items).
# Each is merged_run3 (kept: dx45 reads it) + one LoRA adapter; it is removed only when
#  (1) the adapter file named in its MERGE.json is present with that sha1, and
#  (2) the tarball holding those adapters (code_adapters_20261213.tar) passed gbk's md5 check on Drive and lists the adapter.
# Regenerate: merge_sft_adapter.py --base merged_run3 --adapter <adapter> --out <dir> (rl9beval_orch/drc/rl9beval/src).
set -uo pipefail
R9=/project/community/wxu2/dopt_b1_9b; O=$HOME/bk_b19b_20261213; LST=$O/code_adapters_20261213.list
log() { echo "$(date '+%F %T') $*" | tee -a $O/DEL.txt; }
grep -qE "DONE .*code_adapters_20261213\.tar .*check=ok" $O/LOG.txt || { log "ABORT: tarball B not md5-checked on Drive"; exit 2; }
for M in $R9/merged_cap1_s20 $R9/rl9beval_orch/drc/rl9beval/merged_cap44 $R9/rl9beval_orch/drc/rl9beval/merged_cap68 $R9/rl9beval_orch/drc/rl9beval/merged_cap86; do
  [ -d $M ] || { log "absent: $M"; continue; }
  read -r A S < <(python3 -c "import json; m=json.load(open('$M/MERGE.json')); print(m['adapter'], m['adapter_sha1'])")
  s=$(sha1sum < $A/adapter_model.safetensors | cut -d' ' -f1)
  rel=${A#/project/community/wxu2/}
  if [ "$s" = "$S" ] && grep -qx "$rel/adapter_model.safetensors" $LST && grep -q "merged_run3" $M/MERGE.json; then
    sz=$(du -s --block-size=1M $M | cut -f1)
    rm -rf -- "$M" && log "deleted $M ($sz MB; adapter $rel sha1 ${S:0:12}, base merged_run3)"
  else
    log "KEPT $M: adapter sha1 ${s:0:12} vs ${S:0:12}, in tarball list: $(grep -cx "$rel/adapter_model.safetensors" $LST)"
  fi
done
log "/project/community free $(df -h /project/community | tail -1 | awk '{print $4}')"
