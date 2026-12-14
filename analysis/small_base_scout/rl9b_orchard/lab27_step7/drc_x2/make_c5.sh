#!/bin/bash
# Builds coll/t1c_drc5.sh (coordinator 12-14 10:3x: T1pub 27B collection on drc GPU 4 for the round after step 7 in a new
# list file and a new chain copy). t1c_drc.sh (md5 4d8ed75f) with the clients on the list coll/states_x2.jsonl and the pool
# coll/pool3 (the new seed-3/4 source episodes) and the input check MD5SUMS_t1c5; everything else unchanged (same run dir
# coll/run, roles, servers on 127.0.0.1, GPU-4 lock). The original is only read.
set -euo pipefail
C=/home/wxu/dopt_9b/t1pub/coll; S=$C/t1c_drc.sh; O=$C/t1c_drc5.sh
[ "$(md5sum < $S | cut -c1-8)" = 4d8ed75f ] || { echo "ABORT: $S md5"; exit 2; }
[ -e $O ] && { echo "ABORT: $O exists"; exit 1; }
sed -e '1a # COPY (12-14 10:3x, s7x/make_c5.sh): list coll/states_x2.jsonl (seed-3/4 prefixes, orders 7237..), pool coll/pool3, input check MD5SUMS_t1c5; else t1c_drc.sh unchanged.' \
    -e 's#(cd \$C \&\& md5sum -c --quiet MD5SUMS_t1c)#(cd $C \&\& md5sum -c --quiet MD5SUMS_t1c5)#' \
    -e 's#{ log "ABORT: MD5SUMS_t1c"; exit 2; }#{ log "ABORT: MD5SUMS_t1c5"; exit 2; }#' \
    -e 's#--states \$C/states_t1pub\.jsonl --pool \$C/pool #--states $C/states_x2.jsonl --pool $C/pool3 #' \
    -e 's#\[t1c drc \$ROLE gpu \$GPUS\]#[t1c drc5 $ROLE gpu $GPUS]#' \
    $S > $O.tmp
diff $S $O.tmp > $C/s7x/t1c_drc5.diff || true
grep '^>' $C/s7x/t1c_drc5.diff | cut -c1-200
n=$(grep -c '^>' $C/s7x/t1c_drc5.diff)
[ "$n" -eq 4 ] || { echo "ABORT: $n changed lines, 4 expected"; rm -f $O.tmp; exit 3; }
bash -n $O.tmp
mv $O.tmp $O
echo "t1c_drc5.sh md5 $(md5sum < $O | cut -c1-8)"
