#!/bin/bash
# exp_cs5.sh NAME SRC N [PAT]: Task 10.14 export of one drc folder to gdrive:dopt_backup/drc/rev1229/cs5_t4/NAME.
# The files are sent unmodified from SRC (no staging copy). The source must hold exactly N files, every one matching PAT
# (default *.jsonl). MD5SUMS covers every file and is written to Drive last, after gbk.sh has copied and md5-checked the
# folder. Runs at nice 19; gbk.sh keep (the local copy stays). Log: rev1229/exp_cs5/EXPORT_LOG.txt.
set -u
NAME=$1; SRC=${2%/}; N=$3; PAT=${4:-*.jsonl}
STG=/storage/wxu/done_c2/rev1229/exp_cs5; mkdir -p $STG
REL=drc/rev1229/cs5_t4/$NAME; DST=gdrive:dopt_backup/$REL
LOG=$STG/EXPORT_LOG.txt
log() { echo "$(date '+%F %T') [$NAME] $*" | tee -a $LOG; }
[ -e $STG/$NAME.EXPORTED ] && { log "already exported, nothing done"; exit 0; }
[ -d "$SRC" ] || { log "ABORT: no $SRC"; exit 2; }
n_all=$(ls -A "$SRC" | wc -l); n_pat=$(cd "$SRC" && ls -A $PAT 2>/dev/null | wc -l)
log "source $SRC: files $n_all, matching $PAT $n_pat, expected $N"
[ "$n_all" = "$N" ] && [ "$n_pat" = "$N" ] || { log "ABORT: count"; exit 3; }
if timeout 120 rclone lsf "$DST" --contimeout 20s 2>/dev/null | grep -q .; then log "ABORT: $DST is not empty"; exit 4; fi
M=$STG/MD5SUMS_$NAME
(cd "$SRC" && nice -n 19 md5sum $PAT) > $M.tmp && mv $M.tmp $M
[ "$(wc -l < $M)" = "$N" ] || { log "ABORT: MD5SUMS lines"; exit 5; }
log "MD5SUMS $(md5sum < $M | cut -c1-8) ($N lines)"
o=$(nice -n 19 ~/bin/gbk.sh "$SRC" "$REL" keep 2>&1 | tail -1); log "folder: $o"
echo "$o" | grep -q "check=ok" || { log "ABORT: folder copy/check"; exit 6; }
o=$(nice -n 19 ~/bin/gbk.sh $M "$REL/MD5SUMS" keep 2>&1 | tail -1); log "MD5SUMS: $o"
echo "$o" | grep -q "check=ok" || { log "ABORT: MD5SUMS copy/check"; exit 7; }
nd=$(timeout 300 rclone lsf "$DST" --contimeout 20s | wc -l)
timeout 900 rclone md5sum "$DST" --contimeout 20s --exclude MD5SUMS | sort -k2 > $STG/drive_md5_$NAME.txt
if diff <(sort -k2 $M | sed 's/  */ /') <(sed 's/  */ /' $STG/drive_md5_$NAME.txt) > /dev/null; then ok=ok; else ok=DIFF; fi
log "on Drive: $nd files (expected $((N+1))), Drive md5 vs MD5SUMS: $ok"
[ "$nd" = "$((N+1))" ] && [ $ok = ok ] || { log "ABORT: Drive state"; exit 8; }
touch $STG/$NAME.EXPORTED; log "DONE $DST"
