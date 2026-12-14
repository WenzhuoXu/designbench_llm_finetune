#!/bin/bash
# Recovery 12-14 (Orchard /project/community/wxu2 lost dopt, dopt_b1_9b, dopt_sft at 11:29-11:37): rebuild the lab27 step-6
# and step-7 T1pub rows on drc CPUs from the units stored on Drive, with the files step 6/7 used on Orchard (same md5s:
# lab27_score.py a660120a, lab27_reward.py 937b3b67, t1c_yield.py b2ce846f, build_rows_t1c.py e663c54d, pool2 pool.jsonl
# cc90a624, 09:42 train file 09e6aa46). Mirrors lab27s6_train.sh / lab27s7_train.sh steps 0-2 (runs order: Orchard units,
# then drc units). CPU only; no GPU, no server.
set -uo pipefail
source /home/wxu/dopt_9b/t1pub/coll/t1c_env.sh
R=/storage/wxu/recov_20261214; G=gdrive:dopt_backup
mkdir -p $R/run_orch/C $R/run_orch/done $R/run_drc/C $R/run_drc/done $R/rows_s5 $R/s6keep $R/tmp/agf
export AGF_TMP=$R/tmp/agf TMPDIR=$R/tmp
PF=$T/data/ord_0942/train.jsonl; SCD=/storage/wxu/lab27; BR=$C/s6up2/build_rows_t1c.py; NW=${NW:-6}
log() { echo "=== $(date '+%F %T') [recov rows] $*" | tee -a $R/LOG.txt; }
log "start (workers $NW)"
if [ ! -e $R/PULLED ]; then
  for p in orchard_t1c/C:run_orch/C orchard_t1c/done:run_orch/done drc_t1c/C:run_drc/C drc_t1c/done:run_drc/done; do
    /usr/bin/rclone copy $G/lab27/${p%%:*} $R/${p##*:} --transfers 8 -q || log "WARN: pull $p rc $?"
  done
  /usr/bin/rclone copy $G/orchard/home/lab27s5/full/work/rows $R/rows_s5 --transfers 4 -q || log "WARN: pull rows_s5"
  /usr/bin/rclone copy $G/orchard/home/lab27s6/keep $R/s6keep --exclude 'final/**' -q || log "WARN: pull s6keep"
  touch $R/PULLED
fi
log "pulled: run_orch C $(ls $R/run_orch/C | wc -l) done $(ls $R/run_orch/done | wc -l); run_drc C $(ls $R/run_drc/C | wc -l) done $(ls $R/run_drc/done | wc -l); rows_s5 $(wc -l < $R/rows_s5/rows_s5.jsonl) lines"
S5=$(sha1sum < $R/rows_s5/rows_s5.jsonl | cut -d' ' -f1)
[ "$S5" = "$(awk '$2 == "rows_s5.jsonl" {print $1}' $R/rows_s5/SHA1SUMS)" ] && log "rows_s5.jsonl sha1 $S5 = its SHA1SUMS" || { log "ABORT: rows_s5.jsonl sha1 $S5 differs from SHA1SUMS"; exit 2; }
complete() {   # states file -> file of states whose five units have a done marker and a C file; prints "units_missing states_missing kept"
  $HPY -I -c '
import json, os, sys
R, st, out = sys.argv[1], sys.argv[2], sys.argv[3]
n = ns = k = 0
with open(out, "w", encoding="utf-8", newline="") as f:
    for l in open(st, encoding="utf-8"):
        if not l.strip():
            continue
        e = json.loads(l); m = 0
        for u in ["g27_0", "g27_1"] + ([] if e.get("hzn1") else ["cs3_1", "cs3_2", "cs3_3"]):
            b = e["sid"] + "__" + u
            done = any(os.path.exists(os.path.join(R, r, "done", b + ".json")) for r in ("run_orch", "run_drc"))
            cf = any(os.path.exists(os.path.join(R, r, "C", b + ".jsonl")) for r in ("run_orch", "run_drc"))
            m += not (done and cf)
        n += m; ns += m > 0
        if m == 0:
            f.write(l); k += 1
print(n, ns, k)' $R $1 $2
}
score() {   # tag statesfile
  local O=$R/$1/score
  [ -s $O/summary.json ] && return 0
  rm -rf $O.tmp; mkdir -p $O.tmp
  ( $HPY $C/t1c_yield.py prep $2 $PF 0 $O.tmp/states_score.jsonl
    cd $H && PYTHONPATH=$H:$SCD nice -n 5 $HPY $SCD/lab27_score.py --states $O.tmp/states_score.jsonl --pool $C/pool2 \
      --runs $R/run_orch,$R/run_drc --tokenizer $M9 --out $O.tmp --workers $NW
    $HPY $C/t1c_yield.py yield $O.tmp/states_score.jsonl $O.tmp/states_scored.jsonl > $O.tmp/yield.md ) > $R/$1/score.log 2>&1 \
    || { log "ABORT: $1 score failed ($(tail -2 $R/$1/score.log | tr '\n' ' ' | cut -c1-300))"; return 4; }
  mv $O.tmp $O
  log "$1 scored: $(wc -l < $O/states_scored.jsonl) states; $(tail -1 $O/yield.md)"
}
rows() {   # tag other-rows
  local O=$R/$1
  [ -s $O/rows_t1c/t1c/rows_t1c.jsonl ] && return 0
  rm -rf $O/rows_t1c.tmp; mkdir -p $O/rows_t1c.tmp
  ( cd $H && PYTHONPATH=$H:$SCD nice -n 5 $HPY $BR --score $O/score --states $O/score/states_score.jsonl --out $O/rows_t1c.tmp/t1c \
      --tokenizer $M9 --other-rows $2 --p-rule held ) > $O/build_rows.log 2>&1 \
    || { log "ABORT: $1 row build failed ($(tail -2 $O/build_rows.log | tr '\n' ' ' | cut -c1-300))"; return 4; }
  mv $O/rows_t1c.tmp $O/rows_t1c
  log "$1 rows: $(wc -l < $O/rows_t1c/t1c/rows_t1c.jsonl) T1pub rows (sha1 $(sha1sum < $O/rows_t1c/t1c/rows_t1c.jsonl | cut -c1-12))"
}
mkdir -p $R/s6 $R/s7
read U6 M6 K6 < <(complete $C/states_t1pub_v3.jsonl $R/s6/states_done.jsonl)
read U7 M7 K7 < <(complete $C/states_rest_after375.jsonl $R/s7/states_done.jsonl)
log "units on Drive: 375 states: $K6 complete ($U6 units of $M6 states missing); 237 extra states: $K7 complete ($U7 units of $M7 states missing)"
score s7 $R/s7/states_done.jsonl & P7=$!
score s6 $R/s6/states_done.jsonl || exit 4
rows s6 $R/rows_s5/rows_s5.jsonl || exit 4
# rows_s6.jsonl = rows_s5.jsonl, then the step-6 T1pub rows four times (lab27s6_train.sh step 2)
D6=$R/s6/rows
if [ ! -s $D6/SHA1SUMS ]; then
  rm -rf $D6.tmp; mkdir -p $D6.tmp; cp -r $R/s6/rows_t1c/t1c $D6.tmp/t1c
  { cat $R/rows_s5/rows_s5.jsonl; for i in 1 2 3 4; do cat $D6.tmp/t1c/rows_t1c.jsonl; done; } > $D6.tmp/rows_s6.jsonl
  (cd $D6.tmp && sha1sum rows_s6.jsonl t1c/rows_t1c.jsonl > SHA1SUMS && awk '$2 == "rows_s5.jsonl"' $R/rows_s5/SHA1SUMS >> SHA1SUMS)
  mv $D6.tmp $D6
fi
log "rows_s6.jsonl: $(wc -l < $D6/rows_s6.jsonl) lines; SHA1SUMS rebuilt: $(tr '\n' ' ' < $D6/SHA1SUMS)"
log "SHA1SUMS of the lost step-6 run (Drive lab27s6/keep): $(tr '\n' ' ' < $R/s6keep/SHA1SUMS)"
cmp -s $D6/SHA1SUMS $R/s6keep/SHA1SUMS && log "step-6 rows IDENTICAL to the lost run's (SHA1SUMS equal)" || log "step-6 rows DIFFER from the lost run's SHA1SUMS"
wait $P7 || exit 4
rows s7 $D6/rows_s6.jsonl || exit 4
D7=$R/s7/rows
if [ ! -s $D7/SHA1SUMS ]; then
  rm -rf $D7.tmp; mkdir -p $D7.tmp; cp -r $R/s7/rows_t1c/t1c $D7.tmp/t1c
  { cat $D6/rows_s6.jsonl; for i in 1 2 3 4; do cat $D7.tmp/t1c/rows_t1c.jsonl; done; } > $D7.tmp/rows_s7.jsonl
  N6=$(wc -l < $D6/rows_s6.jsonl); NT=$(wc -l < $D7.tmp/t1c/rows_t1c.jsonl)
  (cd $D7.tmp && sha1sum rows_s7.jsonl t1c/rows_t1c.jsonl > SHA1SUMS && awk '$2 == "rows_s6.jsonl"' $D6/SHA1SUMS >> SHA1SUMS)
  echo "rows_s7.jsonl = step-6 rows_s6.jsonl lines 1-$N6 (as built), then t1c/rows_t1c.jsonl ($NT new T1pub rows) 4 times, lines $((N6 + 1))-$((N6 + 4 * NT))" > $D7.tmp/SHA1SUMS.note
  mv $D7.tmp $D7
fi
log "rows_s7.jsonl: $(wc -l < $D7/rows_s7.jsonl) lines = $(wc -l < $D6/rows_s6.jsonl) + 4 x $(wc -l < $D7/t1c/rows_t1c.jsonl); $(tr '\n' ' ' < $D7/SHA1SUMS)"
# Drive copies (md5-checked by gbk.sh)
GBK_HOST=drc ~/bin/gbk.sh $D6 recovery_20261214/lab27/step6/work/rows keep >> $R/backup.log 2>&1 && log "step-6 rows on Drive"
GBK_HOST=drc ~/bin/gbk.sh $D7 recovery_20261214/lab27/step7/work/rows keep >> $R/backup.log 2>&1 && log "step-7 rows on Drive"
for t in s6 s7; do GBK_HOST=drc ~/bin/gbk.sh $R/$t/score recovery_20261214/lab27/$t/score keep >> $R/backup.log 2>&1; done
log "score directories on Drive; end"
touch $R/ROWS_DONE
