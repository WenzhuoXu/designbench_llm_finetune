#!/bin/bash
# ext30_39.sh : Task 10.5 (TASKS_round10.md section B) 39-board row for the T4 held-out extension: the 40 pooled boards
#   (present ten, seeds 0-2, + the 30 new boards) without new board T4_board_0417 (.1806 from present held-out board 0091).
#   Follows ext30_read2.sh (j3917) and reads only its outputs; the board file in/T4_heldout_ext_30.jsonl is not touched.
#   Pass 9b at $X/NINEB_DONE: pairs over the 9B lines present; pass all at $X/READ_DONE: base 27B pairs added.
#   Out: tables/T4_39_<line>.json, data/T4_39.jsonl, tables/paired_T4_39_{9b,all}.{json,out}, tables/lines_T4_39_{9b,all}.md.
set -uo pipefail
D=/storage/wxu/done_c2; C=$D/code; X=${X39:-$D/rev1229/ext30}; T=$X/tables; Z=${Z39:-$D/rev1229/zl3}; DROP=T4_board_0417
log() { echo "$(date '+%F %T') [ext30 39] $*" | tee -a $X/R39_LOG.txt; }
source /storage/wxu/dopt/solvers/env.sh > /dev/null 2>&1; HPY=$DOPT_PY

cut39() {  # line: tables/T4_40_<line>.json -> tables/T4_39_<line>.json (117 episodes)
  $HPY - $X "$1" $DROP <<'PY' >> $X/logs/cut39.out 2>&1 || { log "ABORT cut39 $1"; exit 7; }
import json, sys
X, ln, drop = sys.argv[1:4]
src = X + "/tables/T4_40_%s.json" % ln
eps = [e for e in json.load(open(src))["episodes"] if e["problem_id"] != drop]
assert len(eps) == 39 * 3 and len({(e["problem_id"], int(e["seed"])) for e in eps}) == 117, (ln, len(eps))
json.dump({"summary": {"from": "tables/T4_40_%s.json" % ln, "dropped": drop, "seeds": "0-2"}, "episodes": eps},
          open(X + "/tables/T4_39_%s.json" % ln, "w"), indent=1)
print(ln, len(eps))
PY
}
pass39() {  # suffix lines...
  local SUF=$1; shift; local LNS="" a b ab pairs=() lv=()
  for a in "$@"; do [ -s $T/T4_40_$a.json ] && { cut39 $a; LNS="$LNS $a"; }; done
  for ab in d2u:fcr1g17 d2u:cs3 fcr1g17:cs3 fcr1g17:base27b cs3:base27b d2u:base27b; do
    a=${ab%%:*}; b=${ab##*:}
    case " $LNS " in *" $a "*) ;; *) continue ;; esac; case " $LNS " in *" $b "*) ;; *) continue ;; esac
    pairs+=("${a/d2u/diag2}-${b/base27b/27b}=$T/T4_39_$a.json-$T/T4_39_$b.json")
  done
  nice -n 19 python3 $C/paired_c2.py $X/data/T4_39.jsonl $T/paired_T4_39_$SUF.json "${pairs[@]}" > $T/paired_T4_39_$SUF.out 2>&1
  log "pairs 39 ($SUF): ${pairs[*]%%=*} rc $?"
  for a in $LNS; do lv+=("${a/d2u/diag2}=$T/T4_39_$a.json"); done
  nice -n 19 python3 $C/r8/r8_lines.py "${lv[@]}" > $T/lines_T4_39_$SUF.md 2>&1
}

log "waiting for $X/NINEB_DONE"
until [ -f $X/NINEB_DONE ]; do sleep 300; done
grep -v "\"$DROP\"" $X/data/T4_40.jsonl > $X/data/T4_39.jsonl
[ "$(grep -c . $X/data/T4_39.jsonl)" = 39 ] || { log "ABORT: T4_39.jsonl has $(grep -c . $X/data/T4_39.jsonl) boards"; exit 3; }
NINEB=$(awk '{printf " %s", $1}' $Z/READY)
pass39 9b $NINEB
log "9B 39-board row done (lines:$NINEB)"
log "waiting for $X/READ_DONE"
until [ -f $X/READ_DONE ]; do sleep 300; done
pass39 all $NINEB base27b
touch $X/R39_DONE
log "END"
