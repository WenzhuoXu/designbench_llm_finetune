#!/bin/bash
# Review 12-29 round 9, Task 9.7 reading as amended by round 9d (RULINGS_round9d.md Rulings 1-2; TASKS_round9.md Task 9.7), CPU, nice 19.
# Replaces ext30_read.sh (stopped while idle 12-30 00:57). Same finish, score, pair and count steps, new inputs and order:
# Phase A, the Orchard 9B lines (stage 98zz_zl3ext30_9b: fcr1g17, cs3 and, when it ran, diag2 update 40 = "d2u"):
#   wait for T4X30_DONE on Drive, run the builder's rev1229/zl3_prep/pull_zl3.sh unchanged (rclone from Drive, md5 check, READY),
#   check that every one of the 90 footers per line has failed null, then per line: leaders (t4rev/finn/leaders.py), the stored
#   T4 finisher (fin_c2_t3t4.py T4, as fin_drc_ext.sh runs it) on the design held at call 40, score_c2.py on the 30-board file
#   -> rev1229/ext30/tables/T4ext30_<line>.json; diag2's present-10 episodes (seeds 0-2), when delivered, the same on data/T4.jsonl
#   -> tables/T4p10_d2u.json. Pairs at once, without waiting for base 27B: fcr1g17 - cs3, diag2 - fcr1g17, diag2 - cs3 on the 30 boards
#   and on the 40 pooled boards (present ten at seeds 0-2 + the 30); line values; task42.py on the 30 boards. -> NINEB_DONE.
# Phase B, base 27B (ext30_t4_27b.sh on drc GPU 4, rev1229/ext30/base27b.DONE): the same finish and score, then all pairs again with
#   fcr1g17 - 27b, cs3 - 27b, diag2 - 27b added; line values; task42.py on the 30 boards with 27B added. -> READ_DONE.
# Usage (detached): bash ext30_read2.sh
set -uo pipefail
D=/storage/wxu/done_c2; C=$D/code; X=$D/rev1229/ext30; T=$X/tables; PF=$X/data/T4ext30.jsonl; P10=$D/data/T4.jsonl
Z=$D/rev1229/zl3; SRC=gdrive:dopt_backup/orchard/project/dopt_b1_9b/t4x30_eval
mkdir -p $T $X/fin/leaders $X/fin/T4 $X/fin/T4p10 $X/logs $X/task42
log() { echo "$(date '+%F %T') [ext30 read2] $*" | tee -a $X/READ_LOG.txt; }
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 WORKERS=${WORKERS:-4}
source /storage/wxu/dopt/solvers/env.sh > /dev/null 2>&1; HPY=$DOPT_PY
declare -A OLD=([fcr1g17]=tables/T4_fcr1g17.json [cs3]=tables/T4_cs3.json [base27b]=tables/T4_27b.json)
declare -A EPD    # line -> episode folder
declare -A MPAT   # line -> task42 episode pattern

footers_ok() {  # folder count: every *__s[012].jsonl ends with a footer whose failed is null, and there are count of them
  $HPY - "$1" "$2" <<'EOF'
import glob, json, os, sys
d, n = sys.argv[1], int(sys.argv[2]); fs = sorted(glob.glob(os.path.join(d, "*__s[012].jsonl"))); bad = []
for f in fs:
    foot = json.loads(open(f).read().rstrip("\n").rsplit("\n", 1)[-1])
    if foot.get("type") != "footer" or foot.get("failed"):
        bad.append(os.path.basename(f))
print(len(fs), "files,", len(bad), "without a clean footer", bad[:5]); sys.exit(0 if len(fs) == n and not bad else 1)
EOF
}
finish() {  # line tag episode_folder problem_file findir table_out
  local LN=$1 TG=$2 EP=$3 P=$4 FD=$5 OUT=$6
  nice -n 19 python3 /storage/wxu/dopt/t4rev/finn/leaders.py T4 $EP $X/fin/leaders/T4_$TG.json || { log "ABORT leaders $LN"; exit 4; }
  ( cd /storage/wxu/dopt/t4rev && PYTHONPATH=harness:../fin_t4 nice -n 19 ./env/bin/python $C/fin_c2_t3t4.py T4 $P \
      $X/fin/leaders/T4_$TG.json $FD $TG > $X/logs/fin_$TG.log 2>&1 ) || { log "ABORT finisher $LN"; exit 5; }
  log "$LN finisher done ($(find $FD -name "${TG}__*.json" | wc -l) files)"
  ( cd $X && PYTHONPATH=/storage/wxu/dopt/repo/harness nice -n 19 python3 $C/score_c2.py T4 $P fin/leaders/T4_$TG.json $FD $TG \
      $OUT > $OUT.score.out 2>&1 ) || { log "ABORT score_c2 $LN"; exit 6; }
  log "$LN scored: $(grep -o '"q40_fin": [0-9.]*' $OUT | head -1)"
}
join40() {  # line present10_table -> tables/T4_40_<line>.json (seeds 0-2)
  $HPY - $X "$1" "$2" <<'PY' >> $X/logs/join.out 2>&1 || { log "ABORT join $1"; exit 7; }
import json, sys
X, ln, old = sys.argv[1:4]
eps, seen = [], set()
for f in (old, X + "/tables/T4ext30_%s.json" % ln):
    for e in json.load(open(f))["episodes"]:
        if int(e["seed"]) > 2:
            continue
        k = (e["problem_id"], int(e["seed"])); assert k not in seen, (f, k); seen.add(k); eps.append(e)
assert len(eps) == 40 * 3, (ln, len(eps))
json.dump({"summary": {"joined": [old, "tables/T4ext30_%s.json" % ln], "seeds": "0-2"}, "episodes": eps},
          open(X + "/tables/T4_40_%s.json" % ln, "w"), indent=1)
print(ln, len(eps))
PY
}
tables() {  # suffix lines...: pairs on 30 and 40 boards for the given lines, line values
  local SUF=$1; shift; local LNS="$*" S P A pairs a b ab
  for S in ext30 40; do
    [ $S = ext30 ] && { P=$PF; A=$T/T4ext30_; } || { P=$X/data/T4_40.jsonl; A=$T/T4_40_; }
    pairs=()
    for ab in d2u:fcr1g17 d2u:cs3 fcr1g17:cs3 fcr1g17:base27b cs3:base27b d2u:base27b; do
      a=${ab%%:*}; b=${ab##*:}
      case " $LNS " in *" $a "*) ;; *) continue ;; esac; case " $LNS " in *" $b "*) ;; *) continue ;; esac
      [ -s ${A}$a.json ] && [ -s ${A}$b.json ] || continue
      pairs+=("${a/d2u/diag2}-${b/base27b/27b}=${A}$a.json-${A}$b.json")
    done
    nice -n 19 python3 $C/paired_c2.py $P $T/paired_T4_${S}_$SUF.json "${pairs[@]}" > $T/paired_T4_${S}_$SUF.out 2>&1
    log "pairs $S ($SUF): ${pairs[*]%%=*} rc $?"
    local lv=(); for a in $LNS; do [ -s ${A}$a.json ] && lv+=("${a/d2u/diag2}=${A}$a.json"); done
    nice -n 19 python3 $C/r8/r8_lines.py "${lv[@]}" > $T/lines_T4_${S}_$SUF.md 2>&1
  done
}
task42() {  # suffix lines...
  local SUF=$1; shift; local L42="" a
  for a in "$@"; do L42="$L42${L42:+;}${a/d2u/diag2}=${MPAT[$a]}=x30_$a"; done
  ( cd $D && export T42_FIN="rev1229/ext30/fin/T4/%s/%s__%s__*__s%d.json" T42_SEEDS="0 1 2" T42_LINES="$L42" \
      BOARDS="$($HPY -c "import json; print(' '.join(json.loads(l)['problem_id'] for l in open('$PF') if l.strip()))")" \
      T42_TITLE="Task 4.2 counts, T4 held-out extension, first 30 boards, seeds 0-2 ($SUF)" && \
    nice -n 19 env PYTHONPATH=code/pair3k:code:/storage/wxu/dopt/repo/harness $HPY $C/r9/task42.py $PF $X/task42/task42_ext30_$SUF \
      > $X/logs/task42_ext30_$SUF.log 2>&1 && nice -n 19 $HPY $C/r9/agg42.py $X/task42/task42_ext30_$SUF.json > $X/task42/agg42_ext30_$SUF.md \
      2>> $X/logs/task42_ext30_$SUF.log )
  log "task42 ext30 ($SUF) rc $?"
}
p10_d2u() {  # diag2's present-10 episodes, seeds 0-2, when delivered under rev1229/zl3/meas_d2u_p10/runs/episodes_T4/<method>/
  [ -s $T/T4_40_d2u.json ] && return 0
  local d; d=$(ls -d $Z/meas_d2u_p10/runs/episodes_T4/*/ 2>/dev/null | head -1)
  [ -n "$d" ] || { log "diag2 present-10 episodes not delivered; no 40-board diag2 pairs yet"; return 1; }
  footers_ok ${d%/} 30 >> $X/logs/footers.out || { log "ABORT: diag2 present-10 footers ($(tail -1 $X/logs/footers.out))"; exit 9; }
  finish d2u_p10 p10_d2u ${d%/} $P10 $X/fin/T4p10 $T/T4p10_d2u.json
  join40 d2u $T/T4p10_d2u.json
}

# ---- Phase A: the Orchard 9B lines
log "waiting for $SRC/T4X30_DONE"
until timeout 120 rclone lsf "$SRC/T4X30_DONE" --contimeout 20s 2>/dev/null | grep -q T4X30_DONE; do sleep 600; done
for try in 1 2 3 4 5 6; do
  bash $D/rev1229/zl3_prep/pull_zl3.sh > $X/logs/pull_zl3.$try.out 2>&1 && break
  log "pull_zl3.sh try $try: $(tail -1 $X/logs/pull_zl3.$try.out)"; [ $try = 6 ] && { log "ABORT: pull_zl3.sh failed 6 times"; exit 3; }
  sleep 1800
done
log "pulled: $(tr '\n' ';' < $Z/READY)"
NINEB=""
while read -r LN M N; do
  [ "$N" = 90 ] || { log "ABORT: $LN has $N episodes"; exit 3; }
  EPD[$LN]=$Z/meas_$LN/runs/episodes_T4/$M; MPAT[$LN]=rev1229/zl3/meas_$LN/runs/episodes_T4/$M/%s__s%d.jsonl
  footers_ok ${EPD[$LN]} 90 >> $X/logs/footers.out || { log "ABORT: $LN footers ($(tail -1 $X/logs/footers.out))"; exit 9; }
  NINEB="$NINEB $LN"
done < $Z/READY
cd $D
cat $P10 $PF > $X/data/T4_40.jsonl
for LN in $NINEB; do
  log "$LN: reading 90 episodes from ${EPD[$LN]}"
  finish $LN x30_$LN ${EPD[$LN]} $PF $X/fin/T4 $T/T4ext30_$LN.json
  case $LN in fcr1g17|cs3) join40 $LN ${OLD[$LN]} ;; d2u) p10_d2u ;; esac
done
tables 9b $NINEB
task42 9b $NINEB
touch $X/NINEB_DONE
log "9B tables done (lines:$NINEB)"

# ---- Phase B: base 27B
log "waiting for $X/base27b.DONE"
until [ -f $X/base27b.DONE ]; do sleep 300; done
EPD[base27b]=$X/meas_base27b/runs/episodes_T4/base_qwen38; MPAT[base27b]=rev1229/ext30/meas_base27b/runs/episodes_T4/base_qwen38/%s__s%d.jsonl
footers_ok ${EPD[base27b]} 90 >> $X/logs/footers.out || { log "ABORT: base27b footers ($(tail -1 $X/logs/footers.out))"; exit 9; }
log "base27b: reading 90 episodes"
finish base27b x30_base27b ${EPD[base27b]} $PF $X/fin/T4 $T/T4ext30_base27b.json
join40 base27b ${OLD[base27b]}
case " $NINEB " in *" d2u "*) p10_d2u ;; esac
tables all $NINEB base27b
task42 all $NINEB base27b
touch $X/READ_DONE
log "END"
