#!/bin/bash
# Review 12-29 round 9, Task 9.7 reading (CPU, nice 19): as each line of ext30_t4_baselines.sh ends (rev1229/ext30/<line>.DONE):
#   leaders (t4rev/finn/leaders.py), the stored T4 finisher (fin_c2_t3t4.py T4, as fin_drc_ext.sh runs it) on the design held
#   at call 40, score_c2.py on the board file -> rev1229/ext30/tables/T4ext30_<line>.json.
# After all three lines:
#   - 40-board problem file = data/T4.jsonl (present 10) + the 30 boards; joined tables = the present-10 stored seeds 0-2 tables
#     (tables/T4_fcr1g17.json, T4_cs3.json, T4_27b.json) + the 30-board tables -> tables/T4_40_<line>.json;
#   - paired_c2.py fcr1g17 - cs3, fcr1g17 - 27b, cs3 - 27b on the 30 new boards and on the 40 pooled boards (seeds 0-2);
#   - line values (r8_lines.py); task42.py on the 30 new boards, the three lines.
# Usage (detached): bash ext30_read.sh
set -uo pipefail
D=/storage/wxu/done_c2; C=$D/code; X=$D/rev1229/ext30; T=$X/tables; PF=$X/data/T4ext30.jsonl
mkdir -p $T $X/fin/leaders $X/fin/T4 $X/logs $X/task42
log() { echo "$(date '+%F %T') [ext30 read] $*" | tee -a $X/READ_LOG.txt; }
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 WORKERS=${WORKERS:-4}
source /storage/wxu/dopt/solvers/env.sh > /dev/null 2>&1; HPY=$DOPT_PY
declare -A METH=([fcr1g17]=fcr1_qwen35_9b_g17 [cs3]=cs3_qwen35_9b [base27b]=base_qwen38)
declare -A TAG=([fcr1g17]=x30_fcr1g17 [cs3]=x30_cs3 [base27b]=x30_27b)
declare -A OLD=([fcr1g17]=tables/T4_fcr1g17.json [cs3]=tables/T4_cs3.json [base27b]=tables/T4_27b.json)
for LN in fcr1g17 cs3 base27b; do
  until [ -f $X/$LN.DONE ]; do sleep 120; done
  EP=$X/meas_$LN/runs/episodes_T4/${METH[$LN]}; TG=${TAG[$LN]}
  log "$LN ended; reading ($(ls $EP/*__s[012].jsonl | wc -l) episodes)"
  nice -n 19 python3 /storage/wxu/dopt/t4rev/finn/leaders.py T4 $EP $X/fin/leaders/T4_$TG.json || { log "ABORT leaders $LN"; exit 4; }
  ( cd /storage/wxu/dopt/t4rev && PYTHONPATH=harness:../fin_t4 nice -n 19 ./env/bin/python $C/fin_c2_t3t4.py T4 $PF \
      $X/fin/leaders/T4_$TG.json $X/fin/T4 $TG > $X/logs/fin_$LN.log 2>&1 ) || { log "ABORT finisher $LN"; exit 5; }
  log "$LN finisher done ($(find $X/fin/T4 -name "${TG}__*.json" | wc -l) files)"
  ( cd $X && PYTHONPATH=/storage/wxu/dopt/repo/harness nice -n 19 python3 $C/score_c2.py T4 $PF fin/leaders/T4_$TG.json fin/T4 $TG \
      tables/T4ext30_$LN.json > tables/T4ext30_$LN.score.out 2>&1 ) || { log "ABORT score_c2 $LN"; exit 6; }
  log "$LN scored: $(grep -o '"q40_fin": [0-9.]*' $T/T4ext30_$LN.json | head -1)"
done

cd $D
cat data/T4.jsonl $PF > $X/data/T4_40.jsonl
$HPY - $X <<'PY' >> $X/logs/join.out 2>&1 || { log "ABORT join"; exit 7; }
import json, sys
X = sys.argv[1]
for ln, old in (("fcr1g17", "tables/T4_fcr1g17.json"), ("cs3", "tables/T4_cs3.json"), ("base27b", "tables/T4_27b.json")):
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
for S in ext30 40; do
  [ $S = ext30 ] && { P=$PF; A=$T/T4ext30_; } || { P=$X/data/T4_40.jsonl; A=$T/T4_40_; }
  nice -n 19 python3 $C/paired_c2.py $P $T/paired_T4_$S.json "fcr1g17-cs3=${A}fcr1g17.json-${A}cs3.json" \
    "fcr1g17-27b=${A}fcr1g17.json-${A}base27b.json" "cs3-27b=${A}cs3.json-${A}base27b.json" > $T/paired_T4_$S.out 2>&1
  log "pairs $S rc $?"
  nice -n 19 python3 $C/r8/r8_lines.py fcr1g17=${A}fcr1g17.json cs3=${A}cs3.json base27b=${A}base27b.json > $T/lines_T4_$S.md 2>&1
done
export T42_FIN="rev1229/ext30/fin/T4/%s/%s__%s__*__s%d.json" T42_SEEDS="0 1 2"
export BOARDS="$($HPY -c "import json,sys; print(' '.join(json.loads(l)['problem_id'] for l in open('$PF') if l.strip()))")"
export T42_TITLE="Task 4.2 counts, T4 held-out extension, first 30 boards, seeds 0-2"
export T42_LINES="fcr1g17=rev1229/ext30/meas_fcr1g17/runs/episodes_T4/fcr1_qwen35_9b_g17/%s__s%d.jsonl=x30_fcr1g17;cs3=rev1229/ext30/meas_cs3/runs/episodes_T4/cs3_qwen35_9b/%s__s%d.jsonl=x30_cs3;base27b=rev1229/ext30/meas_base27b/runs/episodes_T4/base_qwen38/%s__s%d.jsonl=x30_27b"
nice -n 19 env PYTHONPATH=code/pair3k:code:/storage/wxu/dopt/repo/harness $HPY $C/r9/task42.py $PF $X/task42/task42_ext30 \
  > $X/logs/task42_ext30.log 2>&1 && nice -n 19 $HPY $C/r9/agg42.py $X/task42/task42_ext30.json > $X/task42/agg42_ext30.md 2>> $X/logs/task42_ext30.log
log "task42 ext30 rc $?"
touch $X/READ_DONE
log "END"
