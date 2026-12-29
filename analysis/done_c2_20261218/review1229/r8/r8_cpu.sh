#!/bin/bash
# Review 12-29 round 8, Tasks 8.5 / 8.6 (drc CPU part). Run as `nice -n 19 bash r8_cpu.sh`: drc's spare CPU is held by
# another user's nice-19 work, so at nice 19 these finishes share only that and never take cycles from Job 4 (nice 0).
# Finishers and scoring are the stored criterion-2 ones, unchanged (fin_drc_ext.sh: leaders.py -> fin_c2_t3t4.py in the
# adopted environments -> score_c2.py), the same environment as the stored seeds 0-2 finishes.
#  1. base 9B pairs on T3 / T4 from the stored seeds 0-2 tables (fcr1g17 - 9b, cs3 - 9b)
#  2. T2pub leaders of the stored seeds 3-5 episodes of cs3 and fcr1g17 (finished on trace CPU by run_c2_fd.sh)
#  3. T4 finishes of cs3 / fcr1g17 seeds 3-5 and 6-8; joined with the stored seeds 0-2 tables; paired on 0-8 and 3-8
#  4. cs4 T4 and T3 finishes, seeds 0-2; cs4 paired with cs3 and fcr1g17
set -uo pipefail
D=/storage/wxu/done_c2; X=$D/seeds_ext; C=$D/code; O=$D/rev1229/r8; mkdir -p $O $X/tables
log() { echo "$(date '+%F %T') [r8] $*" | tee -a $O/R8_LOG.txt; }
cd $D
log "start; nice $(nice)"

# 1
for F in T3 T4; do
  python3 $C/paired_c2.py data/$F.jsonl $O/paired_${F}_9b_s0-2.json \
    "fcr1g17-9b=tables/${F}_fcr1g17.json-tables/${F}_9b.json" "cs3-9b=tables/${F}_cs3.json-tables/${F}_9b.json" \
    > $O/paired_${F}_9b_s0-2.out 2>&1
  log "9b pairs $F rc $?"
done

# 2
declare -A T2=([cs3]=$X/meas_cs3_T2pub/runs/sft/episodes_T2pub/cs3_qwen35_9b
               [fcr1g17]=$X/meas_fcr1g17_T2pub/runs/episodes_T2pub/fcr1_qwen35_9b_g17)
for L in cs3 fcr1g17; do
  E=$O/episodes_T2pub_${L}_s35; mkdir -p $E
  for k in 3 4 5; do cp -p ${T2[$L]}/*__s$k.jsonl $E/; done
  [ $(ls $E/*.jsonl | wc -l) -eq 30 ] || { log "ABORT: $E count"; exit 3; }
  python3 /storage/wxu/dopt/t4rev/finn/leaders.py T2pub $E $O/T2pub_${L}_s35.json >> $O/leaders_T2pub.out 2>&1
  log "T2pub leaders $L s35 rc $?"
done

# 3
declare -A T4=([cs3]=$X/meas_cs3_T4/runs/sft/episodes_T4/cs3_qwen35_9b
               [fcr1g17]=$X/meas_fcr1g17_T4/runs/episodes_T4/fcr1_qwen35_9b_g17)
for S in 35 68; do
  for L in cs3 fcr1g17; do
    E=$D/meas_${L}_s$S/episodes_T4; mkdir -p $E
    for k in $(seq ${S:0:1} ${S:1:1}); do cp -p ${T4[$L]}/*__s$k.jsonl $E/; done
    [ $(ls $E/*.jsonl | wc -l) -eq 30 ] || { log "ABORT: $E count"; exit 3; }
    WORKERS=4 bash $C/fin_drc_ext.sh ${L}_s$S T4 >> $O/fin_T4.out 2>&1
    log "T4 finish ${L}_s$S: $(tail -1 $O/fin_T4.out)"
  done
done
python3 - <<'PY' >> $O/join_T4.out 2>&1
import json
for L in ("cs3", "fcr1g17"):
    for lo, files in ((0, ["tables/T4_%s.json" % L]), (3, [])):
        files = files + ["tables/T4_%s_s35.json" % L, "tables/T4_%s_s68.json" % L]
        eps, seen = [], set()
        for f in files:
            for e in json.load(open(f))["episodes"]:
                k = (e["problem_id"], e["seed"]); assert k not in seen, (f, k); seen.add(k); eps.append(e)
        assert len(eps) == 10 * (9 - lo), (L, lo, len(eps))
        json.dump({"summary": {"joined": files}, "episodes": eps},
                  open("seeds_ext/tables/T4_%s_s%dto8.json" % (L, lo), "w"), indent=1)
        print(L, lo, len(eps))
PY
log "T4 join rc $?"
for R in 0 3; do
  python3 $C/paired_c2.py data/T4.jsonl $X/tables/paired_T4_fin_s$R-8.json \
    "fcr1g17-cs3=seeds_ext/tables/T4_fcr1g17_s${R}to8.json-seeds_ext/tables/T4_cs3_s${R}to8.json" \
    > $X/tables/paired_T4_fin_s$R-8.out 2>&1
  log "T4 pair seeds $R-8 rc $?"
done

# 4
for F in T4 T3; do
  E=$D/meas_cs4/episodes_$F; mkdir -p $E
  cp -p $D/rev1229/cs4_sft/episodes_$F/cs4_qwen35_9b_ft1/*.jsonl $E/
done
WORKERS=4 bash $C/fin_drc_ext.sh cs4 T4 T3 >> $O/fin_cs4.out 2>&1
log "cs4 finish: $(tail -1 $O/fin_cs4.out)"
for F in T3 T4; do
  python3 $C/paired_c2.py data/$F.jsonl $O/paired_${F}_cs4_s0-2.json \
    "cs4-cs3=tables/${F}_cs4.json-tables/${F}_cs3.json" "fcr1g17-cs4=tables/${F}_fcr1g17.json-tables/${F}_cs4.json" \
    > $O/paired_${F}_cs4_s0-2.out 2>&1
  log "cs4 pairs $F rc $?"
done
log "END"
