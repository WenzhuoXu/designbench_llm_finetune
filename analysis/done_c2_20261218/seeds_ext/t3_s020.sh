#!/bin/bash
# T3 tables on seeds 0-20 (coordinator 12-29, after the drc T3 block 9-11): seeds 0-11 from drc, seeds 12-20 from Orchard
# stage 98zz_t3s1220_9b (Drive copy gdrive:dopt_backup/orchard/project/dopt_b1_9b/seeds_ext, md5 list
# MD5_T3_s12-20.txt = Orchard source md5 861ad01e). CPU only; starts once k_rule_T3_s0-11.json exists and neither
# seeds_ext_alt.sh nor cap_t3.sh is running (GPU 4 flow ended), so no driver can see the added files.
#  1. copies the 180 Orchard episodes (cp -n) into the drc episode dirs of each line; md5 checked after the copy
#  2. first prompts equal across both lines and seeds 0-20 (ctx0.py, as after every block)
#  3. line + pair3 tables: seeds 0-11/0-2/3-11 and 0-20/0-2/3-20 (tables_ext.sh), k rule on 0-20 (k_rule.py)
#  4. finished pair: fin_t3_ext.sh per 3-seed block 9-11, 12-14, 15-17, 18-20 (last one joins seeds 0-20 and 3-20)
# Every table rescores all episodes on data/T3.jsonl (sha256 10261468).
set -uo pipefail
D=/storage/wxu/done_c2; C=$D/code; X=$D/seeds_ext; O=$X/orchard_T3_s1220
LOG=$X/RUN_LOG_T3_s020.txt
log() { echo "$(date '+%F %T') [t3 0-20] $*" | tee -a $LOG; }
until [ -s $X/krule/k_rule_T3_s0-11.json ] && ! pgrep -f seeds_ext_alt.sh >/dev/null && ! pgrep -f cap_t3.sh >/dev/null; do sleep 120; done
log "start: T3 block 9-11 done, GPU 4 drivers ended"
source /storage/wxu/dopt/solvers/env.sh >/dev/null 2>&1; HPY=$DOPT_PY; HARN=/storage/wxu/dopt/repo/harness
[ "$(sha256sum < $D/data/T3.jsonl | cut -c1-8)" = 10261468 ] || { log "ABORT: data/T3.jsonl sha256"; exit 2; }
[ "$(md5sum < $O/MD5_T3_s12-20.txt | cut -c1-8)" = 861ad01e ] || { log "ABORT: md5 list differs from the Orchard source"; exit 2; }
EC=$X/meas_cs3_T3/runs/sft/episodes_T3/cs3_qwen35_9b
EF=$X/meas_fcr1g17_T3/runs/episodes_T3/fcr1_qwen35_9b_g17
for L in "$EC|meas_cs3_T3/runs/sft/episodes_T3/cs3_qwen35_9b" "$EF|meas_fcr1g17_T3/runs/episodes_T3/fcr1_qwen35_9b_g17"; do
  dst=${L%%|*}; src=$O/${L#*|}
  [ $(ls $src/*.jsonl | wc -l) -eq 90 ] || { log "ABORT: $src count"; exit 3; }
  cp -n -p $src/*.jsonl $dst/
  n=$(ls $dst/*.jsonl | wc -l); [ $n -eq 210 ] || { log "ABORT: $dst has $n episodes, not 210"; exit 3; }
done
(cd $X && md5sum -c --quiet $O/MD5_T3_s12-20.txt) || { log "ABORT: md5 of the copied episodes"; exit 3; }
log "Orchard seeds 12-20 in place: 90 + 90 episodes, md5 180/180 = list; 210 episodes per line"
$HPY $C/ctx0.py $EC $EF > $X/logs/ctx0_T3_21.txt 2>&1 || { log "ABORT: first prompts differ ($(tail -1 $X/logs/ctx0_T3_21.txt))"; exit 10; }
log "$(tail -1 $X/logs/ctx0_T3_21.txt)"
bash $C/tables_ext.sh T3 11 > $X/logs/tables_T3_11.log 2>&1 || { log "ABORT: tables 0-11"; exit 4; }
bash $C/tables_ext.sh T3 20 > $X/logs/tables_T3_20.log 2>&1 || { log "ABORT: tables 0-20"; exit 4; }
log "line + pair3 tables written: seeds 0-11, 0-2, 3-11, 0-20, 3-20"
OUT=$X/krule/k_rule_T3_s0-20.json
cd $D && PYTHONPATH=$C:$HARN $HPY $C/k_rule.py $D/data/T3.jsonl $EF $EC 999 0-20 > $OUT.tmp 2> $X/logs/k_rule_T3_21.err \
  || { log "ABORT: k_rule 0-20 ($(tail -1 $X/logs/k_rule_T3_21.err))"; rm -f $OUT.tmp; exit 5; }
mv $OUT.tmp $OUT
log "k on seeds 0-20: $($HPY -c "import json,math; j=json.load(open('$OUT')); print('pairs', j['pairs_used'], 'mean d', j['mean_diff'], 's_b2 %.5f s_w2 %.5f' % (j['s_b2'], j['s_w2']), 'k', math.ceil(j['s_w2']/j['s_b2']) if j['s_b2']>0 else 'none', 'k_rule field', j['k_rule'])")"
for b in "9 11" "12 14" "15 17" "18 20"; do
  bash $C/fin_t3_ext.sh $b > $X/logs/fin_T3_${b// /_}.log 2>&1 || { log "ABORT: fin_t3_ext.sh $b ($(tail -1 $X/logs/fin_T3_${b// /_}.log))"; exit 6; }
  log "finished pair block $b done"
done
log "END"
