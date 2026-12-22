#!/bin/bash
# cbd1 Stream 2 install (new files only, temp name + mv, CR stripped). Part 1 (now): body run_s2_orch.sh, code/s2_collect.py,
# gate stages/98v3_cbd1s2_27b.sh (98v2's gate with X = cbd1_s2, B = run_s2_orch.sh); the gate waits for cbd1_s2/GO.
# Part 2 (go): the starts of cbd1_build/s2 (s2_prep.py) copied in, halves by alternation, code/MD5SUMS_s2, then GO.
# usage: install_s2.sh stage | go
set -euo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; D=$R9/cbd1_s2; U=$R9/cbd1_build; S=$W/dopt_sft/stages
put() { tr -d '\r' < "$1" > "$2.new" && mv "$2.new" "$2"; }
case "${1:-}" in
stage)
  [ ! -e $S/98v3_cbd1s2_27b.sh ] || { echo "stage exists"; exit 2; }
  mkdir -p $D/code $D/s2/logs $D/up
  put $U/s2_collect.py $D/code/s2_collect.py
  put $U/run_s2_orch.sh $D/run_s2_orch.sh && chmod 755 $D/run_s2_orch.sh && bash -n $D/run_s2_orch.sh
  sed -e 's#^X=$R9/cbd1_s1$#X=$R9/cbd1_s2#' -e 's#^B=$X/run_s1_orch2.sh$#B=$X/run_s2_orch.sh#' \
      -e 's#^ME=98v2_cbd1s1_27b$#ME=98v3_cbd1s2_27b#' -e 's#cbd1_s1/STOP#cbd1_s2/STOP#g' \
      -e '2i # 98v3_cbd1s2_27b = 98v2 gate for cbd1 Stream 2 (DAgger windows, s2_collect.py): body cbd1_s2/run_s2_orch.sh; GO = starts installed.' \
      $S/98v2_cbd1s1_27b.sh > $D/98v3_cbd1s2_27b.sh
  grep -q '^X=$R9/cbd1_s2$' $D/98v3_cbd1s2_27b.sh && grep -q '^B=$X/run_s2_orch.sh$' $D/98v3_cbd1s2_27b.sh \
    && grep -q '^ME=98v3_cbd1s2_27b$' $D/98v3_cbd1s2_27b.sh
  put $D/98v3_cbd1s2_27b.sh $S/.98v3_cbd1s2_27b.sh && chmod 755 $S/.98v3_cbd1s2_27b.sh && bash -n $S/.98v3_cbd1s2_27b.sh \
    && mv $S/.98v3_cbd1s2_27b.sh $S/98v3_cbd1s2_27b.sh
  md5sum $S/98v3_cbd1s2_27b.sh $D/run_s2_orch.sh $D/code/s2_collect.py | tee $D/MD5_stage.txt
  ;;
go)
  [ ! -e $D/GO ] || { echo "GO exists"; exit 2; }
  [ -s $U/s2/roots_s2.json ] || { echo "no roots_s2.json"; exit 3; }
  rm -rf $D/starts.new && cp -r $U/s2/starts $D/starts.new && mv $D/starts.new $D/starts
  cp $U/s2/roots_s2.json $D/roots_s2.json.new && mv $D/roots_s2.json.new $D/roots_s2.json
  python3 -c "
import json; r=json.load(open('$D/roots_s2.json'))['roots']
open('$D/roots_s2_a.txt.new','w').write(''.join(x['root_id']+'\n' for x in r[0::2]))
open('$D/roots_s2_b.txt.new','w').write(''.join(x['root_id']+'\n' for x in r[1::2]))
print(len(r), 'starts')"
  mv $D/roots_s2_a.txt.new $D/roots_s2_a.txt && mv $D/roots_s2_b.txt.new $D/roots_s2_b.txt
  (cd $D/code && md5sum s2_collect.py ../roots_s2.json ../run_s2_orch.sh ../roots_s2_a.txt ../roots_s2_b.txt \
     > MD5SUMS_s2.tmp && mv MD5SUMS_s2.tmp MD5SUMS_s2 && md5sum -c --quiet MD5SUMS_s2) && echo "MD5SUMS_s2 ok"
  grep -l $'\r' $D/run_s2_orch.sh $D/code/s2_collect.py $S/98v3_cbd1s2_27b.sh && { echo "CR FOUND"; exit 4; } || echo "no CR"
  echo "$(date '+%F %T') Stream 2 starts installed: $(wc -l < $D/roots_s2_a.txt) + $(wc -l < $D/roots_s2_b.txt)" > $D/GO.new
  mv $D/GO.new $D/GO
  cat $D/GO
  ;;
*) echo "usage: install_s2.sh stage | go"; exit 1 ;;
esac
