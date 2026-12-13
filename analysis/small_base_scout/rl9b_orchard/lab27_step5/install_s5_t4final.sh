#!/bin/bash
# Install the stage-83 change of 12-13 10:1x (coordinator: final T4 v4.2 held-out file, cs3 on T4_board_0108): the final file
# and its T4_board_0108 line into step5/data, eval_lab27s5.sh / readouts_s5.sh / measure_cs3_0108.sh from step5/.up_t4final
# (temp name + mv), then MD5SUMS_s5 rewritten over the current file set (the prelim T4 file leaves it). Runs only while
# stage 81 (round 5) is still the chain's current stage, so stage 82's MD5SUMS_s5 check never sees a half-installed set.
set -euo pipefail
W=/project/community/wxu2; S5=$W/dopt_b1_9b/lab27/step5; U=$S5/.up_t4final; V=$W/t4rev2/v42/T4; CL=$W/dopt_sft/logs/chain_185460.out
tail -1 $CL | grep -q "stage 81_lab27r5_9b START" || { echo "ABORT: chain is past stage 81 ($(tail -1 $CL))"; exit 1; }
pgrep -f "eval_lab27s5[.]sh" > /dev/null && { echo "ABORT: eval_lab27s5.sh is running"; exit 1; }
[ "$(md5sum < $V/heldout.jsonl | cut -c1-8)" = 6b967bd3 ] || { echo "ABORT: $V/heldout.jsonl is not md5 6b967bd3"; exit 1; }
sed -i 's/\r$//' $U/*.sh
cp $V/heldout.jsonl $S5/data/.T4f.tmp && mv $S5/data/.T4f.tmp $S5/data/T4_v42_heldout_final.jsonl
python3 -c "
import json, sys
L = [l for l in open(sys.argv[1]) if l.strip() and json.loads(l)['problem_id'] == 'T4_board_0108']
assert len(L) == 1, len(L)
open(sys.argv[2], 'w').write(L[0] if L[0].endswith('\n') else L[0] + '\n')" $S5/data/T4_v42_heldout_final.jsonl $S5/data/.T4f8.tmp
mv $S5/data/.T4f8.tmp $S5/data/T4_v42_heldout_final_0108.jsonl
for f in eval_lab27s5.sh readouts_s5.sh measure_cs3_0108.sh; do cp $U/$f $S5/.$f.tmp && mv $S5/.$f.tmp $S5/$f; done
cd $S5
cp MD5SUMS_s5 MD5SUMS_s5.pre_t4final
md5sum lab27s5_train.sh eval_lab27s5.sh readouts_s5.sh build_rows_s5.py s5_rev2.py s5_rows_bc.py readout_s5.py pair_s5.py \
  cfg_s5.yaml measure_orch_lab27s5.sh make_measure_s5.sh measure_cs3_0108.sh data/T4_v42_heldout_final.jsonl \
  data/T4_v42_heldout_final_0108.jsonl data/T2pub_v1_heldout.jsonl > .MD5SUMS_s5.new && mv .MD5SUMS_s5.new MD5SUMS_s5
md5sum -c --quiet MD5SUMS_s5 && echo s5_md5ok
diff <(cut -c1-32 MD5SUMS_s5.pre_t4final | sort) <(cut -c1-32 MD5SUMS_s5 | sort) | grep '^[<>]' || true
echo "installed $(date '+%F %T'); 0108 file sha256 $(sha256sum < data/T4_v42_heldout_final_0108.jsonl | cut -c1-16)"
