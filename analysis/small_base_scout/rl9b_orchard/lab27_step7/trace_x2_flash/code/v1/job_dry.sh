#!/bin/bash
# Dry check on states of the previous batch (orders 7000-7236, pool2), before the batch runs:
#  0. the simulator here reproduces stored drc solves (first 3 decisions of one pool2 episode re-solved);
#  1. first-draw effort pilot (fx_pilot.py, the cold-start rule) on the first $NP states of the order;
#  2. full units (2 samples, 6 counted calls) of two states (first improve, first repair) at the chosen effort;
#  3. scorer (lab27_score_flash.py) + yield + row builder on them with the states' stored own-model units from Drive.
set -uo pipefail
source /trace/scratch/biosimmlab/wxu2/dopt/flash_x2/v1/fx_env.sh
NP=${NP:-12}; O=$W/dry; mkdir -p $O/cs3/C $O/score
cd $H
echo "=== $(date '+%F %T') dry check on $(hostname), job ${SLURM_JOB_ID:-}"
md5sum $V/fx_collect.py $V/lab27_score_flash.py $W/build_rows_t1c.py $W/t1c_yield.py $W/lab27_reward.py
$PY -c '
import json, sys
from dopt.episode import Episode
from dopt.families import make_env
from dopt.replay import read_log
recs = [dict(r) for r in read_log(sys.argv[1])[0]]
ep, mism = Episode.from_log(recs, make_env("T1pub"), upto=3, resolve=True)
print("re-solve of 3 stored decisions:", ep.ledger(), "mismatches", mism)
sys.exit(1 if mism else 0)' $W/prev/pool2/episodes/T1pub_Leung_NMCF__lab27s4_qwen35_9b__s1.jsonl || { echo "ABORT: simulator does not reproduce the stored solves"; exit 3; }
$PY $V/fx_pilot.py --states $W/prev/states_score.jsonl --pool $W/prev/pool2 --n $NP --out $O/pilot --tokenizer $M9 \
  --ledger $LEDGER --usage0 $USAGE0 --cap 0.6 || { echo "ABORT: pilot"; exit 4; }
EFF=$($PY -c "import json; print(json.load(open('$O/pilot/effort.json'))['chosen'])")
echo "=== $(date '+%F %T') effort chosen: $EFF"
$PY -c '
import json, sys
rows = sorted((json.loads(l) for l in open(sys.argv[1]) if l.strip()), key=lambda e: int(e["order"]))
pick = [next(e for e in rows if e["phase"] == ph) for ph in ("improve", "repair")]
open(sys.argv[2], "w", newline="\n").write("".join(json.dumps(e, sort_keys=True) + "\n" for e in pick))
print("dry states", [(e["sid"], e["problem_id"], e["phase"], e["remaining"]) for e in pick])' $W/prev/states_score.jsonl $O/states_dry.jsonl
SIDS=$($PY -c "import json; print(','.join(json.loads(l)['sid'] for l in open('$O/states_dry.jsonl')))")
$PY $V/fx_collect.py --states $O/states_dry.jsonl --pool $W/prev/pool2 --out $O/run --tokenizer $M9 --ledger $LEDGER \
  --usage0 $USAGE0 --cap 0.6 --effort $EFF --conc 4 --solve-slots 4 || { echo "ABORT: collector"; exit 5; }
for s in ${SIDS//,/ }; do
  for src in drc_t1c orchard_t1c; do $RC copy $D/$src/C $O/cs3/C --include "${s}__cs3_*.jsonl" -q; done
done
echo "own-model units pulled: $(ls $O/cs3/C | wc -l); flash units: $(ls $O/run/C | wc -l)"
$PY $V/lab27_score_flash.py --states $O/states_dry.jsonl --pool $W/prev/pool2 --runs $O/run,$O/cs3 --tokenizer $M9 \
  --out $O/score --workers 4 > $O/score/score.log 2>&1 || { echo "ABORT: scorer ($(tail -3 $O/score/score.log))"; exit 6; }
$PY $W/t1c_yield.py yield $O/states_dry.jsonl $O/score/states_scored.jsonl > $O/score/yield.md; tail -3 $O/score/yield.md
PYTHONPATH=$H:$W $PY $W/build_rows_t1c.py --score $O/score --states $O/states_dry.jsonl --out $O/score/t1c --tokenizer $M9 \
  --p-rule held > $O/score/build_rows.log 2>&1 || { echo "ABORT: row builder ($(tail -3 $O/score/build_rows.log))"; exit 7; }
echo "rows_g27_win: $(wc -l < $O/score/rows_g27_win.jsonl); rows after the screen: $(wc -l < $O/score/t1c/rows_t1c.jsonl)"
echo "ledger: $(awk -F'\t' '{n++; c+=$11; i+=$7; o+=$8} END {printf "%d calls, %.4f USD, %d tokens in, %d out", n, c, i, o}' $LEDGER)"
echo "=== $(date '+%F %T') dry check end"
