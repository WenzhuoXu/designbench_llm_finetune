#!/bin/bash
# Review 12-29, Task 10.18 interim (CPU, drc, nice 19). Reads Job 4 and the stored held-out lines; writes only under $O.
#   1. members.json: boards in cs3's training rows (episode ids of the rows trained in rounds 1-3) and in pool_pkb1
#      (the 88 boards of the pkb1 collection's T4 problem files).
#   2. snapshot (symlinks) of base 27B's finished Job 4 episodes; leaders + T4 finisher hw + score_c2 on them, own folders.
#   3. t1018.py tables.
# usage: t1018.sh TAG      (TAG names the snapshot; a new TAG for a later snapshot)
set -uo pipefail
TAG=${1:?tag}
D=/storage/wxu/done_c2; C=$D/code; J=$D/rev1229/job4; O=$D/rev1229/r10/t1018_$TAG; W=/home/wxu/dopt_9b
mkdir -p $O/eps $O/fin/leaders $O/fin/T4
log() { echo "$(date '+%F %T') [t1018 $TAG] $*" | tee -a $O/LOG.txt; }
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 WORKERS=${WORKERS:-8}
source /storage/wxu/dopt/solvers/env.sh >/dev/null 2>&1; HPY=$DOPT_PY

# 1. membership
M=$D/rev1229/r10/t1018_members; mkdir -p $M
G='"episode_id": ?"T4_board_[0-9]{4}'
[ -s $M/r1.txt ] || grep -oE "$G" $W/rows/rows_9b.jsonl | grep -oE 'T4_board_[0-9]{4}' | sort | uniq -c > $M/r1.txt
[ -s $M/r3.txt ] || grep -oE "$G" $W/rows_r3/rows_r3.jsonl | grep -oE 'T4_board_[0-9]{4}' | sort | uniq -c > $M/r3.txt
[ -s $M/r2.txt ] || { /usr/bin/rclone cat gdrive:dopt_backup/drc/home/dopt_9b/rows_r2/rows_r2.jsonl | tee >(sha1sum > $M/r2.sha1) | \
  grep -oE "$G" | grep -oE 'T4_board_[0-9]{4}' | sort | uniq -c > $M/r2.txt.tmp && mv $M/r2.txt.tmp $M/r2.txt; } || { log "ABORT r2 rows"; exit 2; }
sleep 1; log "cs3 rows, T4 boards by round: r1 $(wc -l < $M/r1.txt), r2 $(wc -l < $M/r2.txt) (rows_r2.jsonl sha1 $(cut -c1-12 $M/r2.sha1)), r3 $(wc -l < $M/r3.txt)"
/usr/bin/rclone cat gdrive:dopt_backup/drc/home/dopt_9b/run1e1c/config.resolved.json 2>/dev/null | grep -E '"(rows_file|init_adapter)"' >> $O/LOG.txt
$HPY - $M $W/pkb1/data > $M/members.log <<'EOF' || { log "ABORT members"; exit 3; }
import json, sys
M, pk = sys.argv[1:3]
r = {k: {l.split()[1]: int(l.split()[0]) for l in open("%s/%s.txt" % (M, k)) if l.strip()} for k in ("r1", "r2", "r3")}
pool = sorted({json.loads(l)["problem_id"] for f in ("T4_v42_train48.jsonl", "T4_new40_train.jsonl") for l in open(pk + "/" + f) if l.strip()})
out = {"cs3_rows": sorted(set().union(*r.values())), "cs3_rows_by_round": r, "pool_pkb1": pool,
       "_note": "cs3_rows = boards with an episode in the rows of rounds 1 (rows_9b), 2 (rows_r2, Drive), 3 (rows_r3); pool_pkb1 = pkb1 collection's T4 problem files (48 + 40)"}
json.dump(out, open(M + "/members.json", "w"), indent=1)
print({k: len(v) for k, v in out.items() if isinstance(v, list)})
EOF
log "members: $(cat $M/members.log)"

# 2. snapshot and finish
EP=$J/meas_base27b/runs/episodes_T4/base_qwen38
for f in $EP/*__s[012].jsonl; do ln -s $f $O/eps/; done
N=$(ls $O/eps | wc -l); log "snapshot: $N finished base 27B episodes"
python3 /storage/wxu/dopt/t4rev/finn/leaders.py T4 $O/eps $O/fin/leaders/T4_base27b.json || { log "ABORT leaders"; exit 4; }
( cd /storage/wxu/dopt/t4rev && PYTHONPATH=harness:../fin_t4 ./env/bin/python $C/fin_c2_t3t4.py T4 $J/data/T4train24_run.jsonl \
    $O/fin/leaders/T4_base27b.json $O/fin/T4 base27b > $O/fin.log 2>&1 ) || { log "ABORT finisher"; exit 5; }
log "finisher done ($(find $O/fin/T4 -name 'base27b__*.json' | wc -l) files)"
cp $J/data/T4train24_score.jsonl $O/T4train24_score.jsonl
log "scoring file md5 $(md5sum < $O/T4train24_score.jsonl | cut -c1-8); labels $(md5sum < $J/labels/labels_table.json | cut -c1-8)"
( cd $J && PYTHONPATH=/storage/wxu/dopt/repo/harness python3 $C/score_c2.py T4 $O/T4train24_score.jsonl $O/fin/leaders/T4_base27b.json $O/fin/T4 base27b \
    $O/score_base27b.json > $O/score.log 2>&1 ) || { log "ABORT score_c2"; exit 6; }

# 3. tables
( cd $D && PYTHONPATH=code/pair3k:code:/storage/wxu/dopt/repo/harness $HPY $C/r10/t1018.py --train $O/T4train24_score.jsonl --boards $J/data/boards.json \
    --heldout-problems $D/data/T4.jsonl --members $M/members.json \
    --line fcr1g17=$J/meas_fcr1g17/runs/episodes_T4/fcr1_qwen35_9b_g17=$J/tables/score_fcr1g17.json \
    --line cs3=$J/meas_cs3/runs/episodes_T4/cs3_qwen35_9b=$J/tables/score_cs3.json \
    --line base27b=$O/eps=$O/score_base27b.json \
    --ho fcr1g17=$D/seeds_ext/meas_fcr1g17_T4/runs/episodes_T4/fcr1_qwen35_9b_g17=$D/tables/T4_fcr1g17.json \
    --ho cs3=$D/seeds_ext/meas_cs3_T4/runs/sft/episodes_T4/cs3_qwen35_9b=$D/tables/T4_cs3.json \
    --ho base27b=$D/meas_27b/runs/episodes_T4/base_qwen38=$D/tables/T4_27b.json \
    --partial base27b --out $O/tables ) || { log "ABORT t1018.py"; exit 7; }
log "DONE $O/tables.md"
