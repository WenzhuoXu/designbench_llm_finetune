#!/bin/bash
# T4 score scale (coordinator 12-03 ~13:45, binding rule 6, test-set defect): q is log in added cost for T4.
#  1. v4.1 T4 heldout rev 2 = v4.1/T4/heldout.jsonl with objective.q_scale 'log' (same ids, designs,
#     witnesses) -> v4.1/T4/heldout_rev2.jsonl + READY_rev2.json; relayed to Drive (Orchard pulls it).
#  2. Re-score, no new runs: base T4 heldout (30 episodes, Orchard stage 10) and the 4 gates (30 each)
#     against rev 2, linear vs log, per problem and family.
#  3. Train T4: the 3 GPT batch1 episodes and the matching Orchard stage 15 base episodes (trace sync dir),
#     q scale log for train T4 too; paired GPT - base. Reruns whenever another matched base episode lands
#     (every CHECK_MIN, default 15 min), until all 3 are in or HOURS (default 8). Reports to Drive each time.
set -uo pipefail
S=/trace/scratch/biosimmlab/wxu2/dopt
PY=$S/envs/harness/bin/python
V41=$S/data/families/v4.1
R=$S/runs/harness/v4
O=$S/runs/harness/v41_t4_logscale
BASE_HELD=$S/runs/v4_heldout_base_orchard/runs/v4_heldout_base/episodes_T4
BASE_TRAIN=$S/runs/v4_train_base/episodes/base_qwen38
GPT=$R/teacher_gpt/batch1/teacher_gpt62sol
RC=${RCLONE:-$HOME/bin/rclone}
export TMPDIR=$S/tmp XDG_CACHE_HOME=$S/cache/xdg PYTHONHASHSEED=0
cd /trace/home/wxu2/dopt/repo/harness
mkdir -p $O
log() { echo "=== $(date '+%F %T') $*"; }

# 1. rev 2
$PY -m dopt.rescore rev --src $V41/T4/heldout.jsonl --out $V41/T4/heldout_rev2.jsonl --q-scale log > $O/rev2.log 2>&1
$PY - "$V41/T4" <<'EOF' >> $O/rev2.log 2>&1
import hashlib, json, sys, time
d = sys.argv[1]
b = open(d + "/heldout_rev2.jsonl", "rb").read()
src = open(d + "/heldout.jsonl", "rb").read()
ids = [json.loads(l)["problem_id"] for l in b.decode().splitlines() if l.strip()]
json.dump({"family": "T4", "set": "v4.1", "rev": 2, "file": d + "/heldout_rev2.jsonl",
           "change": "objective.q_scale 'log' on every problem (coordinator 12-03, binding rule 6); ids, designs, "
                     "specs and witnesses as v4.1 heldout.jsonl",
           "sha256": hashlib.sha256(b).hexdigest(), "src_sha256": hashlib.sha256(src).hexdigest(),
           "count": len(ids), "ids": ids, "written": time.strftime("%Y-%m-%dT%H:%M:%S%z")},
          open(d + "/READY_rev2.json", "w"), indent=1)
print("READY_rev2 written")
EOF
log "rev2: $(tail -2 $O/rev2.log | tr '\n' ' ' | cut -c1-300)"
$RC copy $V41/T4 gdrive:dopt_backup/trace/scratch/dopt/data/families/v4.1/T4 --include 'heldout_rev2.jsonl' \
    --include 'READY_rev2.json' --contimeout 20s --timeout 300s && log "rev2 on Drive: gdrive:dopt_backup/trace/scratch/dopt/data/families/v4.1/T4"

# 2. heldout re-score
$PY -m dopt.rescore score --episodes $BASE_HELD --episodes $R/gates_T4 --problems $V41/T4/heldout_rev2.jsonl \
    --out $O/heldout_T4 > $O/heldout.log 2>&1
log "heldout re-score: $O/heldout_T4.md ($(grep -c '^|' $O/heldout_T4.md) table lines)"

# 3. train T4, paired GPT - base, as stage 15 lands
IDS="T4_board_0050 T4_board_0039 T4_board_0035"
END=$(( $(date +%s) + ${HOURS:-8} * 3600 ))
last=-1
while [ $(date +%s) -lt $END ]; do
  n=0; eps=()
  for i in $IDS; do
    eps+=(--episodes "$GPT/${i}__s0.jsonl")               # T4 GPT episodes only (batch1 also holds T1, T3)
    f=$(ls $BASE_TRAIN/${i}__*s0.jsonl 2>/dev/null | head -1)
    [ -n "$f" ] && { n=$((n + 1)); eps+=(--episodes "$f"); }
  done
  if [ $n -gt $last ]; then
    $PY -m dopt.rescore score "${eps[@]}" --scale T4=log --pair teacher_gpt62sol:base_qwen38 \
        --out $O/train_T4 > $O/train.log 2>&1
    $RC copy $O gdrive:dopt_backup/trace/scratch/dopt/runs/harness/v41_t4_logscale --contimeout 20s --timeout 300s \
        > /dev/null 2>&1 && d=drive-ok || d=drive-failed
    log "train T4 re-score with $n of 3 matched base episodes; $d"
    last=$n
  fi
  [ $n -ge 3 ] && { log "all 3 matched base T4 episodes in"; break; }
  sleep $(( ${CHECK_MIN:-15} * 60 ))
done
log "done"
