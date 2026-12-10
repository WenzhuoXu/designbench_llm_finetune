#!/bin/bash
# cap4v (stage 64; coordinator 12-09 build order edit 1): background refresh of the eight V_F v4 instances after update N,
# started by dopt_rl/trainer.py _g_refresh beside the actor update (CPU, torch python = verl env).
#   vf_refresh.sh MODELS_USED DST NPZ_DIR REPLAY_DIR TPYTHON STEPS THREADS
# MODELS_USED  the instances that scored update N (vf/models/stepM or the deployed V_F_v4)
# DST          vf/models/stepNNNNN; written as DST.tmp, then renamed, then DST/COMPLETE (update N + 1 scores with the newest
#              complete directory below its own step)
# NPZ_DIR      vf/stepNNNNN (the update's extractor output, T*.npz)
# REPLAY_DIR   ext_v4 (T*.npz): complete non-rl rows are the replay half of each refresh batch
set -u
M=$1; DST=$2; NPZ=$3; REP=$4; PY=$5; STEPS=$6; TH=$7
t0=$(date +%s)
rm -rf "$DST.tmp"; mkdir -p "$DST.tmp"
pids=()
for F in T1 T2 T3 T4; do
  OMP_NUM_THREADS=$(( TH / 4 > 0 ? TH / 4 : 1 )) "$PY" -m dopt_vm.refresh --family $F --model-dir "$M" --out-dir "$DST.tmp" \
      --new "$NPZ/$F.npz" --replay "$REP/$F.npz" --steps "$STEPS" --device cpu --threads $(( TH / 4 > 0 ? TH / 4 : 1 )) \
      > "$DST.tmp/refresh_$F.log" 2>&1 &
  pids+=($!)
done
rc=0
for p in "${pids[@]}"; do wait $p || rc=1; done
n=$(ls "$DST.tmp"/V_T?_*.pt 2>/dev/null | wc -l)
if [ $rc -ne 0 ] || [ "$n" -ne 8 ]; then
  echo "[vf_refresh] $(date +%T) FAILED rc $rc instances $n ($DST); update N + 1 scores with the previous models"; exit 1
fi
cat "$DST.tmp"/refresh_T?.log
rm -rf "$DST"; mv "$DST.tmp" "$DST"
echo "$(date +%FT%T) from $M steps $STEPS secs $(( $(date +%s) - t0 ))" > "$DST/COMPLETE"
echo "[vf_refresh] $(date +%T) $DST complete in $(( $(date +%s) - t0 )) s"
