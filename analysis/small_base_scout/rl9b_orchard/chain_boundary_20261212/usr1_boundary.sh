# dopt_sft/code/usr1_boundary.sh: sourced by chain stages (coordinator 12-12, after the 06:41 boundary of job 184958).
# The chain's code until chain_v3.sh of 12-12 (still the code of job 185083, which runs slurm's stored copy) takes its own
# USR1 trap as the end of `wait`: it writes "rc=138 <date>" into the running stage's .failed marker while the stage is still
# stopping, then starts the next runnable stage. And a stage's stop that signals only its process group misses torchrun's
# training processes, which run in sessions of their own (they trained on for 10 min after 06:41 and held the GPUs).
#   ub_stop_tree NAME EP [GRACE]  ends the stage's work, started as `setsid ... &` with pid EP, and every process below it,
#                       including processes in sessions of their own: the descendants (by parent pid) are recorded before the
#                       first signal and re-read every 5 s, so they stay known after their parent dies. TERM to EP (the work's
#                       own stop path); when EP has ended or after GRACE s (default 300), TERM to every recorded process still
#                       alive; after 60 s more, KILL. Then it waits until no process of this user holds a GPU of this job
#                       (KILL after 30 s). It returns only when all are gone (at most about GRACE + 3 min).
#   ub_fix_marker NAME  a marker NAME.failed that reads "rc=138 ..." and is not older than this job's dopt_sft/USR1 becomes an
#                       rc=75 marker, which every chain job clears at its start (the successor reruns the stage, resumable).
#                       The stage's own USR1 handler calls it before and after stopping its work.
#   ub_guard NAME       first line of a stage: when this job's USR1 has already fired (dopt_sft/USR1 exists; every chain job
#                       removes it at its start), wait (at most 9 min) until each stage whose rc=138 marker this boundary
#                       wrote has ended, turn those markers into rc=75 markers, and exit 75: the chain logs "stopped at
#                       the time limit (rc=75, resumable)" and ends, so no later stage starts.
# With chain_v3.sh of 12-12 the chain waits for the stage itself and writes no marker at a boundary; ub_fix_marker and
# ub_guard then find nothing to do.
_UB_D=${CHAIN_DIR:-/project/community/wxu2/dopt_sft}
_UB_ME=$(id -un)
_ub_log() { echo "=== $(date '+%F %T') [$1 usr1_boundary] $2"; }
_ub_tree() { local c; for c in $(pgrep -P "$1" 2>/dev/null); do echo "$c"; _ub_tree "$c"; done; }
_ub_grow() {   # add the current descendants of every recorded process still alive
  local q more=
  for q in $_UB_PIDS; do kill -0 "$q" 2>/dev/null && more="$more $(_ub_tree "$q")"; done
  _UB_PIDS=$(echo $_UB_PIDS $more | tr ' ' '\n' | grep -v '^$' | sort -un | tr '\n' ' ')
}
_ub_alive() { local q; _UB_ALIVE=; for q in $_UB_PIDS; do kill -0 "$q" 2>/dev/null && _UB_ALIVE="$_UB_ALIVE $q"; done; }
_ub_gpu_pids() {   # compute processes of this user on this job's GPUs
  local q
  for q in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d ' '); do
    [ "$(ps -o user= -p "$q" 2>/dev/null | tr -d ' ')" = "$_UB_ME" ] && echo "$q"
  done
}

ub_stop_tree() {
  local name=$1 ep=$2 grace=${3:-300} i gp
  _UB_PIDS="$ep $(_ub_tree "$ep")"
  _ub_log "$name" "stopping pid $ep and its $(($(echo $_UB_PIDS | wc -w) - 1)) descendants (TERM to $ep first)"
  kill -TERM "$ep" 2>/dev/null
  for i in $(seq 1 $((grace / 5))); do
    _ub_grow; _ub_alive
    [ -z "$_UB_ALIVE" ] && break
    kill -0 "$ep" 2>/dev/null || break
    sleep 5
  done
  _ub_grow; _ub_alive
  if [ -n "$_UB_ALIVE" ]; then
    _ub_log "$name" "TERM to the processes still alive:$_UB_ALIVE"
    kill -TERM -- -"$ep" 2>/dev/null; kill -TERM $_UB_ALIVE 2>/dev/null
    for i in $(seq 1 12); do _ub_grow; _ub_alive; [ -z "$_UB_ALIVE" ] && break; sleep 5; done
  fi
  if [ -n "$_UB_ALIVE" ]; then
    _ub_log "$name" "KILL to the processes still alive:$_UB_ALIVE"
    kill -KILL $_UB_ALIVE 2>/dev/null
    for i in $(seq 1 12); do _ub_alive; [ -z "$_UB_ALIVE" ] && break; sleep 5; done
  fi
  for i in $(seq 1 12); do
    gp=$(_ub_gpu_pids | tr '\n' ' ')
    [ -z "${gp// /}" ] && break
    [ "$i" -eq 6 ] && { _ub_log "$name" "KILL to processes still holding a GPU: $gp"; kill -KILL $gp 2>/dev/null; }
    sleep 5
  done
  _ub_log "$name" "stopped: processes left:${_UB_ALIVE:- none}; GPU processes left: ${gp:-none}"
}

ub_fix_marker() {
  local f=$_UB_D/stages/$1.failed
  [ -e $_UB_D/USR1 ] && [ -e "$f" ] && grep -q '^rc=138 ' "$f" && [ ! "$f" -ot $_UB_D/USR1 ] || return 0
  printf 'rc=75 %s (chain USR1 boundary: the chain wait returned 138 while this stage was stopping; resumable)\n' \
    "$(date '+%F %T')" > "$f.tmp" && mv -f "$f.tmp" "$f"
  _ub_log "$1" "marker $1.failed rc=138 -> rc=75 (the next chain job clears it and reruns the stage)"
}

ub_guard() {
  [ -e $_UB_D/USR1 ] || return 0
  local f n i
  for f in $_UB_D/stages/*.failed; do
    [ -e "$f" ] || continue
    grep -q '^rc=138 ' "$f" && [ ! "$f" -ot $_UB_D/USR1 ] || continue
    n=$(basename "$f" .failed)
    for i in $(seq 1 54); do pgrep -f "$_UB_D/stages/$n.sh" > /dev/null || break; sleep 10; done
    ub_fix_marker "$n"
  done
  _ub_log "$1" "chain USR1 already fired in this job: not starting (exit 75, resumable; the chain ends)"
  exit 75
}
