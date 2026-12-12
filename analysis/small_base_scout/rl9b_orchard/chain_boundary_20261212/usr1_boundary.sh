# dopt_sft/code/usr1_boundary.sh: sourced by chain stages (coordinator 12-12, after the 06:41 boundary of job 184958).
# The chain's code until chain_v3.sh of 12-12 (still the code of jobs 185083 and 185438, which run slurm's stored copy) takes
# its own USR1 trap as the end of `wait`: it writes "rc=138 <date>" into the running stage's .failed marker while the stage
# is still stopping, then starts the next runnable stage. Two functions repair that from the stage side:
#   ub_fix_marker NAME  a marker NAME.failed that reads "rc=138 ..." and is not older than this job's dopt_sft/USR1 becomes an
#                       rc=75 marker, which every chain job clears at its start (the successor reruns the stage, resumable).
#                       The stage's own USR1 handler calls it before and after stopping its work.
#   ub_guard NAME       first line of a stage: when this job's USR1 has already fired (dopt_sft/USR1 exists; every chain job
#                       removes it at its start), wait (at most 8 min) until each stage whose rc=138 marker this boundary
#                       wrote has ended, turn those markers into rc=75 markers, and exit 75: the chain logs "stopped at
#                       the time limit (rc=75, resumable)" and ends, so no later stage starts.
# With chain_v3.sh of 12-12 the chain waits for the stage itself and writes no marker at a boundary; both functions then
# find nothing to do.
_UB_D=${CHAIN_DIR:-/project/community/wxu2/dopt_sft}
_ub_log() { echo "=== $(date '+%F %T') [$1 usr1_boundary] $2"; }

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
    for i in $(seq 1 48); do pgrep -f "$_UB_D/stages/$n.sh" > /dev/null || break; sleep 10; done
    ub_fix_marker "$n"
  done
  _ub_log "$1" "chain USR1 already fired in this job: not starting (exit 75, resumable; the chain ends)"
  exit 75
}
