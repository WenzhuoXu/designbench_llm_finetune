#!/bin/bash
#SBATCH -p preempt
#SBATCH --qos=preempt_qos
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH -A ccm
#SBATCH -c 8
#SBATCH --mem=24G
#SBATCH -t 02:00:00
#SBATCH -J env_archive
#SBATCH -o /home/wxu2/envkit/logs/env_archive_%j.out
# Archive the live B1 software stack on Orchard and back it up to Drive (gbk.sh, md5-checked).
#   envs/kshot   python 3.12 venv: torch 2.13+cu130, vLLM 0.29.0, flashinfer 0.6.18, cutlass-dsl 4.6.2, fla 0.5.2
#   envs/verl    venv layered on kshot (zz_kshot_base.pth): veRL 4f8f090a editable, transformers 5.12.1, ...
#   repo_verl    the veRL checkout at 4f8f090a (with .git)
#   envs_buildfiles   envs/*.sh, *.txt, *.py, *.log, the .pth backup, envs/hfdl, envs/dsv4
#   flash_attn-2.8.3 wheel built from source for this torch (hours to rebuild)
# Reads the live trees only. Writes $OUT (default /project/community/wxu2/env_backup/<STAMP>) and
# gdrive:dopt_backup/orchard/community/env_backup/<STAMP>. Restore with restore_envs.sh.
set -uo pipefail
W=/project/community/wxu2
STAMP=${STAMP:-$(date +%Y%m%d)}
OUT=${OUT:-$W/env_backup/$STAMP}
REL=${REL:-orchard/community/env_backup/$STAMP}
T=${SLURM_CPUS_PER_TASK:-8}
FA_WHL=$W/cache/pip/wheels/3d/59/46/f282c12c73dd4bb3c2e3fe199f1a0d0f8cec06df0cccfeee27/flash_attn-2.8.3-cp312-cp312-linux_x86_64.whl
mkdir -p $OUT
cd $W || exit 1
log() { echo "$(date '+%F %T') $*"; }
log "START host $(hostname) job ${SLURM_JOB_ID:-x} -> $OUT"

pack() {   # $1 = archive name, rest = paths relative to $W
  local n=$1; shift
  local t0=$(date +%s)
  tar --numeric-owner -cpf - "$@" | zstd -T$T -6 -q -o $OUT/$n.tar.zst.part
  local rc=("${PIPESTATUS[@]}")
  # tar rc 1 = "file changed as we read it" (a running job may write __pycache__); the archive is still complete
  if [ ${rc[0]} -gt 1 ] || [ ${rc[1]} -ne 0 ]; then log "FAIL pack $n rc=${rc[*]}"; return 1; fi
  mv -f $OUT/$n.tar.zst.part $OUT/$n.tar.zst
  log "packed $n: $(du -sh $OUT/$n.tar.zst | cut -f1) in $(( $(date +%s) - t0 )) s (tar rc ${rc[0]})"
}

pack kshot envs/kshot || exit 4
pack verl envs/verl || exit 4
pack repo_verl repo_verl || exit 4
pack envs_buildfiles $(ls -d envs/*.sh envs/*.txt envs/*.py envs/*.log envs/*.bak_* envs/hfdl envs/dsv4 2>/dev/null) || exit 4
cp -p $FA_WHL $OUT/ || exit 4

# version records: each env's own distributions, and what the layered verl env actually imports (first on sys.path)
$W/envs/kshot/bin/python -m pip list --format=freeze > $OUT/freeze_kshot.txt 2>/dev/null
$W/envs/verl/bin/python -m pip list --path $W/envs/verl/lib/python3.12/site-packages --format=freeze \
  > $OUT/freeze_verl_own.txt 2>/dev/null
$W/envs/verl/bin/python - > $OUT/freeze_verl_effective.txt <<'EOF'
import importlib.metadata as md, sys
seen = {}
for p in sys.path:
    for d in md.distributions(path=[p]):
        n = (d.metadata["Name"] or "").lower().replace("_", "-")
        if n and n not in seen:
            seen[n] = (d.version, p)
for n in sorted(seen):
    print("%s==%s\t%s" % (n, seen[n][0], seen[n][1]))
EOF
git -C $W/repo_verl rev-parse HEAD > $OUT/VERL_COMMIT
git -C $W/repo_verl status --short > $OUT/VERL_STATUS
cp -p $W/envs/verl/lib/python3.12/site-packages/zz_kshot_base.pth $OUT/zz_kshot_base.pth.live
[ -f $HOME/envkit/restore_envs.sh ] && cp -p $HOME/envkit/restore_envs.sh $OUT/
cat > $OUT/README.txt <<EOF
B1 software stack on Orchard, archived $(date '+%F %T') by job ${SLURM_JOB_ID:-x} on $(hostname).
Archives hold paths relative to /project/community/wxu2 (envs/kshot, envs/verl, repo_verl, envs/<build files>).
Restore: restore_envs.sh (in this folder, in ~/envkit on Orchard, and in the repo under slurm/envkit/).
The venvs run only at /project/community/wxu2 on an Ubuntu 24.04 host with /usr/bin/python3.12 (3.12.3).
EOF
( cd $OUT && md5sum *.tar.zst *.whl > MD5SUMS ) || exit 5
cat $OUT/MD5SUMS
log "uploading to gdrive:dopt_backup/$REL"
$HOME/bin/gbk.sh $OUT $REL keep; rc=$?
log "END gbk rc=$rc"
exit $rc
