#!/bin/bash
#SBATCH -p biosimmlab
#SBATCH --qos=normal
#SBATCH -A biosimmlab
#SBATCH -c 24
#SBATCH --mem=180G
#SBATCH -t 08:00:00
#SBATCH -J dopt_b1_image
#SBATCH -o /trace/home/wxu2/envimg/logs/build_%j.out
# Build the dopt_b1 apptainer image on trace (unprivileged user namespaces; --fakeroot), then
#   * the squashfs partition as dopt_b1_<STAMP>.sqsh for pyxis/enroot on Orchard (no apptainer there),
#   * md5s, and both files to Drive gdrive:dopt_backup/trace/group/envimg/dopt_b1_<STAMP> (gbk.sh keep).
# Inputs: the Orchard stack archive on Drive (orchard_env_archive.sh): repo_verl, the flash-attn wheel and the live
# env's effective freeze; the causal-conv1d 1.7.0 sdist from PyPI; vllm/vllm-openai:v0.29.0 from Docker Hub (by digest).
# Space: /trace/group/biosimmlab/wxu2/envimg (trace scratch is full; $HOME has a 25 GB quota). Build tmp in /dev/shm.
set -uo pipefail
G=${G:-/trace/group/biosimmlab/wxu2/envimg}
KIT=${KIT:-/trace/home/wxu2/envimg/kit}         # dopt_b1.def, dopt-env, check_image.py (from the repo, slurm/envkit)
STAMP=${STAMP:-20261203}
ARCH_REL=orchard/community/env_backup/$STAMP
IMG=${IMG:-dopt_b1_$STAMP}                      # image name (v2 of 12-03: dopt_b1_20261203_v2)
OUT=$G/out/$IMG
BASE=$G/base/vllm-openai_v0.29.0.sif
VLLM_DIGEST=${VLLM_DIGEST:-}                      # amd64 manifest digest of vllm/vllm-openai:v0.29.0 (resolved below)
VERL_COMMIT=4f8f090af34bb5962e78dccb0f061a5dd52df13d
RCL=${RCLONE:-$HOME/bin/rclone}
export APPTAINER_CACHEDIR=$G/cache
mkdir -p $G/base $G/cache $G/stage $OUT /trace/home/wxu2/envimg/logs
SHM=/dev/shm/wxu2_apt_${SLURM_JOB_ID:-$$}
if [ "$(df -P /dev/shm | awk 'NR==2{print $4}')" -gt 120000000 ]; then export APPTAINER_TMPDIR=$SHM
else export APPTAINER_TMPDIR=$G/tmp_${SLURM_JOB_ID:-$$}; fi
mkdir -p $APPTAINER_TMPDIR
trap 'rm -rf $APPTAINER_TMPDIR' EXIT
log() { echo "$(date '+%F %T') $*"; }
log "START $(hostname) job ${SLURM_JOB_ID:-x}; tmp $APPTAINER_TMPDIR ($(df -h --output=avail $APPTAINER_TMPDIR | tail -1)); $(apptainer --version)"

# 1. the published vLLM image, pinned by digest, as a local base sif
if [ -z "$VLLM_DIGEST" ]; then
  tok=$(curl -fsSL "https://auth.docker.io/token?service=registry.docker.io&scope=repository:vllm/vllm-openai:pull" \
        | python3 -c 'import sys,json;print(json.load(sys.stdin)["token"])')
  VLLM_DIGEST=$(curl -fsSL -H "Authorization: Bearer $tok" \
     -H 'Accept: application/vnd.oci.image.index.v1+json,application/vnd.docker.distribution.manifest.list.v2+json' \
     https://registry-1.docker.io/v2/vllm/vllm-openai/manifests/v0.29.0 | python3 -c '
import sys,json
d=json.load(sys.stdin)
print(next(m["digest"] for m in d["manifests"] if m.get("platform",{}).get("architecture")=="amd64"))')
fi
log "vllm/vllm-openai:v0.29.0 amd64 digest $VLLM_DIGEST"
echo "$VLLM_DIGEST" > $OUT/BASE_DIGEST
if [ ! -s $BASE ]; then
  apptainer build $BASE.part docker://vllm/vllm-openai@$VLLM_DIGEST || { log "FAIL base pull"; exit 3; }
  mv -f $BASE.part $BASE
  rm -rf $APPTAINER_CACHEDIR/blob $APPTAINER_CACHEDIR/oci-tmp      # layer cache: 9 GB, the base sif replaces it
fi
log "base $(du -h $BASE | cut -f1)"

# 2. inputs: the archived stack from Drive (md5-checked against the archive's MD5SUMS)
IN=$G/stage/in; mkdir -p $IN
ok=0
for i in $(seq 1 60); do   # the archive may still be uploading: retry for up to 2 h until the inputs pass md5
  $RCL copy gdrive:dopt_backup/$ARCH_REL $IN --include 'repo_verl.tar.zst' --include 'flash_attn-*.whl' \
      --include 'freeze_*.txt' --include MD5SUMS --include VERL_COMMIT --contimeout 30s --timeout 300s --retries 3 \
      >/dev/null 2>&1
  if [ -s $IN/MD5SUMS ] && [ -s $IN/freeze_verl_effective.txt ] \
     && ( cd $IN && grep -E 'repo_verl.tar.zst|flash_attn' MD5SUMS | md5sum -c --quiet ); then ok=1; break; fi
  sleep 120
done
[ $ok -eq 1 ] || { log "FAIL inputs from gdrive:dopt_backup/$ARCH_REL not complete after 2 h"; exit 4; }
log "inputs ok: $(cat $IN/VERL_COMMIT)"
rm -rf $G/stage/repo_verl $G/stage/x && mkdir -p $G/stage/x
zstd -dc $IN/repo_verl.tar.zst | tar -xf - -C $G/stage/x && mv $G/stage/x/repo_verl $G/stage/repo_verl
head=$(git -C $G/stage/repo_verl rev-parse HEAD)
[ "$head" = "$VERL_COMMIT" ] || { log "FAIL repo_verl at $head, want $VERL_COMMIT"; exit 4; }
echo "$head" > $G/stage/repo_verl/.git_head
cp -f $IN/flash_attn-2.8.3-cp312-cp312-linux_x86_64.whl $IN/freeze_verl_effective.txt $G/stage/
# pins = every distribution the live envs/verl imports (first on sys.path), minus what is installed separately
cut -f1 $IN/freeze_verl_effective.txt | grep -E '^[A-Za-z0-9_.-]+==' \
  | grep -viE '^(verl|flash-attn|flash_attn|pip)==' > $G/stage/pins.txt
log "pins: $(wc -l < $G/stage/pins.txt) distributions"
# causal-conv1d 1.7.0 sdist, sm_90 only (it otherwise compiles 9 architectures)
rm -rf $G/stage/causal_conv1d-1.7.0
[ -s $G/src/causal_conv1d-1.7.0.tar.gz ] || curl -fsSL -o $G/src/causal_conv1d-1.7.0.tar.gz \
   https://files.pythonhosted.org/packages/source/c/causal_conv1d/causal_conv1d-1.7.0.tar.gz
tar -xzf $G/src/causal_conv1d-1.7.0.tar.gz -C $G/stage
python3 - $G/stage/causal_conv1d-1.7.0/setup.py <<'EOF'
import sys, re
p = sys.argv[1]; s = open(p).read()
anchor = '            cc_flag.append("arch=compute_121,code=sm_121")\n'
assert anchor in s, "setup.py layout changed"
s = s.replace(anchor, anchor + '        if os.getenv("DOPT_SM90_ONLY"):\n'
              '            cc_flag = ["-gencode", "arch=compute_90,code=sm_90"]\n', 1)
open(p, "w").write(s)
EOF
grep -n DOPT_SM90_ONLY -A1 $G/stage/causal_conv1d-1.7.0/setup.py
cp -f $KIT/dopt-env $KIT/check_image.py $G/stage/
sed -i 's/\r$//' $G/stage/dopt-env $KIT/dopt_b1.def

# 3. build
SIF=$OUT/$IMG.sif
log "build $SIF"
apptainer build --fakeroot --force --build-arg BASE=$BASE --build-arg STAGE=$G/stage $SIF.part $KIT/dopt_b1.def \
  || { log "FAIL build"; exit 5; }
mv -f $SIF.part $SIF
log "built $(du -h $SIF | cut -f1)"

# 4. imports inside the image (CPU node), with Orchard's AMD variables set to show they are dropped
ROCR_VISIBLE_DEVICES=0 GPU_DEVICE_ORDINAL=0 apptainer exec $SIF python /opt/dopt/check_image.py 2>&1 \
  | grep -vE 'UserWarning|warn\(' | tail -30
apptainer exec $SIF cat /opt/dopt/pip_check.txt | head -20
apptainer exec $SIF cat /opt/dopt/freeze_image.txt > $OUT/freeze_image.txt
cp -f $G/stage/pins.txt $OUT/pins.txt; cp -f $KIT/dopt_b1.def $KIT/dopt-env $KIT/check_image.py $OUT/

# 5. squashfs partition for pyxis/enroot (Orchard)
id=$(apptainer sif list $SIF | awk -F'|' '/Squashfs/ {gsub(/ /,"",$1); print $1; exit}')
apptainer sif dump $id $SIF > $OUT/$IMG.sqsh || { log "FAIL sif dump"; exit 6; }
( cd $OUT && md5sum $IMG.sif $IMG.sqsh > MD5SUMS && cat MD5SUMS )

# 6. Drive
$HOME/bin/gbk.sh $OUT trace/group/envimg/$IMG keep; rc=$?
log "END gbk rc=$rc"
exit $rc
