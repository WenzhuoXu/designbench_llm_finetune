#!/bin/bash
# wave 2: runs on the chain node (srun --overlap). Checks the restored pieces, then moves the .failed markers of 94-99
# to logs/ (94 last is not needed: the chain is held by stage 93s until the marker below exists) and writes
# ~/dopt_stack/markers/w2_ready, on which stage 93s ends rc 0 and the chain runs 94.
set -uo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; D=/home/wxu2/dopt_stack/dopt_sft; M=/home/wxu2/dopt_stack/markers/w2_ready
REV=c202236235762e1c871ad0ccb60c8ee5ba337b9a; SNAP=$W/hf/models--Qwen--Qwen3.5-9B/snapshots/$REV
log() { echo "$(date '+%F %T') [w2_ready] $*"; }
die() { log "NOT READY: $*"; exit 3; }
grep -q "RESTORE DONE" /home/wxu2/dopt_stack/wave2/restore_envs.out || die "restore_envs.sh has not ended"
[ -e $W/hf/.qwen35_9b_ok ] || die "9B base sha256 check not passed"
for f in config.json tokenizer.json model.safetensors.index.json model.safetensors-00004-of-00004.safetensors; do
  [ -s $SNAP/$f ] || die "$SNAP/$f missing"
done
mkdir -p $W/hf_home
K=$W/envs/kshot/bin/python; V=$W/envs/verl/bin/python
$K -I -c '
import importlib.metadata as md, torch, vllm, peft, transformers, tilelang, fla, flashinfer, accelerate
print("kshot:", "torch", torch.__version__, "| vllm", vllm.__version__, "| peft", peft.__version__, "| transformers",
      transformers.__version__, "| tilelang", md.version("tilelang"), "| fla", fla.__version__, "| cuda", torch.cuda.device_count())
' || die "envs/kshot import check failed"
$V -c '
import importlib.metadata as md, torch, vllm, transfer_queue, verl, tensordict
print("verl:", "torch", torch.__version__, "| vllm", vllm.__version__, "| TransferQueue", md.version("TransferQueue"), "| verl", verl.__file__)
' || die "envs/verl import check failed"
log "veRL commit $(git -C $W/repo_verl rev-parse --short HEAD 2>&1)"
[ -x $W/envs/kshot/bin/ninja ] || die "envs/kshot/bin/ninja missing"
# the newest complete step-7 checkpoint
CK=$(ls -d $R9/lab27/step7/work/run/ckpt/step_* 2>/dev/null | grep -v '\.tmp$' | sort -t_ -k2 -n | tail -1)
[ -e "$CK/COMPLETE" ] && [ -s "$CK/optimizer.pt" ] || die "newest step-7 checkpoint $CK is not complete"
log "newest complete step-7 checkpoint: $(basename $CK)"
# no GPU process of ours, no GPU memory held
n=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -c .)
busy=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 >= 1000' | wc -l)
[ "$n" -eq 0 ] && [ "$busy" -eq 0 ] || die "GPU processes $n, GPUs with >= 1 GB held $busy"
log "GPUs: no compute process, memory $(nvidia-smi --query-gpu=memory.used --format=csv,noheader | tr '\n' ' ')"
left=$(pgrep -u wxu2 -af "lab27s7_train|torchrun|sft_rows|b1_stage_9b|vllm|ray::|raylet" | grep -v pgrep | wc -l)
[ "$left" -eq 0 ] || die "$left leftover process(es): $(pgrep -u wxu2 -af 'lab27s7_train|torchrun|sft_rows|b1_stage_9b|vllm|ray::|raylet' | cut -c1-120 | head -3 | tr '\n' ';')"
for n in 99_evalrs1k_9b 98_rs1k_9b 97_evalt4d1c2_9b 96_t4d1c2_9b 95_evallab27s7_9b 94_lab27s7_train_9b; do
  f=$D/stages/$n.failed
  [ -e $f ] && { mv $f $D/logs/$n.failed.wave2_$(date +%H%M%S) || die "could not move $f"; }
done
log "stages now: $(ls $D/stages | tr '\n' ' ')"
echo "$(date '+%F %T') envs + 9B base restored, markers 94-99 moved, resume from $(basename $CK)" > $M.tmp && mv $M.tmp $M
log "wrote $M"
