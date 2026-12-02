#!/bin/bash
# One launch of kshot5-reader colocated (kshot5_coloc.py gen + train on the same 4 GPUs), run by kshot5_keep.sh:
#   kshot5_coloc_inner.sh LAUNCH_CTL_DIR TAG
# kshot3_coloc_inner.sh's launch with kshot5's run dir, pool and reader. Resumes at the first update without DONE
# (saved samples reused). RUN/t_start is written by the first launch (the time budget HOURS counts from it). Exit 0 when
# the run itself is over (RUN/STOP from a stop rule or the time budget), 2 when it was over already, 1 otherwise.
set -uo pipefail
L=$1; TAG=$2
W=/project/community/wxu2; R=${RUN:-$W/kshot5}; REPO=$W/repo_kshot5; SC=$REPO/scripts/con1; PY=$W/envs/kshot/bin/python
MODEL=$W/hf/models--Qwen--Qwen3.8-27B/snapshots/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0
K2=$W/kshot3/xfer/static/kshot2_final; NG=4
J=${SLURM_JOB_ID:-x}; S=/tmp/wxu2_kshot5_$J; mkdir -p $S $R/logs $R/pool $L
final_stop() { [ -e $R/STOP ] && grep -qE "^(stop rule|time:)" $R/STOP; }
[ -s $R/t_start ] || date +%s > $R/t_start
[ -s $R/pool/pool.jsonl.gz ] || cp $W/xfer_orchard/kshot5/pool.jsonl.gz $R/pool/pool.jsonl.gz
if [ -e $R/STOP ]; then
  if final_stop; then echo "$(date '+%F %T') STOP present ($(cat $R/STOP)): not starting" | tee -a $R/LOG.txt; exit 2; fi
  mv $R/STOP $R/STOP.before_${J}_$TAG
fi
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_CACHE=$W/hf TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8 TMPDIR=$S VLLM_CACHE_ROOT=$S/vllm TRITON_CACHE_DIR=$S/triton
export TORCHINDUCTOR_CACHE_DIR=$S/inductor CUDA_CACHE_PATH=$S/nv VLLM_NO_USAGE_STATS=1 PYTHONPATH=$REPO
NV=/usr/local/cuda-13.0; [ -x $NV/bin/nvcc ] || NV=$W/envs/kshot/lib/python3.12/site-packages/nvidia/cu13
export PATH=$W/envs/kshot/bin:$NV/bin:$PATH CUDA_HOME=$NV FLASHINFER_WORKSPACE_BASE=$W/cache/flashinfer
export VLLM_ALLREDUCE_USE_FLASHINFER=0 VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND=FLASH_ATTN
unset PYTORCH_CUDA_ALLOC_CONF                 # none in the gen process (vLLM's sleep-mode allocator)
GL=$R/logs/coloc_gen_${J}_$TAG.log; TL=$R/logs/coloc_train_${J}_$TAG.log
echo "$(date '+%F %T') coloc launch $TAG START job $J on $(hostname), $NG GPUs (repo $(cat $REPO/GIT_COMMIT), ctl $L)" | tee -a $R/LOG.txt
CUDA_VISIBLE_DEVICES=0,1,2,3 setsid $PY $SC/kshot5_coloc.py gen --rundir $R --ctl $L --model $MODEL \
  --pool $R/pool/pool.jsonl.gz --adapter-in $K2 --reader $K2 --tp $NG --hours ${HOURS:-23.0} > $GL 2>&1 &
GP=$!
CUDA_VISIBLE_DEVICES=0,1,2,3 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True NCCL_NVLS_ENABLE=0 setsid $PY \
  -m torch.distributed.run --standalone --nproc_per_node $NG $SC/kshot5_coloc.py train --rundir $R --ctl $L \
  --model $MODEL --config $REPO/configs/rl/kshot3_drc.yaml --adapter-in $K2 --reader $K2 > $TL 2>&1 &
TP_=$!
while kill -0 $GP 2>/dev/null; do               # a trainer that dies would leave the gen waiting for DONE: stop it
  if ! kill -0 $TP_ 2>/dev/null; then
    [ -e $L/STOP ] || echo "trainer exited ($(grep -E 'Error|error' $TL | tail -1 | cut -c1-200))" > $L/STOP
    sleep 60; kill -TERM -- -$GP 2>/dev/null; break
  fi
  sleep 30
done
wait $GP; GRC=$?
[ -e $L/STOP ] || echo "gen ended without STOP (rc $GRC: $(grep -E 'Error|error' $GL | tail -1 | cut -c1-200))" > $L/STOP
for _ in $(seq 60); do kill -0 $TP_ 2>/dev/null || break; sleep 10; done   # the trainer leaves on the STOP
kill -TERM -- -$TP_ -$GP 2>/dev/null; sleep 20; kill -KILL -- -$TP_ -$GP 2>/dev/null
wait $TP_; TRC=$?
echo "$(date '+%F %T') coloc launch $TAG END (gen rc $GRC, train rc $TRC): $(cat $L/STOP)" | tee -a $R/LOG.txt
final_stop && exit 0
exit 1
