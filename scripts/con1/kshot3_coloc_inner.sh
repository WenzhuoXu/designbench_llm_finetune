#!/bin/bash
# One launch of kshot3 colocated (kshot3_coloc.py gen + train on the same NG GPUs), run by kshot3_keep.sh:
#   kshot3_coloc_inner.sh LAUNCH_CTL_DIR TAG
# The body of kshot3_coloc_run.sh with this launch's own control directory (STOP / ENGINE_ASLEEP / TRAINER_READY live in
# LAUNCH_CTL_DIR, fresh per launch) and both processes in their own process groups, so nothing of a failed launch is
# left on the GPUs. Resumes at the first update without DONE (saved rollouts and samples reused). Exit 0 when the run
# itself is over (RUN/STOP from a stop rule or the time budget), 2 when it was over already, 1 otherwise.
# Env: NG (default 4), RUN (default the kshot3 run dir), HOURS (24), CHECK (kshot3_coloc_run.sh's short check).
set -uo pipefail
L=$1; TAG=$2
W=/project/community/wxu2; R=${RUN:-$W/kshot3}; REPO=$W/repo_kshot3c; SC=$REPO/scripts/con1; PY=$W/envs/kshot/bin/python
MODEL=$W/hf/models--Qwen--Qwen3.8-27B/snapshots/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0
NG=${NG:-4}; ADAPTER_IN=${ADAPTER_IN:-$R/xfer/static/kshot2_final}; CHECK=${CHECK:-}
J=${SLURM_JOB_ID:-x}; S=/tmp/wxu2_kshot3c_$J; mkdir -p $S $R/logs $R/pool $L
GPUS=$(seq -s, 0 $((NG - 1)))
final_stop() { [ -e $R/STOP ] && grep -qE "^(stop rule|time:)" $R/STOP; }
[ -s $R/t_start ] || cp $R/xfer/static/t_start $R/t_start
[ -s $R/pool/pool.jsonl ] || cp $R/xfer/static/pool/pool.jsonl $R/pool/pool.jsonl
if [ -e $R/STOP ]; then
  if final_stop; then echo "$(date '+%F %T') STOP present ($(cat $R/STOP)): not starting" | tee -a $R/LOG.txt; exit 2; fi
  mv $R/STOP $R/STOP.before_${J}_$TAG
fi
for X in $(ls -d $R/xfer/u[0-9][0-9][0-9] 2>/dev/null | sort); do
  N=$((10#$(basename $X | cut -c2-))); U=$(printf "%s/upd_%04d" $R $N)
  [ -e $U/DONE ] && continue
  if (cd $X && sha1sum -c --quiet *.sha1 >/dev/null 2>&1); then
    mkdir -p $U/adapter && cp $X/adapter_config.json $X/adapter_model.safetensors $U/adapter/ && touch $U/DONE \
      && echo "$(date '+%F %T') ingested drc update $N from $X" | tee -a $R/LOG.txt
  fi
done
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_CACHE=$W/hf TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8 TMPDIR=$S VLLM_CACHE_ROOT=$S/vllm TRITON_CACHE_DIR=$S/triton
export TORCHINDUCTOR_CACHE_DIR=$S/inductor CUDA_CACHE_PATH=$S/nv VLLM_NO_USAGE_STATS=1 PYTHONPATH=$REPO
NV=/usr/local/cuda-13.0; [ -x $NV/bin/nvcc ] || NV=$W/envs/kshot/lib/python3.12/site-packages/nvidia/cu13
export PATH=$W/envs/kshot/bin:$NV/bin:$PATH CUDA_HOME=$NV FLASHINFER_WORKSPACE_BASE=$W/cache/flashinfer
export VLLM_ALLREDUCE_USE_FLASHINFER=0 VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND=FLASH_ATTN
unset PYTORCH_CUDA_ALLOC_CONF                 # none in the gen process (vLLM's sleep-mode allocator)
GL=$R/logs/coloc_gen_${J}_$TAG.log; TL=$R/logs/coloc_train_${J}_$TAG.log
echo "$(date '+%F %T') coloc launch $TAG START job $J on $(hostname), $NG GPUs (repo $(cat $REPO/GIT_COMMIT), ctl $L)${CHECK:+ CHECK: $CHECK}" | tee -a $R/LOG.txt
CUDA_VISIBLE_DEVICES=$GPUS setsid $PY $SC/kshot3_coloc.py gen --rundir $R --ctl $L --model $MODEL \
  --pool $R/pool/pool.jsonl --adapter-in $ADAPTER_IN --tp $NG --hours ${HOURS:-24} $CHECK > $GL 2>&1 &
GP=$!
# the trainer's GPU residue while the engine generates must stay small: no NVLink-SHARP buffers for its NCCL
CUDA_VISIBLE_DEVICES=$GPUS PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True NCCL_NVLS_ENABLE=0 setsid $PY \
  -m torch.distributed.run --standalone --nproc_per_node $NG $SC/kshot3_coloc.py train --rundir $R --ctl $L \
  --model $MODEL --config $REPO/configs/rl/kshot3_drc.yaml --adapter-in $ADAPTER_IN \
  --kl-ref $R/xfer/static/kshot2_final > $TL 2>&1 &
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
