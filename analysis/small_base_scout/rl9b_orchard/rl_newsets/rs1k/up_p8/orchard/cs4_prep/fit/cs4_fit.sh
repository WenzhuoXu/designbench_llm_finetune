#!/bin/bash
# cs4_fit.sh: path stage 16, the supervised fit of cs4 (coordinator 12-26, step 4). lab27s8_train.sh sections 2-4 with cs4's rows and no init adapter:
#   train   base Qwen3.5-9B, new LoRA r 64 / alpha 32, AdamW 1e-4, 16 rows a step, 10 warm-up steps, cosine to 0, weight decay .01, one epoch;
#           llm_finetune.rl_dataxp.sft_rows at 2db800e with step 7's cfg_s7.yaml, a full checkpoint every 10 steps, resumed from the newest one
#   Drive   every 50th checkpoint while it runs; final adapter + reports
#   merge   $R9/merged_cs4 (merge_sft_adapter.py, 248 modules) + SHA1SUMS
# Exit codes: 0 done; 2 files changed; 5 merge; 24 training.
set -uo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; S2=$R9/lab27/step2; S7=$R9/lab27/step7; F=$R9/cs4/fit; T=$F/work; RUN=$T/run
ROWS=$R9/cs4/corpus/rows/rows_cs4.jsonl; source $F/ROWS.env      # ROWS_SHA1, NROWS of the vetted corpus
BASE=$W/hf/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a
MS=$R9/rl9beval_orch/drc/rl9beval/src/merge_sft_adapter.py; MERGED=$R9/merged_cs4; KPY=$W/envs/kshot/bin/python; LOG=$F/LOG.txt
mkdir -p $T $F/logs $T/cache/home $T/cache/triton $T/cache/inductor $T/cache/tilelang
[ -e $T/cache/.seeded ] || { cp -r --preserve=timestamps $S7/work/cache/triton $S7/work/cache/tilelang $T/cache/ 2>/dev/null; touch $T/cache/.seeded; }
log() { echo "=== $(date '+%F %T') [cs4 fit] $*" | tee -a $LOG; }
export HF_HOME=$W/hf_home HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 RCLONE=/usr/bin/rclone
CH=$T/cache/home
PYHOME="HOME=$CH TRITON_HOME=$CH TRITON_CACHE_DIR=$T/cache/triton TORCHINDUCTOR_CACHE_DIR=$T/cache/inductor TILELANG_CACHE_DIR=$T/cache/tilelang \
CUDA_CACHE_PATH=$CH/.nv/ComputeCache MPLCONFIGDIR=$CH/.config/matplotlib NUMBA_CACHE_DIR=$CH/.cache/numba XDG_CACHE_HOME=$CH/.cache"
(cd $S2 && md5sum -c --quiet MD5SUMS_s2) || { log "ABORT: MD5SUMS_s2 check failed"; exit 2; }
[ "$(md5sum < $S7/cfg_s7.yaml | cut -d' ' -f1)" = 400b4f3e104242ec33b4c33ebc8f6e64 ] || { log "ABORT: cfg_s7.yaml changed"; exit 2; }
log "start on $(hostname -s) job ${SLURM_JOB_ID:-none}; GPUs ${CUDA_VISIBLE_DEVICES:-?}"
if [ ! -e $RUN/DONE ]; then
  [ "$(wc -l < $ROWS)" -eq $NROWS ] && [ "$(sha1sum < $ROWS | cut -d' ' -f1)" = $ROWS_SHA1 ] || { log "ABORT: $ROWS is not the $NROWS-line corpus $ROWS_SHA1"; exit 2; }
  STEPS=$(( (NROWS + 15) / 16 ))
  [ -s $T/train_params.env ] || echo "WR=$(awk -v s=$STEPS 'BEGIN { printf "%.10f", 9.5 / s }')" > $T/train_params.env
  WR=$(sed -n 's/^WR=//p' $T/train_params.env)
  log "train: $NROWS rows, $STEPS steps of 16, warmup_ratio $WR (= 10 warm-up steps), from base; newest checkpoint: $(ls -d $RUN/ckpt/step_* 2>/dev/null | grep -v '\.tmp$' | sort -t_ -k2 -n | tail -1 | xargs -r basename)"
  bash $F/cs4_ckpt_backup.sh $$ >> $F/logs/ckpt_backup.log 2>&1 &
  BK=$!
  cd $T
  env $PYHOME CUDA_HOME=/usr/local/cuda-13.0 OMP_NUM_THREADS=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=$S2/repo_2db800e \
    $KPY -m torch.distributed.run --standalone --nproc_per_node 4 -m llm_finetune.rl_dataxp.sft_rows \
    --config $S7/cfg_s7.yaml run_dir=$RUN sft.rows_file=$ROWS sft.epochs=1.0 sft.lr=1.0e-4 sft.warmup_ratio=$WR \
    grpo.kl_reference=base grpo.offload_min_tokens=70000 >> $T/trainer.log 2>&1
  RC=$?
  kill $BK 2>/dev/null
  log "train END rc=$RC: $(grep -a 'step [0-9]*/' $T/trainer.log | tail -1 | cut -c1-220)"
  [ $RC -eq 0 ] && [ -e $RUN/DONE ] && [ -s $RUN/final/adapter_model.safetensors ] || { log "ABORT: training rc $RC"; exit 24; }
fi
if [ ! -e $T/TRAIN_DONE ]; then
  mkdir -p $T/keep; cp $T/trainer.log $RUN/metrics.jsonl $RUN/config.resolved.json $F/ROWS.env $T/keep/ 2>/dev/null
  [ -d $T/keep/final ] || cp -r $RUN/final $T/keep/final
  ~/bin/gbk.sh $T/keep orchard/project/dopt_b1_9b/cs4/fit_keep keep >> $F/logs/backup.log 2>&1 && log "final adapter + reports on Drive (cs4/fit_keep)" \
    || log "Drive push of keep/ did not pass; files kept in $T/keep ($(tail -1 $F/logs/backup.log | cut -c1-200))"
  touch $T/TRAIN_DONE
fi
FSHA=$(sha1sum < $RUN/final/adapter_model.safetensors | cut -d' ' -f1)
if ! { [ -s $MERGED/MERGE.json ] && grep -q "$FSHA" $MERGED/MERGE.json; }; then
  [ ! -e $MERGED ] || { log "ABORT: $MERGED exists without a MERGE.json of adapter $FSHA"; exit 5; }
  rm -rf $MERGED.tmp
  MC="env OMP_NUM_THREADS=8 $PYHOME $KPY -I $MS --base $BASE --adapter $RUN/final --out $MERGED.tmp --expect-modules 248"
  bash -c "$MC --dry-run && exec $MC" > $F/logs/merge.log 2>&1 && grep -q "$FSHA" $MERGED.tmp/MERGE.json && mv $MERGED.tmp $MERGED \
    || { log "ABORT: merge failed ($(tail -2 $F/logs/merge.log | tr '\n' ' ' | cut -c1-300))"; exit 5; }
  log "merged: $(tail -1 $F/logs/merge.log | cut -c1-200)"
fi
[ -s $MERGED.SHA1SUMS ] || { (cd $MERGED && sha1sum ./*) > $MERGED.SHA1SUMS.tmp && mv $MERGED.SHA1SUMS.tmp $MERGED.SHA1SUMS; }
log "done"
touch $F/DONE
exit 0
