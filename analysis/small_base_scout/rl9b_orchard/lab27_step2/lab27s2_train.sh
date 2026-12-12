#!/bin/bash
# lab27 step 2, training (coordinator 12-11 23:10, amended 12-12; recipe lab27_step2_recipe_20261211.md sections 1-3). Run by
# chain stage
# 72_lab27s2_train_9b.sh on the chain job's 4 H100s after stage 71 (lab27 round 2) has ended. Every step is skipped when its
# output exists, so a rerun (chain USR1 -> rc 75 -> successor) resumes:
#   1. round-2 score: lab27_score.py (MD5SUMS_score) on run2 + run2_drc (drc's C files pulled from Drive first; waits up to
#      60 min for every round-2 unit's C file) -> $T/score_r2
#   2. rows: build_rows_s2.py (amended: T4 states where both 27B continuations beat every cs3 sibling, PARENT-path replies,
#      E1-E5 + accept.py conditions + context-hash rule; plus ALL of rows_r3, 13,578 rows) on score_184828 + score_r2
#      and rows_r3 (sha1 5d176e3ce9b1) -> $T/rows/rows_s2.jsonl
#   3. train: sft_rows (2db800e) under torchrun on 4 GPUs from cs3's adapter run3/final (sha1 072eadbc), round 3's values:
#      1 epoch, 16 rows per step, lr 1e-4, 10 warm-up steps, cosine to 0, LoRA r 64 / alpha 32 -> $T/run/final; resumes
#      from the newest checkpoint (every 10 steps)
#   (the merge of base + run/final is done by stage 73 on the node's local /tmp: 18 GB that need no shared space)
#   4. Drive copy of the final adapter, the rows report and the round-2 score summary; $T/TRAIN_DONE
# Work dir lab27/step2/work on community (Orchard $HOME has a shared ~25 GB quota): peak about 11 GB (rows 2-4 GB, one
# full checkpoint 3.4 GB + the next while it is written, final adapter 0.66 GB; no intermediate adapter copies).
# STOP: lab27/step2/STOP (checked between steps; the
# stage also stops the running step on it).
set -uo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; L=$R9/lab27; S2=$L/step2; B=$W/dopt/solvers; M9=$R9/merged_run3
T=${S2_WORK:-$S2/work}; ROWS=$T/rows; RUN=$T/run; SC2=$T/score_r2
BASE=$W/hf/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a
INIT=$R9/adapters/run3/final; INIT_SHA1=072eadbc1d5d2c8d522f425108648031b1445b63
KPY=$W/envs/kshot/bin/python; EV=$R9/rl9beval_orch/drc/rl9beval
LOG=$S2/LOG.txt
mkdir -p $T $S2/logs
log() { echo "=== $(date '+%F %T') [lab27s2 train] $*" | tee -a $LOG; }
stopped() { [ -e $S2/STOP ] && { log "STOP present: ending before '$1'"; exit 0; }; return 0; }
export HF_HOME=$W/hf_home HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 \
  PYTHONDONTWRITEBYTECODE=1
cd $S2 && md5sum -c --quiet MD5SUMS_s2 || { log "ABORT: MD5SUMS_s2 check failed"; exit 2; }
log "start on $(hostname -s) job ${SLURM_JOB_ID:-none}; GPUs ${CUDA_VISIBLE_DEVICES:-?}; out $T"

# ---- 1. round-2 score
stopped "round-2 score"
if [ ! -s $SC2/summary.json ]; then
  missing() { $KPY -I -c "
import json, os, sys
L = sys.argv[1]
n = 0
for line in open(L + '/states_lab27_r2.jsonl'):
    if not line.strip():
        continue
    sid = json.loads(line)['sid']
    for u in ['g27_0', 'g27_1', 'cs3_1', 'cs3_2', 'cs3_3']:
        f = '%s__%s.jsonl' % (sid, u)
        n += not (os.path.exists(L + '/run2/C/' + f) or os.path.exists(L + '/run2_drc/C/' + f))
print(n)" $L; }
  mkdir -p $L/run2_drc/C
  for i in $(seq 1 13); do
    rclone copy gdrive:dopt_backup/lab27/drc_run2/C $L/run2_drc/C --transfers 8 -q
    MISS=$(missing)
    [ "$MISS" = 0 ] && break
    [ $i -lt 13 ] && { log "round 2: $MISS units without a C file yet (drc sync); next look in 5 min"; sleep 300; }
  done
  log "round 2: units without a C file: $MISS (orchard C $(ls $L/run2/C | wc -l), drc C $(ls $L/run2_drc/C | wc -l)); scoring"
  (cd $L && md5sum -c --quiet MD5SUMS_score) || { log "ABORT: lab27 MD5SUMS_score check failed"; exit 2; }
  rm -rf $SC2.tmp
  ( export DOPT_CODE=$R9/harness; source $B/env.sh; [ -f $B/env_pinned.sh ] && source $B/env_pinned.sh
    export DOPT_CODE=$R9/harness PYTHONPATH=$R9/harness:$L
    cd $R9/harness && $DOPT_PY $L/lab27_score.py --states $L/states_lab27_r2.jsonl --pool $R9/pool_r3h_9b \
      --runs $L/run2,$L/run2_drc --tokenizer $M9 --out $SC2.tmp --workers 30 ) > $T/score_r2.log 2>&1 \
    || { log "ABORT: round-2 score failed ($(tail -2 $T/score_r2.log | tr '\n' ' ' | cut -c1-300))"; exit 4; }
  mv $SC2.tmp $SC2
  log "round 2 scored: $($KPY -I -c "import json; s=json.load(open('$SC2/summary.json')); print('states', s['states_complete'], 'rows', s['rows'])")"
fi

# ---- 2. rows
stopped "rows"
if [ ! -s $ROWS/SHA1SUMS ]; then
  mkdir -p $T/src
  if [ "$(sha1sum < $T/src/rows_r3.jsonl 2>/dev/null | cut -c1-12)" != 5d176e3ce9b1 ]; then
    rclone copy gdrive:dopt_backup/drc/home/dopt_9b/rows_r3/rows_r3.jsonl $T/src/ --transfers 4 -q
  fi
  [ "$(sha1sum < $T/src/rows_r3.jsonl | cut -c1-12)" = 5d176e3ce9b1 ] || { log "ABORT: rows_r3.jsonl sha1 mismatch"; exit 4; }
  rm -rf $ROWS.tmp
  ( source $B/env.sh; [ -f $B/env_pinned.sh ] && source $B/env_pinned.sh; export DOPT_CODE=$R9/harness PYTHONPATH=$R9/harness:$L
    $DOPT_PY $S2/build_rows_s2.py --score $L/score_184828,$SC2 --rows-r3 $T/src/rows_r3.jsonl \
      --out $ROWS.tmp --tokenizer $M9 ) > $T/build_rows.log 2>&1 \
    || { log "ABORT: row build failed ($(tail -2 $T/build_rows.log | tr '\n' ' ' | cut -c1-300))"; exit 4; }
  (cd $ROWS.tmp && sha1sum rows_s2.jsonl rows_s2_g27.jsonl rows_s2_mix.jsonl drops.jsonl > SHA1SUMS)
  NG=$(wc -l < $ROWS.tmp/rows_s2_g27.jsonl); NM=$(wc -l < $ROWS.tmp/rows_s2_mix.jsonl)
  # rows_s2.jsonl = the screened T4 rows (first NG lines) + the mix-in, so the two split copies and the rows_r3 copy (on Drive,
  # sha1 5d176e3ce9b1) are dropped to keep the shared space for the checkpoints; their sha1 stay in SHA1SUMS.
  echo "screened T4 rows = lines 1-$NG of rows_s2.jsonl; mix-in = the remaining $NM lines" >> $ROWS.tmp/SHA1SUMS.note
  rm -f $ROWS.tmp/rows_s2_g27.jsonl $ROWS.tmp/rows_s2_mix.jsonl $T/src/rows_r3.jsonl
  mv $ROWS.tmp $ROWS
  log "rows: $NG screened T4 + $NM mix-in = $(wc -l < $ROWS/rows_s2.jsonl) (sha1 $(cut -c1-12 $ROWS/SHA1SUMS | head -1))"
fi

# ---- 3. train
stopped "training"
if [ ! -e $RUN/DONE ]; then
  N=$(wc -l < $ROWS/rows_s2.jsonl); STEPS=$(( (N + 15) / 16 ))
  if [ ! -s $T/train_params.env ]; then
    echo "WR=$(awk -v s=$STEPS 'BEGIN { printf "%.10f", 9.5 / s }')" > $T/train_params.env
  fi
  WR=$(sed -n 's/^WR=//p' $T/train_params.env)
  [ "$(sha1sum < $INIT/adapter_model.safetensors | cut -d' ' -f1)" = $INIT_SHA1 ] || { log "ABORT: $INIT is not cs3's adapter"; exit 4; }
  log "train: $N rows, $STEPS steps of 16, warmup_ratio $WR (= 10 warm-up steps), init $INIT; newest checkpoint: $(ls -d $RUN/ckpt/step_* 2>/dev/null | sort -t_ -k2 -n | tail -1 | xargs -r basename)"
  mkdir -p $T/cache/triton $T/cache/inductor $T/cache/tilelang
  # CUDA_HOME: fla 0.5.2 runs the GDN backward through tilelang on Hopper (its Triton path is marked broken on sm90 with
  # Triton >= 3.4, fla #640); tilelang JIT-compiles with nvcc, and the env's pip nvcc 13.4 fails against its CUDA 13.0
  # runtime headers (CCCL check). The node's CUDA 13.0 toolkit gives nvcc and headers of one version (12-12 04:01 failure).
  cd $T
  CUDA_HOME=/usr/local/cuda-13.0 TILELANG_CACHE_DIR=$T/cache/tilelang \
  TRITON_CACHE_DIR=$T/cache/triton TORCHINDUCTOR_CACHE_DIR=$T/cache/inductor OMP_NUM_THREADS=8 \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=$S2/repo_2db800e \
    $KPY -m torch.distributed.run --standalone --nproc_per_node 4 -m llm_finetune.rl_dataxp.sft_rows \
    --config $S2/cfg_s2.yaml run_dir=$RUN sft.rows_file=$ROWS/rows_s2.jsonl sft.epochs=1.0 sft.lr=1.0e-4 \
    sft.warmup_ratio=$WR policy.init_adapter=$INIT grpo.kl_reference=base grpo.offload_min_tokens=70000 \
    >> $T/trainer.log 2>&1
  RC=$?
  log "train END rc=$RC: $(grep -a 'step [0-9]*/' $T/trainer.log | tail -1 | cut -c1-220)"
  [ $RC -eq 0 ] && [ -e $RUN/DONE ] && [ -s $RUN/final/adapter_model.safetensors ] || { log "ABORT: training rc $RC"; exit 24; }
  log "final adapter sha1 $(sha1sum < $RUN/final/adapter_model.safetensors | cut -c1-12)"
fi

# ---- 4. Drive copy
if [ ! -e $T/TRAIN_DONE ]; then
  mkdir -p $T/keep
  cp $ROWS/report.md $ROWS/report.json $ROWS/heads.md $ROWS/drops.jsonl $ROWS/SHA1SUMS $ROWS/SHA1SUMS.note $T/keep/ 2>/dev/null
  cp $SC2/summary.md $SC2/summary.json $T/keep/ 2>/dev/null
  cp $T/trainer.log $RUN/metrics.jsonl $RUN/config.resolved.json $T/keep/ 2>/dev/null
  cp -r $RUN/final $T/keep/final
  ~/bin/gbk.sh $T/keep orchard/home/lab27s2/keep keep >> $S2/logs/backup.log 2>&1 && log "final adapter + reports on Drive (orchard/home/lab27s2/keep)"
  touch $T/TRAIN_DONE
fi
log "done"
exit 0
