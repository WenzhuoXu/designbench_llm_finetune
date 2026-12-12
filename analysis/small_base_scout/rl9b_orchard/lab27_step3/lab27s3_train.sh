#!/bin/bash
# lab27 step 3, training (coordinator order 12-12 midday: "step 3 as the continuation of step 2 on the same recipe"; the T4
# family's own solver is used as declared, owner ruling 12-12). lab27s2_train.sh (step 2, md5 25a21ebf) with these changes:
#   1. score: round 3 (lab27_score.py, MD5SUMS_score) on run3 + run3_drc (drc's C files pulled from Drive first; waits up to
#      60 min for every round-3 unit's C file; hzn1 states have no cs3 units, as in the collection's own count)
#      -> $T/score_r3. Rounds 1 and 2 are step 2's score dirs (score_184828, step2/work/score_r2), read only.
#   2. rows: build_rows_s2.py unchanged (same builder; --score r1,r2,r3) on score_184828 + step2/work/score_r2 + score_r3,
#      plus ALL of rows_r3 (sha1 5d176e3ce9b1) -> $T/rows/rows_s3.jsonl (= the builder's rows_s2.jsonl: screened T4 rows of
#      rounds 1-3, then the mix-in).
#   3. train: sft_rows (2db800e) under torchrun on 4 GPUs from cs3's adapter (adapters/run3/final, sha1 072eadbc1d5d, as step 2;
#      coordinator 12-12 12:30: one pass over all rows from cs3, not a second pass from the step-2 adapter),
#      step 2's values: 1 epoch, 16 rows per step, lr 1e-4, 10 warm-up steps (warmup_ratio 9.5 / steps), cosine to 0,
#      LoRA r 64 / alpha 32 -> $T/run/final; resumes from the newest checkpoint (every 10 steps).
#   4. Drive copy to orchard/home/lab27s3/keep; $T/TRAIN_DONE.
#   HOME of every python process (score, build, trainer) is $T/cache/home with the caches under $T/cache (coordinator
#   12-12: nothing a stage runs writes under $HOME); rclone and gbk.sh keep the real HOME (their config lives there).
# STOP: lab27/step3/STOP (checked between steps; the stage also stops the running step on it).
set -uo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; L=$R9/lab27; S2=$L/step2; S3=$L/step3; B=$W/dopt/solvers; M9=$R9/merged_run3
T=${S3_WORK:-$S3/work}; ROWS=$T/rows; RUN=$T/run; SC3=$T/score_r3
SC1=$L/score_184828; SC2=$S2/work/score_r2
INIT=$R9/adapters/run3/final; INIT_SHA1=072eadbc1d5d2c8d522f425108648031b1445b63
KPY=$W/envs/kshot/bin/python
LOG=$S3/LOG.txt
mkdir -p $T $S3/logs $T/cache/home $T/cache/triton $T/cache/inductor $T/cache/tilelang
# step 2's JIT caches (triton, tilelang) as the starting content of step 3's cache dirs
[ -e $T/cache/.seeded ] || { cp -r --preserve=timestamps $S2/work/cache/triton $S2/work/cache/tilelang $T/cache/ 2>/dev/null; touch $T/cache/.seeded; }
log() { echo "=== $(date '+%F %T') [lab27s3 train] $*" | tee -a $LOG; }
stopped() { [ -e $S3/STOP ] && { log "STOP present: ending before '$1'"; exit 0; }; return 0; }
export HF_HOME=$W/hf_home HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 \
  PYTHONDONTWRITEBYTECODE=1
CH=$T/cache/home
PYHOME="HOME=$CH TRITON_HOME=$CH TRITON_CACHE_DIR=$T/cache/triton TORCHINDUCTOR_CACHE_DIR=$T/cache/inductor \
TILELANG_CACHE_DIR=$T/cache/tilelang CUDA_CACHE_PATH=$CH/.nv/ComputeCache MPLCONFIGDIR=$CH/.config/matplotlib \
NUMBA_CACHE_DIR=$CH/.cache/numba XDG_CACHE_HOME=$CH/.cache"
cd $S2 && md5sum -c --quiet MD5SUMS_s2 || { log "ABORT: MD5SUMS_s2 check failed"; exit 2; }
cd $S3 && md5sum -c --quiet MD5SUMS_s3 || { log "ABORT: MD5SUMS_s3 check failed"; exit 2; }
for d in $SC1 $SC2; do [ -s $d/states_scored.jsonl ] || { log "ABORT: $d/states_scored.jsonl missing"; exit 4; }; done
log "start on $(hostname -s) job ${SLURM_JOB_ID:-none}; GPUs ${CUDA_VISIBLE_DEVICES:-?}; out $T"

# ---- 1. round-3 score
stopped "round-3 score"
if [ ! -s $SC3/summary.json ]; then
  missing() { env $PYHOME $KPY -I -c "
import json, os, sys
L = sys.argv[1]
n = 0
for line in open(L + '/states_lab27_r3.jsonl'):
    if not line.strip():
        continue
    e = json.loads(line)
    us = ['g27_0', 'g27_1'] + ([] if e.get('hzn1') else ['cs3_1', 'cs3_2', 'cs3_3'])
    for u in us:
        f = '%s__%s.jsonl' % (e['sid'], u)
        n += not (os.path.exists(L + '/run3/C/' + f) or os.path.exists(L + '/run3_drc/C/' + f))
print(n)" $L; }
  mkdir -p $L/run3_drc/C
  for i in $(seq 1 13); do
    rclone copy gdrive:dopt_backup/lab27/drc_run3/C $L/run3_drc/C --transfers 8 -q
    MISS=$(missing)
    [ "$MISS" = 0 ] && break
    [ $i -lt 13 ] && { log "round 3: $MISS units without a C file yet (drc sync); next look in 5 min"; sleep 300; }
  done
  log "round 3: units without a C file: $MISS (orchard C $(ls $L/run3/C | wc -l), drc C $(ls $L/run3_drc/C | wc -l)); scoring"
  (cd $L && md5sum -c --quiet MD5SUMS_score) || { log "ABORT: lab27 MD5SUMS_score check failed"; exit 2; }
  rm -rf $SC3.tmp
  ( export DOPT_CODE=$R9/harness; source $B/env.sh; [ -f $B/env_pinned.sh ] && source $B/env_pinned.sh
    export DOPT_CODE=$R9/harness PYTHONPATH=$R9/harness:$L
    cd $R9/harness && env $PYHOME $DOPT_PY $L/lab27_score.py --states $L/states_lab27_r3.jsonl --pool $R9/pool_r3h_9b \
      --runs $L/run3,$L/run3_drc --tokenizer $M9 --out $SC3.tmp --workers 30 ) > $T/score_r3.log 2>&1 \
    || { log "ABORT: round-3 score failed ($(tail -2 $T/score_r3.log | tr '\n' ' ' | cut -c1-300))"; exit 4; }
  mv $SC3.tmp $SC3
  log "round 3 scored: $($KPY -I -c "import json; s=json.load(open('$SC3/summary.json')); print('states', s['states_complete'], 'rows', s['rows'])")"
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
    env $PYHOME $DOPT_PY $S3/build_rows_s2.py --score $SC1,$SC2,$SC3 --rows-r3 $T/src/rows_r3.jsonl \
      --out $ROWS.tmp --tokenizer $M9 ) > $T/build_rows.log 2>&1 \
    || { log "ABORT: row build failed ($(tail -2 $T/build_rows.log | tr '\n' ' ' | cut -c1-300))"; exit 4; }
  mv $ROWS.tmp/rows_s2.jsonl $ROWS.tmp/rows_s3.jsonl
  (cd $ROWS.tmp && sha1sum rows_s3.jsonl rows_s2_g27.jsonl rows_s2_mix.jsonl drops.jsonl > SHA1SUMS)
  NG=$(wc -l < $ROWS.tmp/rows_s2_g27.jsonl); NM=$(wc -l < $ROWS.tmp/rows_s2_mix.jsonl)
  BYR=$(grep -o '"lab27_round": "r[0-9]"' $ROWS.tmp/rows_s2_g27.jsonl | sort | uniq -c | awk '{printf "%s %s; ", $3, $1}' | tr -d '"')
  # rows_s3.jsonl = the screened T4 rows (first NG lines) + the mix-in, so the two split copies and the rows_r3 copy (on Drive,
  # sha1 5d176e3ce9b1) are dropped to keep the shared space for the checkpoints; their sha1 stay in SHA1SUMS.
  echo "screened T4 rows = lines 1-$NG of rows_s3.jsonl ($BYR); mix-in = the remaining $NM lines" >> $ROWS.tmp/SHA1SUMS.note
  rm -f $ROWS.tmp/rows_s2_g27.jsonl $ROWS.tmp/rows_s2_mix.jsonl $T/src/rows_r3.jsonl
  mv $ROWS.tmp $ROWS
  N=$(wc -l < $ROWS/rows_s3.jsonl)
  log "rows: $NG screened T4 ($BYR) + $NM mix-in = $N, $(( (N + 15) / 16 )) steps of 16 (sha1 $(cut -c1-12 $ROWS/SHA1SUMS | head -1))"
fi

# ---- 3. train
stopped "training"
if [ ! -e $RUN/DONE ]; then
  N=$(wc -l < $ROWS/rows_s3.jsonl); STEPS=$(( (N + 15) / 16 ))
  if [ ! -s $T/train_params.env ]; then
    echo "WR=$(awk -v s=$STEPS 'BEGIN { printf "%.10f", 9.5 / s }')" > $T/train_params.env
  fi
  WR=$(sed -n 's/^WR=//p' $T/train_params.env)
  [ "$(sha1sum < $INIT/adapter_model.safetensors | cut -d' ' -f1)" = $INIT_SHA1 ] || { log "ABORT: $INIT is not cs3's adapter"; exit 4; }
  log "train: $N rows, $STEPS steps of 16, warmup_ratio $WR (= 10 warm-up steps), init $INIT; newest checkpoint: $(ls -d $RUN/ckpt/step_* 2>/dev/null | grep -v '\.tmp$' | sort -t_ -k2 -n | tail -1 | xargs -r basename)"
  # CUDA_HOME: fla 0.5.2 runs the GDN backward through tilelang on Hopper; the node's CUDA 13.0 toolkit (step 2, 12-12 04:01)
  cd $T
  env $PYHOME CUDA_HOME=/usr/local/cuda-13.0 OMP_NUM_THREADS=8 \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=$S2/repo_2db800e \
    $KPY -m torch.distributed.run --standalone --nproc_per_node 4 -m llm_finetune.rl_dataxp.sft_rows \
    --config $S3/cfg_s3.yaml run_dir=$RUN sft.rows_file=$ROWS/rows_s3.jsonl sft.epochs=1.0 sft.lr=1.0e-4 \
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
  cp $SC3/summary.md $SC3/summary.json $T/keep/ 2>/dev/null
  cp $T/trainer.log $RUN/metrics.jsonl $RUN/config.resolved.json $T/keep/ 2>/dev/null
  cp -r $RUN/final $T/keep/final
  ~/bin/gbk.sh $T/keep orchard/home/lab27s3/keep keep >> $S3/logs/backup.log 2>&1 && log "final adapter + reports on Drive (orchard/home/lab27s3/keep)"
  touch $T/TRAIN_DONE
fi
log "done"
exit 0
