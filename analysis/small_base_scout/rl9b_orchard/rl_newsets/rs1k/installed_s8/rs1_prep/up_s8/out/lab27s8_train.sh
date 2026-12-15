#!/bin/bash
# lab27 step 8 on Orchard (training path of 12-14 23:55, analysis/training_path_20261215/PATH.md: cs3 -> lab27 step 8 (SFT)
# -> rs1k (RL, start = step 8) -> t4d1). The training step of lab27s7_train.sh (md5 12d7d78f, its section 3) with step-8
# rows, and nothing else of step 7: no collection wait, no scoring, no row build, no held-out measurement (step 8 is
# measured on drc). Then the start of the RL stage behind it.
#   1. rows: $T/rows/rows_s8.jsonl, built at install = step 7's rows_s7.jsonl (9,120 lines, sha1 f803116e) then the Flash
#      T1pub file rows_t1c.jsonl (574 lines, sha1 936081fb; Drive lab27/x2_flash/score_1214_2203/t1c) four times, step 7's
#      NREP=4 rule: 11,416 lines, sha1 9b928884b89772cfd43575755d02625ede1bcf19 (the file the drc run trains on). Checked
#      at every start; the stage does not train on another file.
#   2. train: as step 7 (init cs3's adapter adapters/run3/final sha1 072eadbc1d5d from step 0, one pass, 16 rows per step
#      = 714 steps, lr 1e-4, 10 warm-up steps (warmup_ratio 9.5 / steps, step 7's rule), cosine to 0, LoRA r 64 / alpha 32;
#      step 7's cfg_s7.yaml (md5 400b4f3e) and command line; a full checkpoint every 10 steps, resumed from the newest
#      complete one) -> $T/run/final. Beside the trainer s8_ckpt_backup_loop.sh sends every complete checkpoint whose
#      step is a multiple of 50 to Drive lab27/step8/orchard_ckpt (the recovery kit's loop of step 7).
#   3. Drive: final adapter + reports to gdrive:dopt_backup/lab27/step8/orchard_keep (gbk.sh, md5-checked). A push that
#      does not pass is logged and the files stay in $T/keep; the stage goes on.
#   4. stored merged start: $R9/merged_lab27s8 = the final adapter merged on the Qwen3.5-9B snapshot (merge_sft_adapter.py,
#      248 modules, as merged_run3 was built for cs3), MERGE.json, and $R9/merged_lab27s8.SHA1SUMS (the shards with the
#      sha1 the merge script took when it wrote them, the other files hashed here).
#   5. last: rs1_prep/START_rs1k2.env = START_rs1k2.env.lab27s8 of this directory, by temp name + mv. Stage 98a waits for
#      that file and starts on it.
# STOP: lab27/step8/STOP (checked between steps; the stage also stops the running step on it).
# Exit codes: 0 done (or STOP); 2 files changed (MD5SUMS_s2 / MD5SUMS_s8 / cfg_s7.yaml / rows); 4 init adapter; 5 merge or
# start file; 24 training.
set -uo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; L=$R9/lab27; S2=$L/step2; S7=$L/step7; S8=$L/step8; P=$R9/rs1_prep
T=${S8_WORK:-$S8/work}; ROWS=$T/rows; RUN=$T/run
INIT=$R9/adapters/run3/final; INIT_SHA1=072eadbc1d5d2c8d522f425108648031b1445b63
ROWS_SHA1=9b928884b89772cfd43575755d02625ede1bcf19; NROWS=11416
BASE=$W/hf/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a
MS=$R9/rl9beval_orch/drc/rl9beval/src/merge_sft_adapter.py
MERGED=$R9/merged_lab27s8; STF=$P/START_rs1k2.env
KPY=$W/envs/kshot/bin/python
LOG=$S8/LOG.txt
mkdir -p $T $S8/logs $T/cache/home $T/cache/triton $T/cache/inductor $T/cache/tilelang
[ -e $T/cache/.seeded ] || { cp -r --preserve=timestamps $S7/work/cache/triton $S7/work/cache/tilelang $T/cache/ 2>/dev/null; touch $T/cache/.seeded; }
log() { echo "=== $(date '+%F %T') [lab27s8 train] $*" | tee -a $LOG; }
stopped() { [ -e $S8/STOP ] && { log "STOP present: ending before '$1'"; exit 0; }; return 0; }
export HF_HOME=$W/hf_home HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 \
  PYTHONDONTWRITEBYTECODE=1 RCLONE=/usr/bin/rclone
CH=$T/cache/home
PYHOME="HOME=$CH TRITON_HOME=$CH TRITON_CACHE_DIR=$T/cache/triton TORCHINDUCTOR_CACHE_DIR=$T/cache/inductor \
TILELANG_CACHE_DIR=$T/cache/tilelang CUDA_CACHE_PATH=$CH/.nv/ComputeCache MPLCONFIGDIR=$CH/.config/matplotlib \
NUMBA_CACHE_DIR=$CH/.cache/numba XDG_CACHE_HOME=$CH/.cache"
cd $S2 && md5sum -c --quiet MD5SUMS_s2 || { log "ABORT: MD5SUMS_s2 check failed"; exit 2; }
cd $S8 && md5sum -c --quiet MD5SUMS_s8 || { log "ABORT: MD5SUMS_s8 check failed"; exit 2; }
[ "$(md5sum < $S7/cfg_s7.yaml | cut -d' ' -f1)" = 400b4f3e104242ec33b4c33ebc8f6e64 ] || { log "ABORT: $S7/cfg_s7.yaml is not step 7's config"; exit 2; }
log "start on $(hostname -s) job ${SLURM_JOB_ID:-none}; GPUs ${CUDA_VISIBLE_DEVICES:-?}; out $T"

# ---- 1. rows (built at install)
if [ ! -e $RUN/DONE ]; then
  [ "$(wc -l < $ROWS/rows_s8.jsonl)" -eq $NROWS ] && [ "$(sha1sum < $ROWS/rows_s8.jsonl | cut -d' ' -f1)" = $ROWS_SHA1 ] \
    || { log "ABORT: $ROWS/rows_s8.jsonl is not the $NROWS-line file with sha1 $ROWS_SHA1"; exit 2; }
fi

# ---- 2. train (lab27s7_train.sh section 3)
stopped "training"
if [ ! -e $RUN/DONE ]; then
  N=$NROWS; STEPS=$(( (N + 15) / 16 ))
  if [ ! -s $T/train_params.env ]; then
    echo "WR=$(awk -v s=$STEPS 'BEGIN { printf "%.10f", 9.5 / s }')" > $T/train_params.env
  fi
  WR=$(sed -n 's/^WR=//p' $T/train_params.env)
  [ "$(sha1sum < $INIT/adapter_model.safetensors | cut -d' ' -f1)" = $INIT_SHA1 ] || { log "ABORT: $INIT is not cs3's adapter"; exit 4; }
  log "train: $N rows, $STEPS steps of 16, warmup_ratio $WR (= 10 warm-up steps), init $INIT; newest checkpoint: $(ls -d $RUN/ckpt/step_* 2>/dev/null | grep -v '\.tmp$' | sort -t_ -k2 -n | tail -1 | xargs -r basename)"
  bash $S8/s8_ckpt_backup_loop.sh $$ >> $S8/logs/ckpt_backup.log 2>&1 &
  BK=$!
  cd $T
  env $PYHOME CUDA_HOME=/usr/local/cuda-13.0 OMP_NUM_THREADS=8 \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=$S2/repo_2db800e \
    $KPY -m torch.distributed.run --standalone --nproc_per_node 4 -m llm_finetune.rl_dataxp.sft_rows \
    --config $S7/cfg_s7.yaml run_dir=$RUN sft.rows_file=$ROWS/rows_s8.jsonl sft.epochs=1.0 sft.lr=1.0e-4 \
    sft.warmup_ratio=$WR policy.init_adapter=$INIT grpo.kl_reference=base grpo.offload_min_tokens=70000 \
    >> $T/trainer.log 2>&1
  RC=$?
  kill $BK 2>/dev/null
  log "train END rc=$RC: $(grep -a 'step [0-9]*/' $T/trainer.log | tail -1 | cut -c1-220)"
  [ $RC -eq 0 ] && [ -e $RUN/DONE ] && [ -s $RUN/final/adapter_model.safetensors ] || { log "ABORT: training rc $RC"; exit 24; }
  log "final adapter sha1 $(sha1sum < $RUN/final/adapter_model.safetensors | cut -c1-12)"
fi

# ---- 3. Drive copy
if [ ! -e $T/TRAIN_DONE ]; then
  mkdir -p $T/keep
  cp $ROWS/SHA1SUMS $ROWS/SHA1SUMS.note $T/trainer.log $RUN/metrics.jsonl $RUN/config.resolved.json $T/keep/ 2>/dev/null
  [ -d $T/keep/final ] || cp -r $RUN/final $T/keep/final
  ~/bin/gbk.sh $T/keep lab27/step8/orchard_keep keep >> $S8/logs/backup.log 2>&1 \
    && log "final adapter + reports on Drive (lab27/step8/orchard_keep)" \
    || log "Drive push of keep/ did not pass (lab27/step8/orchard_keep; files kept in $T/keep; $(tail -1 $S8/logs/backup.log | cut -c1-200))"
  touch $T/TRAIN_DONE
fi

# ---- 4. the stored merged start (as merged_run3 for cs3: the step-8 adapter is an adapter on the base model)
stopped "merge"
FSHA=$(sha1sum < $RUN/final/adapter_model.safetensors | cut -d' ' -f1)
if ! { [ -s $MERGED/MERGE.json ] && grep -q "$FSHA" $MERGED/MERGE.json; }; then
  [ ! -e $MERGED ] || { log "ABORT: $MERGED exists without a MERGE.json of adapter $FSHA"; exit 5; }
  MC="env HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=8 $PYHOME $KPY -I $MS --base $BASE --adapter $RUN/final --out $MERGED --expect-modules 248"
  log "merging $RUN/final (sha1 ${FSHA:0:12}) into $MERGED"
  bash -c "$MC --dry-run && exec $MC" > $S8/logs/merge_${SLURM_JOB_ID:-x}.log 2>&1 \
    && [ -s $MERGED/MERGE.json ] && grep -q "$FSHA" $MERGED/MERGE.json \
    || { log "ABORT: merge failed ($(tail -2 $S8/logs/merge_${SLURM_JOB_ID:-x}.log | tr '\n' ' ' | cut -c1-300))"; exit 5; }
  log "merged: $(tail -1 $S8/logs/merge_${SLURM_JOB_ID:-x}.log | cut -c1-200)"
fi
if [ ! -s $MERGED.SHA1SUMS ]; then
  python3 -c '
import hashlib, json, os, sys
m, out = sys.argv[1], sys.argv[2]
sh = json.load(open(os.path.join(m, "MERGE.json")))["shards"]
def sha1(p):
    h = hashlib.sha1()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()
names = sorted(os.listdir(m))
assert len(sh) == 4 and all(n in names for n in sh), sh
open(out, "w").write("".join("%s  ./%s\n" % (sh[n] if n in sh else sha1(os.path.join(m, n)), n) for n in names))' \
    $MERGED $MERGED.SHA1SUMS.tmp && [ "$(wc -l < $MERGED.SHA1SUMS.tmp)" -eq 17 ] && mv $MERGED.SHA1SUMS.tmp $MERGED.SHA1SUMS \
    || { log "ABORT: $MERGED.SHA1SUMS not written"; exit 5; }
  log "$MERGED.SHA1SUMS written (17 files)"
fi

# ---- 5. the start file of stage 98a, last
if [ -s $STF ]; then
  grep -qx "START_MODEL=$MERGED" $STF || { log "ABORT: $STF exists and does not name $MERGED"; exit 5; }
else
  cp $S8/START_rs1k2.env.lab27s8 $P/.START_rs1k2.env.tmp && mv $P/.START_rs1k2.env.tmp $STF || { log "ABORT: $STF not written"; exit 5; }
  log "start file written: $STF (sha1 $(sha1sum < $STF | cut -c1-12)), START_MODEL $MERGED"
fi
log "done"
exit 0
