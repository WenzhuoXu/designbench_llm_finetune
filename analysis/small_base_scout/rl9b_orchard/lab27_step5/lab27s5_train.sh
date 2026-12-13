#!/bin/bash
# lab27 step 5, training (coordinator 12-13 07:4x: "stage 82 = step-5 training on A + B + C"; init cs3 adapter, trainer
# settings as step 4). lab27s4_train.sh with these changes:
#   1. score: round 5 (lab27_score.py, MD5SUMS_score) on run5 with the round-5 pool (r5work/pool), with harness_r5 (T4 =
#      ThermalEnvR2 rev2, T2pub registered) -> $T/score_r5. Starts only when every round-5 unit has its C file, else exit 4.
#   2. rows: A = build_rows_s5.py (build_rows_s2.py with families T4 + T2pub, no mix-in) on score_r5; B and C = the
#      precomputed rev2 files $BC/rows_B.jsonl and rows_C.jsonl (s5_rev2.py + s5_rows_bc.py; sha1 in $BC/SHA1SUMS_bc,
#      checked) -> $T/rows/rows_s5.jsonl = A, then B, then C (the trainer shuffles).
#      If A holds fewer than 100 T2pub rows, the run holds before training (lab27/step5/HOLD_T2PUB) until lab27/step5/GO
#      (train) or STOP appears, at most 120 min, then exit 5 (resumable).
#   3. train: as step 4 (cs3's adapter adapters/run3/final sha1 072eadbc1d5d, one pass over all rows; 16 rows per step,
#      lr 1e-4, 10 warm-up steps, cosine to 0, LoRA r 64 / alpha 32; cfg_s5.yaml = cfg_s4.yaml) -> $T/run/final.
#   4. Drive copy to orchard/home/lab27s5/keep; $T/TRAIN_DONE.
# STOP: lab27/step5/STOP (checked between steps; the stage also stops the running step on it).
set -uo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; L=$R9/lab27; S2=$L/step2; S5=$L/step5; B=$W/dopt/solvers; M9=$R9/merged_run3
H5=$L/r5/harness_r5; BC=$S5/bc
T=${S5_WORK:-$S5/work}; ROWS=$T/rows; RUN=$T/run; SC5=$T/score_r5
INIT=$R9/adapters/run3/final; INIT_SHA1=072eadbc1d5d2c8d522f425108648031b1445b63
KPY=$W/envs/kshot/bin/python
LOG=$S5/LOG.txt
mkdir -p $T $S5/logs $T/cache/home $T/cache/triton $T/cache/inductor $T/cache/tilelang
[ -e $T/cache/.seeded ] || { cp -r --preserve=timestamps $L/step4/work/cache/triton $L/step4/work/cache/tilelang $T/cache/ 2>/dev/null; touch $T/cache/.seeded; }
log() { echo "=== $(date '+%F %T') [lab27s5 train] $*" | tee -a $LOG; }
stopped() { [ -e $S5/STOP ] && { log "STOP present: ending before '$1'"; exit 0; }; return 0; }
export HF_HOME=$W/hf_home HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 \
  PYTHONDONTWRITEBYTECODE=1
CH=$T/cache/home
PYHOME="HOME=$CH TRITON_HOME=$CH TRITON_CACHE_DIR=$T/cache/triton TORCHINDUCTOR_CACHE_DIR=$T/cache/inductor \
TILELANG_CACHE_DIR=$T/cache/tilelang CUDA_CACHE_PATH=$CH/.nv/ComputeCache MPLCONFIGDIR=$CH/.config/matplotlib \
NUMBA_CACHE_DIR=$CH/.cache/numba XDG_CACHE_HOME=$CH/.cache"
cd $S2 && md5sum -c --quiet MD5SUMS_s2 || { log "ABORT: MD5SUMS_s2 check failed"; exit 2; }
cd $S5 && md5sum -c --quiet MD5SUMS_s5 || { log "ABORT: MD5SUMS_s5 check failed"; exit 2; }
cd $BC && sha1sum -c --quiet SHA1SUMS_bc || { log "ABORT: SHA1SUMS_bc check failed (groups B, C)"; exit 2; }
log "start on $(hostname -s) job ${SLURM_JOB_ID:-none}; GPUs ${CUDA_VISIBLE_DEVICES:-?}; out $T"

# ---- 1. round-5 score
stopped "round-5 score"
if [ ! -s $SC5/summary.json ]; then
  [ -s $L/states_lab27_r5.jsonl ] && [ -s $L/r5work/pool/pool.jsonl ] || { log "ABORT: round-5 states or pool missing"; exit 4; }
  MISS=$(env $PYHOME $KPY -I -c "
import json, os, sys
L = sys.argv[1]
n = 0
for line in open(L + '/states_lab27_r5.jsonl'):
    if not line.strip():
        continue
    e = json.loads(line)
    us = ['g27_0', 'g27_1'] + ([] if e.get('hzn1') else ['cs3_1', 'cs3_2', 'cs3_3'])
    for u in us:
        n += not os.path.exists(L + '/run5/C/%s__%s.jsonl' % (e['sid'], u))
print(n)" $L)
  [ "$MISS" = 0 ] || { log "ABORT: round 5 has $MISS units without a C file (stage 81 not finished); no training without round 5"; exit 4; }
  log "round 5: every unit has its C file ($(ls $L/run5/C | wc -l) files); scoring"
  (cd $L && md5sum -c --quiet MD5SUMS_score) || { log "ABORT: lab27 MD5SUMS_score check failed"; exit 2; }
  rm -rf $SC5.tmp
  ( export DOPT_CODE=$H5; source $B/env.sh; [ -f $B/env_pinned.sh ] && source $B/env_pinned.sh
    export DOPT_CODE=$H5 PYTHONPATH=$H5:$L
    cd $H5 && env $PYHOME $DOPT_PY $L/lab27_score.py --states $L/states_lab27_r5.jsonl --pool $L/r5work/pool \
      --runs $L/run5 --tokenizer $M9 --out $SC5.tmp --workers 30 ) > $T/score_r5.log 2>&1 \
    || { log "ABORT: round-5 score failed ($(tail -2 $T/score_r5.log | tr '\n' ' ' | cut -c1-300))"; exit 4; }
  mv $SC5.tmp $SC5
  log "round 5 scored: $($KPY -I -c "
import json, collections
s = json.load(open('$SC5/summary.json')); c = collections.Counter(); w = collections.Counter()
for l in open('$SC5/states_scored.jsonl'):
    r = json.loads(l); c[r['family']] += 1; w[r['family']] += sum(1 for x in r['U_g27'] if x > max(r['U_cs3']) + 1e-12) == 2
print('states', dict(c), 'both-rule states', dict(w), 'rows', s['rows'])")"
fi
# ---- 2. rows
stopped "rows"
if [ ! -s $ROWS/SHA1SUMS ]; then
  rm -rf $ROWS.tmp
  ( source $B/env.sh; [ -f $B/env_pinned.sh ] && source $B/env_pinned.sh; export DOPT_CODE=$H5 PYTHONPATH=$H5:$L
    cd $H5 && env $PYHOME $DOPT_PY $S5/build_rows_s5.py --score $SC5 --out $ROWS.tmp/A --tokenizer $M9 ) > $T/build_rows.log 2>&1 \
    || { log "ABORT: group-A row build failed ($(tail -2 $T/build_rows.log | tr '\n' ' ' | cut -c1-300))"; exit 4; }
  mv $ROWS.tmp/A/rows_s2_g27.jsonl $ROWS.tmp/rows_A.jsonl
  cat $ROWS.tmp/rows_A.jsonl $BC/rows_B.jsonl $BC/rows_C.jsonl > $ROWS.tmp/rows_s5.jsonl
  NA=$(wc -l < $ROWS.tmp/rows_A.jsonl); NB=$(wc -l < $BC/rows_B.jsonl); NC=$(wc -l < $BC/rows_C.jsonl)
  (cd $ROWS.tmp && sha1sum rows_s5.jsonl rows_A.jsonl > SHA1SUMS && cat $BC/SHA1SUMS_bc >> SHA1SUMS)
  echo "rows_s5.jsonl = A lines 1-$NA (round 5), B lines $((NA + 1))-$((NA + NB)) (rounds 1-4 on rev2), C the remaining $NC (rows_r3 mix-in)" > $ROWS.tmp/SHA1SUMS.note
  rm -f $ROWS.tmp/A/rows_s2.jsonl $ROWS.tmp/A/rows_s2_mix.jsonl
  mv $ROWS.tmp $ROWS
  N=$(wc -l < $ROWS/rows_s5.jsonl)
  TOK=$($KPY -I -c "
import json, collections, sys
t = collections.Counter(); n = collections.Counter()
for g, p in (('A', sys.argv[1]), ('B', sys.argv[2]), ('C', sys.argv[3])):
    for l in open(p):
        r = json.loads(l); k = g + ' ' + r.get('family_id', '?')
        n[k] += 1; t[k] += len(r['prompt_ids']) + len(r['completion_ids'])
print('; '.join('%s %d rows %.2fM tok' % (k, n[k], t[k] / 1e6) for k in sorted(n)), '| all %.2fM tok' % (sum(t.values()) / 1e6))" $ROWS/rows_A.jsonl $BC/rows_B.jsonl $BC/rows_C.jsonl)
  echo "$TOK" > $ROWS/tokens.txt
  log "rows: A $NA + B $NB + C $NC = $N, $(( (N + 15) / 16 )) steps of 16; $TOK"
fi
NT2=$(grep -c '"family_id": "T2pub"' $ROWS/rows_A.jsonl)
if [ "$NT2" -lt 100 ] && [ ! -e $S5/GO ] && [ ! -e $RUN/DONE ]; then
  touch $S5/HOLD_T2PUB
  log "HOLD: group A has $NT2 T2pub rows (< 100); waiting for lab27/step5/GO (train) or STOP, at most 120 min"
  for i in $(seq 1 240); do
    [ -e $S5/GO ] && break
    stopped "training (held)"
    sleep 30
  done
  [ -e $S5/GO ] || { log "HOLD: no GO after 120 min; exit 5 (rows kept; resumable)"; exit 5; }
  log "GO present: training"
fi

# ---- 3. train
stopped "training"
if [ ! -e $RUN/DONE ]; then
  N=$(wc -l < $ROWS/rows_s5.jsonl); STEPS=$(( (N + 15) / 16 ))
  if [ ! -s $T/train_params.env ]; then
    echo "WR=$(awk -v s=$STEPS 'BEGIN { printf "%.10f", 9.5 / s }')" > $T/train_params.env
  fi
  WR=$(sed -n 's/^WR=//p' $T/train_params.env)
  [ "$(sha1sum < $INIT/adapter_model.safetensors | cut -d' ' -f1)" = $INIT_SHA1 ] || { log "ABORT: $INIT is not cs3's adapter"; exit 4; }
  log "train: $N rows, $STEPS steps of 16, warmup_ratio $WR (= 10 warm-up steps), init $INIT; newest checkpoint: $(ls -d $RUN/ckpt/step_* 2>/dev/null | grep -v '\.tmp$' | sort -t_ -k2 -n | tail -1 | xargs -r basename)"
  cd $T
  env $PYHOME CUDA_HOME=/usr/local/cuda-13.0 OMP_NUM_THREADS=8 \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=$S2/repo_2db800e \
    $KPY -m torch.distributed.run --standalone --nproc_per_node 4 -m llm_finetune.rl_dataxp.sft_rows \
    --config $S5/cfg_s5.yaml run_dir=$RUN sft.rows_file=$ROWS/rows_s5.jsonl sft.epochs=1.0 sft.lr=1.0e-4 \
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
  cp $ROWS/A/report.md $T/keep/report_A.md 2>/dev/null; cp $ROWS/A/report.json $T/keep/report_A.json 2>/dev/null
  cp $ROWS/A/heads.md $ROWS/A/drops.jsonl $ROWS/SHA1SUMS $ROWS/SHA1SUMS.note $ROWS/tokens.txt $T/keep/ 2>/dev/null
  cp $BC/report_bc.md $BC/report_bc.json $BC/drops_B.jsonl $BC/drops_C_T4.jsonl $T/keep/ 2>/dev/null
  cp $SC5/summary.md $SC5/summary.json $T/keep/ 2>/dev/null
  cp $T/trainer.log $RUN/metrics.jsonl $RUN/config.resolved.json $T/keep/ 2>/dev/null
  cp -r $RUN/final $T/keep/final
  ~/bin/gbk.sh $T/keep orchard/home/lab27s5/keep keep >> $S5/logs/backup.log 2>&1 && log "final adapter + reports on Drive (orchard/home/lab27s5/keep)"
  touch $T/TRAIN_DONE
fi
log "done"
exit 0
