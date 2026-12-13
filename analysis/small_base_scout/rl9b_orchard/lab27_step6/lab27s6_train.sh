#!/bin/bash
# lab27 step 6, training (coordinator 12-13 17:0x: "Step 6 = the step-5 recipe unchanged (init cs3 adapters/run3/final, same
# trainer settings, one pass) on the step-5 row set as built (8,024 rows) plus every T1pub row from both-rule states (drc +
# Orchard), built by the round-5 row builder with the reward units already decided"). lab27s5_train.sh with these changes:
#   0. collection: every unit of the 375 drawn T1pub states (states_t1pub_v3.jsonl: drc's first 82 of the draw order, Orchard's
#      293) has its done marker and C file in lab27/t1c/run (Orchard) or lab27/t1c/run_drc (drc, pulled from
#      gdrive:dopt_backup/lab27/drc_t1c on this node after stage 84's node sync has ended); checked every 10 min with a pull,
#      at most 120 min, else exit 4 (resumable; nothing scored).
#   1. score: lab27_score.py (MD5SUMS_score) on the 375 states with s_P = 2|better - ordinary| from the 09:42 train file
#      (t1c_yield.py prep; improve reward 0.5 x gain / |better - ordinary|; repair cell as coded), pool lab27/t1c/pool2,
#      runs run + run_drc, harness lab27/t1c/harness_t1c (T1pub), the T1pub solver stack env -> $T/score_t1c (+ yield.md).
#   2. rows: build_rows_t1c.py (build_rows_s5.py's screening with family T1pub; P on a repair continuation that ends with no
#      feasible design follows the parent path to the held design of lab27_reward's repair cell; then the row checks R1-R5 of
#      binding rule 3, R5 against the step-5 rows) -> $T/rows/t1c; rows_s6.jsonl = step-5 rows_s5.jsonl (8,024 rows, sha1
#      checked against step5/work/rows/SHA1SUMS), then the T1pub rows file four times (coordinator 12-13 17:5x: "the T1pub
#      rows file enters the training file four times", after the builder's duplicate and one-target-per-state drops; the
#      trainer shuffles; the step count, and with it the cosine length, follows the line count).
#   3. train: as step 5 (cs3's adapter adapters/run3/final sha1 072eadbc1d5d, one pass over all rows; 16 rows per step,
#      lr 1e-4, 10 warm-up steps, cosine to 0, LoRA r 64 / alpha 32; cfg_s6.yaml = cfg_s5.yaml; a full checkpoint every 10
#      steps, resumed from the newest complete one) -> $T/run/final.
#   4. Drive copy to orchard/home/lab27s6/keep; $T/TRAIN_DONE.
# STOP: lab27/step6/STOP (checked between steps; the stage also stops the running step on it).
set -uo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; L=$R9/lab27; S2=$L/step2; S5=$L/step5; S6=$L/step6; X=$L/t1c
B=$W/dopt/solvers; M9=$R9/merged_run3; H=$X/harness_t1c
T=${S6_WORK:-$S6/work}; ROWS=$T/rows; RUN=$T/run; SC=$T/score_t1c
INIT=$R9/adapters/run3/final; INIT_SHA1=072eadbc1d5d2c8d522f425108648031b1445b63
R5ROWS=$S5/work/rows/rows_s5.jsonl
KPY=$W/envs/kshot/bin/python
LOG=$S6/LOG.txt
mkdir -p $T $S6/logs $T/cache/home $T/cache/triton $T/cache/inductor $T/cache/tilelang
[ -e $T/cache/.seeded ] || { cp -r --preserve=timestamps $S5/work/cache/triton $S5/work/cache/tilelang $T/cache/ 2>/dev/null; touch $T/cache/.seeded; }
log() { echo "=== $(date '+%F %T') [lab27s6 train] $*" | tee -a $LOG; }
stopped() { [ -e $S6/STOP ] && { log "STOP present: ending before '$1'"; exit 0; }; return 0; }
export HF_HOME=$W/hf_home HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 \
  PYTHONDONTWRITEBYTECODE=1
CH=$T/cache/home
PYHOME="HOME=$CH TRITON_HOME=$CH TRITON_CACHE_DIR=$T/cache/triton TORCHINDUCTOR_CACHE_DIR=$T/cache/inductor \
TILELANG_CACHE_DIR=$T/cache/tilelang CUDA_CACHE_PATH=$CH/.nv/ComputeCache MPLCONFIGDIR=$CH/.config/matplotlib \
NUMBA_CACHE_DIR=$CH/.cache/numba XDG_CACHE_HOME=$CH/.cache"
cd $S2 && md5sum -c --quiet MD5SUMS_s2 || { log "ABORT: MD5SUMS_s2 check failed"; exit 2; }
cd $S6 && md5sum -c --quiet MD5SUMS_s6 || { log "ABORT: MD5SUMS_s6 check failed"; exit 2; }
[ "$(sha1sum < $R5ROWS | cut -d' ' -f1)" = "$(awk '$2 == "rows_s5.jsonl" {print $1}' $S5/work/rows/SHA1SUMS)" ] \
  || { log "ABORT: step-5 rows_s5.jsonl differs from step5/work/rows/SHA1SUMS"; exit 2; }
[ "$(cat $H/COMMIT 2>/dev/null)" = 55159df ] || { log "ABORT: $H is not harness 55159df"; exit 2; }
log "start on $(hostname -s) job ${SLURM_JOB_ID:-none}; GPUs ${CUDA_VISIBLE_DEVICES:-?}; out $T"
solver_env() {   # T1pub harness and solver stack (lab27_chain_t1c.sh settings)
  export DOPT_CODE=$H; source $B/env.sh; [ -f $B/env_pinned.sh ] && source $B/env_pinned.sh
  export DOPT_CODE=$H PYTHONPATH=$H:$L:$S6 DOPT_AGFEAS=$X/stack/agfeas AGF_TMP=/tmp/lab27s6_agf_${SLURM_JOB_ID:-$$} OMP_NUM_THREADS=1
  mkdir -p $AGF_TMP
}

# ---- 0. collection complete
missing() {
  $KPY -I -c '
import json, os, sys
X = sys.argv[1]
n, ns = 0, 0
for l in open(X + "/states_t1pub_v3.jsonl", encoding="utf-8"):
    if not l.strip():
        continue
    e = json.loads(l)
    m = 0
    for u in ["g27_0", "g27_1"] + ([] if e.get("hzn1") else ["cs3_1", "cs3_2", "cs3_3"]):
        b = e["sid"] + "__" + u
        done = any(os.path.exists(os.path.join(X, r, "done", b + ".json")) for r in ("run", "run_drc"))
        cf = any(os.path.exists(os.path.join(X, r, "C", b + ".jsonl")) for r in ("run", "run_drc"))
        m += not (done and cf)
    n += m
    ns += m > 0
print(n, ns)' $X
}
pull_drc() {
  for i in $(seq 1 30); do pgrep -u $(id -u) -f '[s]ync_orchard_t1c_node' > /dev/null || break; sleep 20; done
  mkdir -p $X/run_drc/C $X/run_drc/done
  /usr/bin/rclone copy gdrive:dopt_backup/lab27/drc_t1c/C $X/run_drc/C --transfers 8 -q
  /usr/bin/rclone copy gdrive:dopt_backup/lab27/drc_t1c/done $X/run_drc/done --transfers 8 -q
}
stopped "collection check"
if [ ! -s $SC/summary.json ]; then
  [ $(wc -l < $X/states_t1pub_v3.jsonl) -eq 375 ] || { log "ABORT: states_t1pub_v3.jsonl is not the 375-state draw"; exit 4; }
  T0=$(date +%s)
  while :; do
    pull_drc
    read MU MS < <(missing)
    [ "$MU" = 0 ] && break
    log "collection: $MU units of $MS states without a done marker and C file (run + run_drc); next pull in 10 min"
    [ $(( $(date +%s) - T0 )) -lt 7200 ] || { log "ABORT: collection incomplete after 120 min ($MU units, $MS states); exit 4 (resumable)"; exit 4; }
    for i in $(seq 1 20); do stopped "collection check"; sleep 30; done
  done
  log "collection complete: every unit of the 375 states (run C $(ls $X/run/C | wc -l), run_drc C $(ls $X/run_drc/C | wc -l))"
fi

# ---- 1. score
stopped "T1pub score"
if [ ! -s $SC/summary.json ]; then
  (cd $L && md5sum -c --quiet MD5SUMS_score) || { log "ABORT: lab27 MD5SUMS_score check failed"; exit 2; }
  [ "$(md5sum < $X/data/train.jsonl | cut -c1-8)" = 09e6aa46 ] || { log "ABORT: lab27/t1c/data/train.jsonl is not the 09:42 file"; exit 2; }
  rm -rf $SC.tmp; mkdir -p $SC.tmp
  ( solver_env
    $DOPT_PY $S6/t1c_yield.py prep $X/states_t1pub_v3.jsonl $X/data/train.jsonl 0 $SC.tmp/states_score.jsonl
    cd $H && env $PYHOME $DOPT_PY $L/lab27_score.py --states $SC.tmp/states_score.jsonl --pool $X/pool2 \
      --runs $X/run,$X/run_drc --tokenizer $M9 --out $SC.tmp --workers 48
    $DOPT_PY $S6/t1c_yield.py yield $SC.tmp/states_score.jsonl $SC.tmp/states_scored.jsonl > $SC.tmp/yield.md ) > $T/score_t1c.log 2>&1 \
    || { log "ABORT: T1pub score failed ($(tail -2 $T/score_t1c.log | tr '\n' ' ' | cut -c1-300))"; exit 4; }
  mv $SC.tmp $SC
  log "T1pub scored: $(wc -l < $SC/states_scored.jsonl) of 375 states; $(tail -1 $SC/yield.md)"
fi

# ---- 2. rows
stopped "rows"
if [ ! -s $ROWS/SHA1SUMS ]; then
  rm -rf $ROWS.tmp; mkdir -p $ROWS.tmp
  ( solver_env
    cd $H && env $PYHOME $DOPT_PY $S6/build_rows_t1c.py --score $SC --states $SC/states_score.jsonl --out $ROWS.tmp/t1c \
      --tokenizer $M9 --other-rows $R5ROWS --p-rule held ) > $T/build_rows.log 2>&1 \
    || { log "ABORT: T1pub row build failed ($(tail -2 $T/build_rows.log | tr '\n' ' ' | cut -c1-300))"; exit 4; }
  NREP=4
  { cat $R5ROWS; for i in $(seq 1 $NREP); do cat $ROWS.tmp/t1c/rows_t1c.jsonl; done; } > $ROWS.tmp/rows_s6.jsonl
  N5=$(wc -l < $R5ROWS); NT=$(wc -l < $ROWS.tmp/t1c/rows_t1c.jsonl)
  [ $(wc -l < $ROWS.tmp/rows_s6.jsonl) -eq $((N5 + NREP * NT)) ] || { log "ABORT: rows_s6.jsonl line count"; exit 4; }
  (cd $ROWS.tmp && sha1sum rows_s6.jsonl t1c/rows_t1c.jsonl > SHA1SUMS && awk '$2 == "rows_s5.jsonl"' $S5/work/rows/SHA1SUMS >> SHA1SUMS)
  echo "rows_s6.jsonl = step-5 rows_s5.jsonl lines 1-$N5 (as built), then t1c/rows_t1c.jsonl ($NT rows) $NREP times, lines $((N5 + 1))-$((N5 + NREP * NT))" > $ROWS.tmp/SHA1SUMS.note
  TOK=$($KPY -I -c "
import json, collections, sys
t = collections.Counter(); n = collections.Counter(); rep = int(sys.argv[3])
for g, p, m in (('step5', sys.argv[1], 1), ('T1pub', sys.argv[2], rep)):
    for l in open(p):
        r = json.loads(l); k = g + ' ' + (r.get('t1c_problem') or r.get('family_id') or '?') + ('' if g == 'step5' else ' ' + r.get('t1c_phase', '?'))
        n[k] += m; t[k] += m * (len(r['prompt_ids']) + len(r['completion_ids']))
NT = sum(v for k, v in n.items() if k.startswith('T1pub')); TT = sum(v for k, v in t.items() if k.startswith('T1pub'))
print('; '.join('%s %d rows %.2fM tok' % (k, n[k], t[k] / 1e6) for k in sorted(n)),
      '| T1pub rows counted %d times | all %d rows %.2fM tok | T1pub share %.4f of rows, %.4f of tokens' % (rep, sum(n.values()),
      sum(t.values()) / 1e6, NT / sum(n.values()), TT / sum(t.values())))" $R5ROWS $ROWS.tmp/t1c/rows_t1c.jsonl $NREP)
  echo "$TOK" > $ROWS.tmp/tokens.txt
  mv $ROWS.tmp $ROWS
  N=$(wc -l < $ROWS/rows_s6.jsonl)
  log "rows: step 5 $N5 + T1pub $NT x $NREP = $N, $(( (N + 15) / 16 )) steps of 16; $TOK"
fi

# ---- 3. train
stopped "training"
if [ ! -e $RUN/DONE ]; then
  N=$(wc -l < $ROWS/rows_s6.jsonl); STEPS=$(( (N + 15) / 16 ))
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
    --config $S6/cfg_s6.yaml run_dir=$RUN sft.rows_file=$ROWS/rows_s6.jsonl sft.epochs=1.0 sft.lr=1.0e-4 \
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
  cp $ROWS/t1c/report.md $ROWS/t1c/report.json $ROWS/t1c/heads.md $ROWS/t1c/drops.jsonl $ROWS/SHA1SUMS $ROWS/SHA1SUMS.note \
     $ROWS/tokens.txt $T/keep/ 2>/dev/null
  cp $SC/summary.md $SC/summary.json $SC/yield.md $T/keep/ 2>/dev/null
  cp $T/trainer.log $RUN/metrics.jsonl $RUN/config.resolved.json $T/keep/ 2>/dev/null
  cp -r $RUN/final $T/keep/final
  ~/bin/gbk.sh $T/keep orchard/home/lab27s6/keep keep >> $S6/logs/backup.log 2>&1 && log "final adapter + reports on Drive (orchard/home/lab27s6/keep)"
  touch $T/TRAIN_DONE
fi
log "done"
exit 0
