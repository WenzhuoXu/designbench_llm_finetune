#!/bin/bash
# Held-out seed expansion, T2pub and T3 alternating (coordinator 12-28 18:30): after T3 block seeds 6-8 of
# seeds_ext_t3t2.sh, T2pub gets its seeds 3-5 block, its rule is recomputed, then one block per family in turn
# (T2pub, T3, T2pub, ...), each family only while its own k > seeds done, cap seeds 0-20. Serving, clients, problem
# files, sampling, first-prompt check, failed-episode reruns and the rule are those of seeds_ext_t3t2.sh (code below is
# its copy; only the family loop differs). Seeds done per family = the last k_rule_<F>_s0-<K-1>.json written (a block
# writes it only after both lines and the first-prompt check are complete); none yet = stored seeds 0-2.
# (copied from seeds_ext_t3t2.sh) Held-out seed expansion, T3 then T2pub (coordinator 12-28 ~13:00, owner 12-27): the seed-count rule from 3 seeds is not
# a stable estimate (T4: none at 0-2, 8 at 0-5, 4 at 0-8), so each family runs one block, seeds 3-5, for cs3 and
# fcr1g17; the rule is recomputed on seeds 0-5 (k_rule.py: paired fcr1g17 - cs3 S_40 on the record file, one-way over
# problems, k = ceil(s_w^2 / s_b^2)); a family continues in 3-seed blocks while k > seeds done, cap seeds 0-20.
#
# Each line is served as its stored seeds 0-2 (read from the stored headers and scripts, 12-28):
# cs3 T3   : stored = drc rl9beval/meas_cs3_s12 (seed 0 = meas_r3, 12-06; seeds 1-2 12-08/09), script
#            rl9beval/eval_cs3_s12.sh: one vLLM, base Qwen3.5-9B @ c2022362 "base" + run3/final (sha1 072eadbc1d5d) as
#            LoRA "sft9b_r3", gpu-mem .90, max-num-seqs 48; client code_r3/dopt9b_measure_r3.sh unchanged (harness
#            repo_meas), problem file meas/data/v4.1/T3/heldout.jsonl (problem_sha = the stored headers'), stored CONC 10.
# cs3 T2pub: stored = drc t2pub/meas_cs3 (12-12), script t2pub/code/eval_cs3_t2pub.sh: same server at gpu-mem .75,
#            max-num-seqs 48; client t2pub/code/measure_t2pub.sh unchanged (harness t2pub/repo), problem file
#            t2pub/data/heldout.jsonl (= the stored headers' problems), CONC 30.
# fcr1g17  : stored = Orchard fcr1_eval (12-21, 4 servers); here one vLLM on the bf16 merged copy (served rl9b, gpu-mem
#            .90, max-num-seqs 64), client measure_seeds.sh (harness pkb1/harness_rs1 = 55159df) on the record file
#            data/{T3,T2pub}.jsonl (problem_sha = the stored headers').
# Here CONC 30 for every line (the 30 new episodes of a block at once). Sampling and first prompts as stored: the first
# decision's prompt is checked equal across both lines and all seeds per problem after each block (ctx0.py).
# Stored seeds 0-2 are copied in; dopt.cli llm --seeds K skips finished episodes. A failed footer is moved to
# <line>/failed_rerun/ and that block is run again (same problem, same seed), up to 3 tries.
# Usage: started by handoff_alt.sh once the T3/T2pub driver has finished T3 block seeds 6-8 (or by hand: nohup bash seeds_ext_alt.sh &).
set -uo pipefail
W=/home/wxu/dopt_9b; D=/storage/wxu/done_c2; C=$D/code; X=$D/seeds_ext
KMAX=21; FAMILIES=${FAMILIES:-"T3 T2pub"}
PY=/storage/wenwenw/envs/vllm_drc/bin/python
MODEL=$W/hf/hub/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a
ADAPTER=$W/run3/final; MERGED=$D/models/merged_fcr1g17
LOG=$X/RUN_LOG_T3T2.txt
mkdir -p $X/logs $X/data $X/krule $X/tmp $D/cache
log() { echo "$(date '+%F %T') [alt ${F:-}] $*" | tee -a $LOG; }
export HF_HOME=$W/hf HF_HUB_CACHE=$W/hf/hub HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 OMP_NUM_THREADS=8
export TMPDIR=$X/tmp VLLM_CACHE_ROOT=$D/cache/vllm CUDA_CACHE_PATH=$D/cache/nv VLLM_NO_USAGE_STATS=1
export VLLM_USE_FLASHINFER_SAMPLER=0 TRITON_CACHE_DIR=$D/cache/triton TORCHINDUCTOR_CACHE_DIR=$D/cache/inductor
export XDG_CACHE_HOME=$D/cache/xdg FLASHINFER_WORKSPACE_BASE=$D/cache/flashinfer
case "$(nvidia-smi -i 4 --query-gpu=name --format=csv,noheader)" in *"RTX PRO 6000"*) ;; *) log "ABORT: GPU 4 name"; exit 2 ;; esac
[ "$(sha1sum < $ADAPTER/adapter_model.safetensors | cut -c1-12)" = 072eadbc1d5d ] || { log "ABORT: run3/final sha1"; exit 4; }
(cd $W/t2pub && md5sum -c --quiet code/MD5SUMS) || { log "ABORT: t2pub/code/MD5SUMS"; exit 4; }
[ -f $MERGED/.md5ok ] && [ -s $MERGED/MERGE.json ] || { log "ABORT: $MERGED incomplete"; exit 4; }
log "clients: code_r3/dopt9b_measure_r3.sh md5 $(md5sum < $W/code_r3/dopt9b_measure_r3.sh | cut -c1-8), t2pub/code/measure_t2pub.sh md5 $(md5sum < $W/t2pub/code/measure_t2pub.sh | cut -c1-8), measure_seeds.sh md5 $(md5sum < $C/measure_seeds.sh | cut -c1-8)"
source /storage/wxu/dopt/solvers/env.sh >/dev/null 2>&1; HPY=$DOPT_PY; HARN=/storage/wxu/dopt/repo/harness

exec 9>$W/gpu4.lock; flock -w 900 9 || { log "ABORT: gpu4.lock held"; exit 2; }
gpu_used() { nvidia-smi -i 4 --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '; }
SP=""
stop_srv() { [ -n "$SP" ] && { kill -TERM -- -$SP 2>/dev/null; sleep 15; kill -KILL -- -$SP 2>/dev/null; }; SP=""; }
trap 'stop_srv' EXIT
trap 'log "TERM: stopped (a rerun resumes from the checkpoints)"; exit 75' TERM INT
start_srv() {  # name served_check vllm args...
  local nm=$1 chk=$2; shift 2
  local t0=$(date +%s); until [ "$(gpu_used)" -lt 3000 ]; do sleep 20; [ $(( $(date +%s) - t0 )) -lt 900 ] || { log "ABORT: GPU 4 not free ($(gpu_used) MiB)"; exit 2; }; done
  PORT=$($PY -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
  ( unset PYTHONPATH LD_LIBRARY_PATH; export PATH=$(dirname $PY):$PATH
    exec setsid $PY -m vllm.entrypoints.openai.api_server --host 127.0.0.1 --port $PORT --dtype bfloat16 \
      --max-model-len 131072 --enable-prefix-caching --limit-mm-per-prompt '{"image":0,"video":0}' "$@" ) > $X/logs/vllm_${nm}_$F.log 2>&1 &
  SP=$!; t0=$(date +%s)
  until curl -sf "http://127.0.0.1:$PORT/v1/models" 2>/dev/null | grep -q "\"$chk\""; do
    kill -0 $SP 2>/dev/null || { log "ABORT: vLLM $nm exited ($(grep -i error $X/logs/vllm_${nm}_$F.log | tail -2 | cut -c1-300))"; exit 25; }
    [ $(( $(date +%s) - t0 )) -lt 1800 ] || { log "ABORT: vLLM $nm not ready in 30 min"; exit 25; }
    sleep 10
  done
  log "$nm vLLM ready ($(( $(date +%s) - t0 )) s) on 127.0.0.1:$PORT"
}
failed_aside() {  # dir: move episodes whose footer has failed set; prints the count
  $HPY - "$1" <<'EOF'
import glob, json, os, sys
d = sys.argv[1]; n = 0
for f in glob.glob(os.path.join(d, "*.jsonl")):
    last = open(f).read().rstrip("\n").rsplit("\n", 1)[-1]
    try:
        foot = json.loads(last)
    except Exception:
        continue
    if foot.get("type") == "footer" and foot.get("failed"):
        os.makedirs(os.path.join(d, "failed_rerun"), exist_ok=True)
        os.rename(f, os.path.join(d, "failed_rerun", os.path.basename(f) + ".%d" % os.getpid())); n += 1
print(n)
EOF
}
run_cs3() {  # K
  local K=$1 try mem client pfv
  case $F in
    T3) mem=0.90; client=$W/code_r3/dopt9b_measure_r3.sh ;;
    T2pub) mem=0.75; client=$W/t2pub/code/measure_t2pub.sh ;;
  esac
  for try in 1 2 3; do
    start_srv cs3 sft9b_r3 --model $MODEL --served-model-name base --gpu-memory-utilization $mem --max-num-seqs 48 \
      --enable-lora --max-lora-rank 64 --max-loras 1 --lora-modules "sft9b_r3=$ADAPTER"
    local t1=$(date +%s)
    env URLS=http://127.0.0.1:$PORT/v1 ADAPTER=$ADAPTER CONC=30 SEED_PHASES=$K ARMS=sft NO_BACKUP=1 M=$MC FAMS=$F \
      PF_$F=$PF_CS3 bash $client >> $X/logs/measure_cs3_$F.log 2>&1
    local rc=$?; stop_srv
    local nf=$(failed_aside $EC)
    log "cs3 seeds 0-$((K-1)): client+verify rc=$rc after $(( $(date +%s) - t1 )) s; failed footers moved aside: $nf"
    if [ "$nf" = 0 ] && [ $rc -eq 0 ]; then return 0; fi
    [ -f $MC/state/sft_$F.n$K.done ] && mv $MC/state/sft_$F.n$K.done $MC/state/sft_$F.n$K.done.$(date +%s)
  done
  log "ABORT: cs3 block K=$K not clean after 3 tries"; exit 8
}
run_fcr1() {  # K
  local K=$1 try
  for try in 1 2 3; do
    [ -f $MF/state/$F.done ] && mv $MF/state/$F.done $MF/state/$F.done.$(date +%s)
    start_srv fcr1g17 rl9b --model $MERGED --served-model-name rl9b --gpu-memory-utilization 0.90 --max-num-seqs 64
    local t1=$(date +%s)
    env M=$MF URLS=http://127.0.0.1:$PORT/v1 TOKENIZER=$MERGED ARM_METHOD=fcr1_qwen35_9b_g17 \
      ARM_ACTOR="Qwen/Qwen3.5-9B@c2022362+fcr1-step17-adapter@67fe0ef47b02(merged on the fcr1 start 'pkb1g18', /project/community/wxu2/dopt_b1_9b/merged_pkb1g18)" \
      ARM_CKPT="fcr1 step 17 (fcr1/ckpt_gpg/global_step_17/actor) (LoRA r/alpha 64 128.0, merged bf16; drc copy of Orchard dopt_b1_9b/merged_fcr1g17)" \
      FAMS=$F CONC=30 NS=$K PF_$F=$PF_REC bash $C/measure_seeds.sh >> $X/logs/measure_fcr1g17_$F.log 2>&1
    local rc=$?; stop_srv
    local nf=$(failed_aside $EF)
    log "fcr1g17 seeds 0-$((K-1)): client+verify rc=$rc after $(( $(date +%s) - t1 )) s; failed footers moved aside: $nf"
    if [ "$nf" = 0 ] && [ $rc -eq 0 ]; then return 0; fi
  done
  log "ABORT: fcr1g17 block K=$K not clean after 3 tries"; exit 8
}


fam_vars() {
  MC=$X/meas_cs3_$F; MF=$X/meas_fcr1g17_$F
  EC=$MC/runs/sft/episodes_$F/cs3_qwen35_9b; EF=$MF/runs/episodes_$F/fcr1_qwen35_9b_g17
  PF_REC=$D/data/$F.jsonl
  case $F in T3) PF_CS3=$W/meas/data/v4.1/T3/heldout.jsonl ;; T2pub) PF_CS3=$W/t2pub/data/heldout.jsonl ;; esac
}
fam_setup() {  # once per family: problem files = stored headers, stored seeds 0-2 copied (as seeds_ext_t3t2.sh)
  mkdir -p $EC $EF
  for pair in "cs3:$PF_CS3:$D/meas_cs3/episodes_$F" "fcr1g17:$PF_REC:$D/meas_fcr1g17/episodes_$F"; do
    IFS=: read nm pfile sdir <<< "$pair"
    HARN=$HARN $HPY $C/pf_from_headers.py $PF_REC $sdir $X/data/${F}_${nm}_stored.jsonl > /dev/null || { log "ABORT: $nm headers"; exit 4; }
    $HPY - $pfile $X/data/${F}_${nm}_stored.jsonl <<'EOF' || { log "ABORT: $nm problem file differs from the stored headers"; exit 4; }
import json, hashlib, sys
sys.path.insert(0, "/storage/wxu/dopt/repo/harness"); from dopt.episode import canonical_json as c
s = [sorted(hashlib.sha256(c(json.loads(l)).encode()).hexdigest() for l in open(f) if l.strip()) for f in sys.argv[1:3]]
sys.exit(0 if s[0] == s[1] else 1)
EOF
  done
  log "problem files: cs3 $PF_CS3 (sha256 $(sha256sum < $PF_CS3 | cut -c1-8)), fcr1g17 $PF_REC (sha256 $(sha256sum < $PF_REC | cut -c1-8)); both = stored headers"
  for f in $D/meas_cs3/episodes_$F/*__s[012].jsonl; do [ -s $EC/$(basename $f) ] || cp -p $f $EC/; done
  for f in $D/meas_fcr1g17/episodes_$F/*__s[012].jsonl; do [ -s $EF/$(basename $f) ] || cp -p $f $EF/; done
  log "stored seeds 0-2 present: cs3 $(ls $EC/*__s[012].jsonl | wc -l), fcr1g17 $(ls $EF/*__s[012].jsonl | wc -l)"
}
fam_state() {  # sets KD (seeds done) and KR (k on seeds 0..KD-1; "" before any block; none if s_b2 <= 0)
  KD=3; KR=""
  for k in $(seq 6 3 $KMAX); do [ -s $X/krule/k_rule_${F}_s0-$((k-1)).json ] && KD=$k; done
  [ $KD -gt 3 ] && KR=$($HPY -c "import json,math; j=json.load(open('$X/krule/k_rule_${F}_s0-$((KD-1)).json')); print(math.ceil(j['s_w2']/j['s_b2']) if j['s_b2']>0 else 'none')")
  return 0
}
fam_open() { [ $KD -lt $KMAX ] || return 1; [ -z "$KR" ] || [ "$KR" = none ] || [ "$KR" -gt $KD ]; }
declare -A SETUP
ORDER=${ORDER:-"T2pub T3"}
while :; do
  any=0
  for F in $ORDER; do
    fam_state
    if ! fam_open; then log "closed: seeds 0-$((KD-1)), k = ${KR:-none yet}"; continue; fi
    any=1; fam_vars
    [ -n "${SETUP[$F]:-}" ] || { fam_setup; SETUP[$F]=1; }
    K=$((KD+3))
    log "block seeds $KD-$((K-1)) start (k on seeds 0-$((KD-1)) = ${KR:-stored seeds only})"
    run_cs3 $K
    run_fcr1 $K
    $HPY $C/ctx0.py $EC $EF > $X/logs/ctx0_${F}_$K.txt 2>&1 || { log "ABORT: first prompts differ ($(tail -1 $X/logs/ctx0_${F}_$K.txt))"; exit 10; }
    log "$(tail -1 $X/logs/ctx0_${F}_$K.txt)"
    OUT=$X/krule/k_rule_${F}_s0-$((K-1)).json
    PYTHONPATH=$C:$HARN $HPY $C/k_rule.py $PF_REC $EF $EC 999 0-$((K-1)) > $OUT.tmp 2> $X/logs/k_rule_${F}_$K.err \
      || { log "ABORT: k_rule on seeds 0-$((K-1)) ($(tail -1 $X/logs/k_rule_${F}_$K.err))"; rm -f $OUT.tmp; exit 9; }
    mv $OUT.tmp $OUT
    fam_state
    log "seeds 0-$((K-1)) done: $($HPY -c "import json; j=json.load(open('$OUT')); print('pairs', j['pairs_used'], 'mean d %.4f s_b2 %.5f s_w2 %.5f' % (j['mean_diff'], j['s_b2'], j['s_w2']))"); k = $KR"
    fam_open || { log "family ends at seeds 0-$((K-1)) (k = $KR, cap seeds 0-$((KMAX-1)))"; touch $X/${F}_DONE; }
  done
  [ $any = 1 ] || break
done
log "END"
