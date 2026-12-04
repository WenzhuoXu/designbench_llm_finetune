#!/bin/bash
# Stage 30 of the Orchard dopt_sft chain (coordinator 12-03): the cold-start model's one measurement.
# Base Qwen3.8-27B + the SFT adapter (dopt_sft/run1/adapter, PEFT r 64 / alpha 32) served by vLLM 0.29
# (--enable-lora, the adapter as one lora module "cs1"), two TP2 servers (GPUs 0,1 and 2,3), CUDA graphs
# on, max-model-len 131072, max-num-seqs at the KV cap. The v4 heldout episodes exactly as the base arm:
# the same 40 problems, 3 seeds, B 40, thinking force-closed at 8,000, T 0.6 / top-p 0.95 / top-k 20,
# template-default render ({preserve_thinking: False}: the prompt of the base arm and of the rows), the
# same client (format v2 checkout, per-decision checkpoints), replay-verified. Output:
# /project/community/wxu2/dopt/runs/v4_heldout_cs1/ with partial summaries and a final table beside the
# base arm and the gates on the same heldout. Drive backup. Exit 0 when done.
# Problem files (coordinator 12-03): v4.1 for T1 and T3, v4.1 T4 heldout rev 2 (q scale log) for T4, v4 for
# T2 (PF_<FAM> overrides); the base arm is re-scored against the same files for the final table.
# Servers (coordinator 12-03, rule 8 infra): no family is pinned to a server. Every family client starts at
# once with both servers in --base-url; each decision goes to the least-loaded server (vLLM /metrics running
# + waiting, sticky within 2 for prefix-cache reuse; dopt/llm.py), so families finish on whichever GPUs are free.
set -uo pipefail
W=/project/community/wxu2
B=$W/dopt/solvers
H=$W/dopt/repo/harness
OUT=$W/dopt/runs/v4_heldout_cs1
BASE=$W/dopt/runs/v4_heldout_base
GATES=$W/dopt/runs/v4_heldout_gates          # score_gates_<FAM>.json copied from trace
D4=$W/dopt/data/families/v4
D41=$W/dopt/data/families/v4.1
pf() {                                         # the measurement's problem file per family
  local v="PF_$1"; [ -n "${!v:-}" ] && { echo "${!v}"; return; }
  case $1 in T1|T3) echo $D41/$1/heldout.jsonl ;; T4) echo $D41/T4/heldout_rev2.jsonl ;; *) echo $D4/$1/heldout.jsonl ;; esac
}
VPY=$W/envs/kshot/bin/python                  # vLLM 0.29.0
MODEL=$W/hf/models--Qwen--Qwen3.8-27B/snapshots/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0
ADAPTER=${ADAPTER:-$W/dopt_sft/run1/adapter}
FAMS=${FAMS:-"T4 T3 T1 T2"}
MAX_SEQS=${MAX_SEQS:-30}                      # KV cap per TP2 server (as stage 10)
ORCH_REL=orchard/project/dopt/runs/v4_heldout_cs1
METHOD=cs1_qwen38
log() { echo "=== $(date '+%F %T') $*"; }
[ -f $H/dopt/FORMAT_V2 ] || { log "ABORT: $H lacks dopt/FORMAT_V2"; exit 3; }
[ -f $B/env.sh ] || { log "ABORT: solver bundle $B missing"; exit 2; }
[ -f $ADAPTER/adapter_config.json ] || { log "ABORT: adapter $ADAPTER missing"; exit 4; }
source $B/env.sh
# 12-04: numerics identical to trace (python on glibc 2.28, numpy X86_V3, OpenBLAS Zen; slurm/dopt_bundle_pin.sh)
[ -f $B/env_pinned.sh ] && source $B/env_pinned.sh
export DOPT_CODE=$H PYTHONPATH=$H
HPY=$DOPT_PY
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export VLLM_CACHE_ROOT=$W/cache/vllm VLLM_NO_USAGE_STATS=1 XDG_CACHE_HOME=$W/cache/xdg
export TMPDIR=/tmp/dopt_cs1_${SLURM_JOB_ID:-$$}
mkdir -p $OUT/logs $OUT/state $OUT/partial $TMPDIR $W/cache
cd $H
ASHA=$(sha1sum < $ADAPTER/adapter_model.safetensors | cut -c1-12)
RANK=$($HPY -c "import json; c=json.load(open('$ADAPTER/adapter_config.json')); print(c.get('r'), c.get('lora_alpha'))")
log "cs1 measurement: adapter $ADAPTER (sha1 $ASHA, r/alpha $RANK), families $FAMS max_model_len ${MAXLEN:-131072} on $(hostname)"
for F in $FAMS; do log "$F problems: $(pf $F) (sha256 $(sha256sum < $(pf $F) 2>/dev/null | cut -c1-16))"; done

port() { $HPY -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])'; }
P0=$(port); P1=$(port)
SPS=()
for i in 0 1; do
  G=$([ $i -eq 0 ] && echo 0,1 || echo 2,3); P=$([ $i -eq 0 ] && echo $P0 || echo $P1)
  ( unset PYTHONPATH LD_LIBRARY_PATH; export CUDA_VISIBLE_DEVICES=$G PATH=$(dirname $VPY):$PATH
    exec setsid $VPY -m vllm.entrypoints.openai.api_server \
      --model $MODEL --served-model-name base --host 127.0.0.1 --port $P --dtype bfloat16 --tensor-parallel-size 2 \
      --max-model-len ${MAXLEN:-131072} --gpu-memory-utilization 0.90 --max-num-seqs $MAX_SEQS --enable-prefix-caching \
      --enable-lora --max-lora-rank 64 --max-loras 1 --lora-modules cs1=$ADAPTER \
      --limit-mm-per-prompt '{"image":0,"video":0}' ) > $OUT/logs/vllm_$i.log 2>&1 &
  SPS+=($!)
done
cleanup() { for s in "${SPS[@]}"; do kill -TERM -- -$s 2>/dev/null; done; sleep 10; for s in "${SPS[@]}"; do kill -KILL -- -$s 2>/dev/null; done; }
trap cleanup EXIT
T0=$(date +%s)
for P in $P0 $P1; do
  until curl -sf "http://127.0.0.1:$P/v1/models" 2>/dev/null | grep -q '"cs1"'; do
    for s in "${SPS[@]}"; do kill -0 $s 2>/dev/null || { log "ABORT: a vLLM server exited"; tail -30 $OUT/logs/vllm_*.log; exit 7; }; done
    [ $(( $(date +%s) - T0 )) -lt 3600 ] || { log "ABORT: vLLM not ready in 1 h"; exit 7; }
    sleep 10
  done
done
log "servers ready with lora module cs1 on 127.0.0.1:$P0 (gpus 0,1) and 127.0.0.1:$P1 (gpus 2,3)"
URLS="http://127.0.0.1:$P0/v1,http://127.0.0.1:$P1/v1"     # every client sees both servers

partial() {
  local F=$1
  $HPY -m dopt.cli score --episodes $OUT/episodes_$F --out $OUT/partial/score_$F.json > /dev/null 2>&1
  $HPY - $OUT/partial "$FAMS" <<'EOF'
import json, os, sys, time
d, fams = sys.argv[1], sys.argv[2].split()
L = ["# cold-start cs1 (base + run1 adapter) on v4 heldout (partial: finished episodes only; updated %s)" % time.strftime("%Y-%m-%d %H:%M"), "",
     "| family | client done | finished episodes | S_20 | S_B | feas@20 | feas@B | objective@20 / ordinary (median) | objective@B / ordinary (median) |",
     "|---|---|---|---|---|---|---|---|---|"]
fmt = lambda x: "-" if x is None else "%.3f" % x
for f in fams:
    p = os.path.join(d, "score_%s.json" % f)
    if not os.path.exists(p):
        continue
    sp = os.path.join(d, "..", "state", "%s.seeds" % f)
    seeds = open(sp).read().strip() if os.path.exists(sp) else "0"
    for m, v in json.load(open(p)).items():
        for fam, s in (v.get("families") or {}).items():
            L.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (fam, seeds, s.get("n_episodes"), fmt(s.get("S_20")), fmt(s.get("S_B")),
                     fmt(s.get("feasible_rate_20")), fmt(s.get("feasible_rate_B")),
                     fmt(s.get("objective_20_over_ordinary_median")), fmt(s.get("objective_B_over_ordinary_median"))))
open(os.path.join(d, "summary.md"), "w").write("\n".join(L) + "\n")
EOF
}

ready() {
  local F=$1
  [ -f $OUT/state/$F.bad ] && return 1
  [ -s $(pf $F) ] || { log "$F: heldout file $(pf $F) missing"; touch $OUT/state/$F.bad; return 1; }
  if [ ! -f $OUT/state/$F.checked ]; then
    if $HPY -m dopt.solver_check $(pf $F) --per source --n 1 --out $OUT/state/$F.check.json > $OUT/logs/$F.check.log 2>&1; then
      touch $OUT/state/$F.checked; log "$F: solver check exact"
    else
      log "$F: SOLVER MISMATCH (logs/$F.check.log); family not run"; touch $OUT/state/$F.bad; return 1
    fi
  fi
  return 0
}

declare -A PID FAILS
seeds() { cat $OUT/state/$1.seeds 2>/dev/null || echo 0; }
LASTP=0
while :; do
  for F in "${!PID[@]}"; do
    kill -0 ${PID[$F]} 2>/dev/null && continue
    wait ${PID[$F]}; rc=$?
    log "$F: client exit $rc ($(tail -1 $OUT/logs/$F.client.log | cut -c1-200))"
    if [ $rc -eq 0 ]; then echo 3 > $OUT/state/$F.seeds
    else FAILS[$F]=$(( ${FAILS[$F]:-0} + 1 )); [ ${FAILS[$F]} -ge 3 ] && { touch $OUT/state/$F.bad; log "$F: 3 client failures; stopped"; }; fi
    unset "PID[$F]"
    partial $F
    if [ $rc -eq 0 ]; then
      $HPY -m dopt.cli verify --episodes $OUT/episodes_$F --problems $(pf $F) --workers 16 --out $OUT/verify_$F.json > $OUT/logs/$F.verify.log 2>&1
      $HPY -m dopt.cli score --episodes $OUT/episodes_$F --out $OUT/score_$F.json >> $OUT/logs/$F.verify.log 2>&1
      touch $OUT/state/$F.done
      log "$F verify: $(head -c 140 $OUT/verify_$F.json | tr -d '\n')"
    fi
  done
  for F in $FAMS; do
    [ $(seeds $F) -ge 3 ] && continue
    [ -n "${PID[$F]:-}" ] && continue
    ready $F || continue
    log "$F: seeds 0-2 start on both servers (least-loaded dispatch per decision)"
    $HPY -m dopt.cli llm --problems $(pf $F) --base-url $URLS --model cs1 \
      --tokenizer $MODEL --method $METHOD --actor-id "Qwen/Qwen3.8-27B@1d4bf0f2+run1-adapter@$ASHA" \
      --checkpoint "$ADAPTER sha1 $ASHA r/alpha $RANK" --seeds 3 \
      --concurrency ${CONC:-30} --think-budget 8000 --answer-cap 1024 --max-model-len ${MAXLEN:-131072} \
      --temperature 0.6 --top-p 0.95 --top-k 20 --no-token-ids --out $OUT/episodes_$F >> $OUT/logs/$F.client.log 2>&1 &
    PID[$F]=$!
  done
  if [ $(( $(date +%s) - LASTP )) -ge 1200 ]; then
    for F in $FAMS; do [ -d $OUT/episodes_$F ] && partial $F; done; LASTP=$(date +%s)
  fi
  left=0; for F in $FAMS; do [ -f $OUT/state/$F.bad ] && continue; [ $(seeds $F) -ge 3 ] || left=1; done
  if [ $left -eq 0 ] && [ ${#PID[@]} -eq 0 ]; then log "all families done"; break; fi
  sleep 60
done
for F in $FAMS; do [ -d $OUT/episodes_$F ] && partial $F; done

# base arm re-scored against the measurement's problem files (witnesses and q scale of record)
for F in $FAMS; do
  [ -d $BASE/episodes_$F ] && $HPY -m dopt.rescore score --episodes $BASE/episodes_$F --problems $(pf $F) \
      --out $OUT/base_rescore_$F > $OUT/logs/base_rescore_$F.log 2>&1
done
# final table: gates, base and cs1 on the same heldout, per family
$HPY - $OUT/compare.md "$FAMS" $GATES $BASE $OUT <<'EOF'
import json, os, sys
out, fams, gates, base, cs1 = sys.argv[1], sys.argv[2].split(), sys.argv[3], sys.argv[4], sys.argv[5]
SCALE = {"T4": "log"}                     # scale of record per family (v4.1 T4 rev 2); others linear


def base_rescored(f):
    """{method: {"families": {fam: {...}}}} from base_rescore_<F>.json at the family's scale of record."""
    try:
        r = json.load(open(os.path.join(cs1, "base_rescore_%s.json" % f)))
    except Exception:
        return None
    s = SCALE.get(f, "linear")
    return {a["method"] + " (re-scored, %s q)" % s: {"families": a["families"]} for a in r["aggregate"]
            if a["scale"] == s}
def load(p):
    try:
        return json.load(open(p))
    except Exception:
        return {}
fmt = lambda x: "-" if x is None else "%.3f" % x
L = ["# heldout (v4.1 T1/T3, v4.1 T4 rev 2 log q, v4 T2): gates, base Qwen3.8-27B and cs1 (same 40 problems, "
     "B 40, 3 seeds)", "",
     "Base: its v4 heldout episodes re-scored against the measurement's problem files. Gates: score_gates_<F>.json "
     "as copied to Orchard (scored against the files they ran on).", "",
     "| family | method | S_20 | S_B | feas@20 | feas@B | objective@20 / ordinary (median) | objective@B / ordinary (median) | episodes |",
     "|---|---|---|---|---|---|---|---|---|"]
for f in fams:
    srcs = [(os.path.join(gates, "score_gates_%s.json" % f), None),
            (os.path.join(base, "score_%s.json" % f), None),
            (os.path.join(cs1, "score_%s.json" % f), None)]
    for p, _ in srcs:
        got = base_rescored(f) if p == os.path.join(base, "score_%s.json" % f) else None
        for m, v in (got or load(p)).items():
            for fam, s in (v.get("families") or {}).items():
                L.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (fam, m, fmt(s.get("S_20")), fmt(s.get("S_B")),
                         fmt(s.get("feasible_rate_20")), fmt(s.get("feasible_rate_B")),
                         fmt(s.get("objective_20_over_ordinary_median")), fmt(s.get("objective_B_over_ordinary_median")),
                         s.get("n_episodes")))
missing = [f for f in fams if not os.path.exists(os.path.join(gates, "score_gates_%s.json" % f))]
if missing:
    L += ["", "gate scores not on Orchard for: %s" % " ".join(missing)]
open(out, "w").write("\n".join(L) + "\n")
print("\n".join(L))
EOF
~/bin/gbk.sh $OUT $ORCH_REL keep >> $OUT/logs/backup.log 2>&1 && log "backed up to gdrive:dopt_backup/$ORCH_REL" \
  || log "Drive backup from the compute node failed; run ~/bin/gbk.sh $OUT $ORCH_REL keep on the login node"
log "done"
exit 0
