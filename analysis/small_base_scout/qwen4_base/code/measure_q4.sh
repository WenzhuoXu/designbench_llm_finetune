#!/bin/bash
# QWEN4 BASE (coordinator 12-05 afternoon, owner-approved): Qwen/Qwen4-35B-A3B-FP8 @ 4d35041f, base, thinking on
# (reasoning_effort unset = the template's default "high"), on the same 40 v4 heldout problems, seed 0, B 40, format v2,
# think budget 8,000 with forced close, answer cap 1,024, k_recent 3, max-model-len 131072. Derived from
# dopt9b_measure_r3.sh. Changes: the harness is repo_q4 (55159df's dopt + two env switches, Q4_PATCH.txt):
# DOPT_TRUST_REMOTE_CODE=1 renders with Qwen4's reference tokenizer (tiktoken; transformers' import scan is satisfied by
# an xgrammar stub in $Q/pylib), DOPT_CLOSE_TEXT='</think>' (Qwen4's template closes thinking with '</think>' right
# after the reasoning; the Qwen3.x form is '\n</think>\n\n'). Sampling: the Qwen4 card's thinking mode (T 1.0,
# top-p .95, top-k 20, presence 0). One arm (q4, method base_qwen4_35b_a3b); the table re-scores it with the round-3,
# round-2, round-1, base-9B and base-27B arms and pairs Qwen4 against base 27B, round-3 9B and base 9B.
# (Round-3 header below.)
# ROUND 3 (coordinator 12-05 09:33): the round-3 adapter (run3/final, method cs3_qwen35_9b) on the same 40 v4 heldout
# problems as rounds 1-2, seed 0, same settings; base-9B, round-1 (M1=meas) and round-2 (M2=meas_r2) arms are reused,
# not rerun. Derived from dopt9b_measure_r2.sh: output M=meas_r3; the bundle's env_pinned.sh is sourced after env.sh
# (drc rule since 12-04: pinned CPU dispatch; readings identical, design keys replay bitwise on trace); the table adds
# the round-3 arm and pairs r3 vs base 9B, r3 vs r2, r3 vs r1, r2 vs base 9B, r1 vs base 9B, 27B vs r3 and 27B vs r2.
# (Round-2 and round-1 headers below.)
# ROUND 2 (coordinator 12-04 10:05): the round-2 adapter (run2/final, method cs2_qwen35_9b) on the same 40 v4 heldout
# problems as round 1, seed 0, same settings; the base-9B arm is reused from round 1, not rerun.
# The 9B line's one measurement (coordinator 12-03 addenda; template slurm/dopt_v4_measure_cs1_stage.sh): base
# Qwen3.5-9B @ c2022362 and the cold-start adapter, each on the v4 heldout (40 problems = 10 per family, 3 seeds,
# B 40). Harness clients and solvers run on drc's CPUs (solver bundle /storage/wxu/dopt/solvers); the model runs
# on the endpoint the coordinator names. This script starts nothing on a GPU.
#   endpoint: ENDPOINT_FILE = a file of two lines, URL then key (the owner's Colab vLLM behind a cloudflared tunnel,
#             analysis/colab_infra; the key is read from the file, never put on a command line), or URLS = a comma
#             list of unkeyed OpenAI-compatible servers (least-loaded dispatch per decision, dopt/llm.py).
#             The endpoint serves the base model as BASE_NAME (default base) and the adapter as the LoRA module
#             SFT_NAME (default sft9b; vLLM --enable-lora --max-lora-rank 64 --lora-modules sft9b=<adapter>).
# Settings as the 9B base arm of the scout and the 27B measurement: format v2, B 40, thinking force-closed at
# 8,000, answer cap 1,024, k_recent 3, max-model-len 131072, template-default render {preserve_thinking: False}
# (the prompt of the rows), sampling from the 9B model card (T 1.0, top-p .95, top-k 20, presence penalty 1.5),
# per-decision checkpoints (a restart resumes), replay-verified.
# Problem files (coordinator 12-03): v4.1 T1/T3, v4.1 T4 heldout rev 2 (log q), v4 T2.
# Output $M/runs/{sft,base}/episodes_<F>; partial summaries every 20 min; at the end dopt.rescore of both arms,
# the base Qwen3.8-27B arm and the gates against the same files, and meas_table.py -> $M/compare.md; Drive backup.
# Usage (drc): ENDPOINT_FILE=~/.colab_vllm bash dopt9b_measure.sh     or     URLS=http://h:p/v1 bash dopt9b_measure.sh
set -uo pipefail
W=/home/wxu/dopt_9b; Q=/storage/wxu/qwen4; M=${M:-$Q/meas_q4}; M1=$W/meas; M2=$W/meas_r2; M3=$W/meas_r3   # M3: round-3 arm
SOLV=/storage/wxu/dopt/solvers
H=$Q/repo_q4                                    # 55159df's dopt + DOPT_TRUST_REMOTE_CODE / DOPT_CLOSE_TEXT
MODEL=/storage/wxu/huggingface/hub/models--Qwen--Qwen4-35B-A3B-FP8/snapshots/4d35041fcd017a5608bd83bb65388757919d029c
ADAPTER=none
BASE_NAME=${BASE_NAME:-qwen4}; SFT_NAME=$BASE_NAME
ARMS=${ARMS:-"q4"}
FAMS=${FAMS:-"T4 T3 T1 T2"}
CONC=${CONC:-6}                                 # episodes at once per arm and family
SEED_PHASES=${SEED_PHASES:-"1"}               # addendum 3: seed 0 of both arms first, then seeds 1-2
SAMPLING="--temperature 1.0 --top-p 0.95 --top-k 20"   # Qwen4 card, thinking mode (presence 0, min-p 0)
pf() {
  local v="PF_$1"; [ -n "${!v:-}" ] && { echo "${!v}"; return; }
  case $1 in T1|T3) echo $M1/data/v4.1/$1/heldout.jsonl ;; T4) echo $M1/data/v4.1/T4/heldout_rev2.jsonl ;;
             *) echo /storage/wxu/dopt/data/families/v4/$1/heldout.jsonl ;; esac
}
log() { echo "=== $(date '+%F %T') $*" | tee -a $M/LOG.txt; }
mkdir -p $M/logs $M/state $M/partial $M/runs $W/tmp
export TMPDIR=$W/tmp HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
[ -f $H/dopt/FORMAT_V2 ] || { log "ABORT: $H lacks dopt/FORMAT_V2"; exit 3; }
[ -f $MODEL/tokenization_qwen4.py ] || { log "ABORT: Qwen4 snapshot $MODEL missing"; exit 4; }
export DOPT_CODE=$H; source $SOLV/env.sh; source $SOLV/env_pinned.sh
export DOPT_CODE=$H PYTHONPATH=$H:$Q/pylib DOPT_TRUST_REMOTE_CODE=1 DOPT_CLOSE_TEXT='</think>'
HPY=$DOPT_PY
ASHA=none
RANK=none

# ---- endpoint
HDR=$TMPDIR/auth_hdr_$$; : > $HDR; chmod 600 $HDR
if [ -n "${ENDPOINT_FILE:-}" ]; then
  export DOPT_ENDPOINT_FILE=$ENDPOINT_FILE
  ROOT=$(sed -n 1p $ENDPOINT_FILE | sed 's#/*$##; s#/v1$##')
  printf 'Authorization: Bearer %s\n' "$(sed -n 2p $ENDPOINT_FILE)" > $HDR
  URLS="$ROOT/v1"
fi
[ -n "${URLS:-}" ] || { log "ABORT: set ENDPOINT_FILE or URLS"; exit 5; }
trap 'rm -f $HDR' EXIT
for U in ${URLS//,/ }; do
  got=$(curl -s --max-time 60 -H @$HDR "${U%/}/models")
  for n in $BASE_NAME $SFT_NAME; do
    echo "$got" | grep -q "\"$n\"" || { log "ABORT: $U does not serve '$n': $(echo $got | cut -c1-300)"; exit 6; }
  done
done
log "Qwen4 base measurement: endpoint(s) $(echo $URLS | sed 's#https\?://\([^/]*\).*#\1#g') serve $BASE_NAME; tokenizer $MODEL (reference, trust_remote_code); close text $(printf %q "$DOPT_CLOSE_TEXT"); arms $ARMS; families $FAMS; CONC $CONC"
for F in $FAMS; do log "$F problems: $(pf $F) ($(wc -l < $(pf $F)) problems, sha256 $(sha256sum < $(pf $F) | cut -c1-16))"; done

arm_model() { echo $BASE_NAME; }
arm_method() { echo base_qwen4_35b_a3b; }
arm_actor() { echo "Qwen/Qwen4-35B-A3B-FP8@4d35041f"; }
arm_ckpt() { echo "base"; }

partial() {
  local A=$1 F=$2
  $HPY -m dopt.cli score --episodes $M/runs/$A/episodes_$F --out $M/partial/score_${A}_$F.json > /dev/null 2>&1
  $HPY - $M/partial > /dev/null 2>&1 <<'EOF'
import glob, json, os, sys, time
d = sys.argv[1]
L = ["# 9B measurement, partial (finished episodes only; %s)" % time.strftime("%Y-%m-%d %H:%M"), "",
     "| arm | family | episodes | S_20 | S_B | feas@B | objective@B / ordinary (median) |", "|---|---|---|---|---|---|---|"]
f3 = lambda x: "-" if x is None else "%.3f" % x
for p in sorted(glob.glob(os.path.join(d, "score_*_*.json"))):
    arm = os.path.basename(p)[6:].rsplit("_", 1)[0]
    for m, v in json.load(open(p)).items():
        for fam, s in (v.get("families") or {}).items():
            L.append("| %s | %s | %s | %s | %s | %s | %s |" % (arm, fam, s.get("n_episodes"), f3(s.get("S_20")), f3(s.get("S_B")),
                     f3(s.get("feasible_rate_B")), f3(s.get("objective_B_over_ordinary_median"))))
open(os.path.join(d, "summary.md"), "w").write("\n".join(L) + "\n")
EOF
}

ready() {
  local F=$1
  [ -f $M/state/$F.bad ] && return 1
  [ -s $(pf $F) ] || { log "$F: problem file $(pf $F) missing"; touch $M/state/$F.bad; return 1; }
  if [ ! -f $M/state/$F.checked ]; then
    if $HPY -m dopt.solver_check $(pf $F) --per source --n 1 --out $M/state/$F.check.json > $M/logs/$F.check.log 2>&1; then
      touch $M/state/$F.checked; log "$F: solver check exact"
    else
      log "$F: SOLVER MISMATCH (logs/$F.check.log); family not run"; touch $M/state/$F.bad; return 1
    fi
  fi
}


# ---- tables: every arm re-scored against the measurement's files (scale of record: T4 log), then the table
tables() {   # suffix
  local S=$1 EP=() PR=()
  for F in $FAMS; do
    PR+=(--problems $(pf $F))
    [ -d $M/runs/q4/episodes_$F ] && EP+=(--episodes $M/runs/q4/episodes_$F)             # Qwen4
    [ -d $M3/runs/sft/episodes_$F ] && EP+=(--episodes $M3/runs/sft/episodes_$F)          # round 3
    [ -d $M2/runs/sft/episodes_$F ] && EP+=(--episodes $M2/runs/sft/episodes_$F)          # round 2
    for A in sft base; do [ -d $M1/runs/$A/episodes_$F ] && EP+=(--episodes $M1/runs/$A/episodes_$F); done   # round 1, base 9B
    [ -d $M1/ref/v4_heldout_base/episodes_$F ] && EP+=(--episodes $M1/ref/v4_heldout_base/episodes_$F)
    [ -d $M1/ref/gates_$F ] && EP+=(--episodes $M1/ref/gates_$F)
  done
  $HPY -m dopt.rescore score "${EP[@]}" "${PR[@]}" --pair base_qwen4_35b_a3b:base_qwen38 --pair base_qwen4_35b_a3b:cs3_qwen35_9b --pair base_qwen4_35b_a3b:base_qwen35_9b --pair base_qwen38:cs3_qwen35_9b --pair cs3_qwen35_9b:base_qwen35_9b --out $M/rescore_$S > $M/logs/rescore_$S.log 2>&1 \
    || log "rescore $S failed ($(tail -2 $M/logs/rescore_$S.log))"
  local GATE_ARMS
  GATE_ARMS=$($HPY -c "
import glob, json
ms = set()
for p in glob.glob('$M1/ref/gates_*/**/*.jsonl', recursive=True):
    try:
        ms.add(json.loads(open(p).readline())['method'])
    except Exception:
        pass
print(' '.join('--arm %s=gate:%s' % (m, m) for m in sorted(ms)))")
  $HPY $W/code_meas/meas_table.py --rescore $M/rescore_$S.json "${PR[@]}" "${EP[@]}" \
    --arm base_qwen4_35b_a3b="base Qwen4-35B-A3B (FP8)" --arm cs3_qwen35_9b="SFT 9B round 3 (cs3)" --arm cs2_qwen35_9b="SFT 9B round 2 (cs2)" --arm cs1_qwen35_9b="SFT 9B round 1 (cs1)" --arm base_qwen35_9b="base Qwen3.5-9B" --arm base_qwen38="base Qwen3.8-27B" \
    --arm teacher_dsv41f="Flash teacher" $GATE_ARMS --ref base_qwen38 --out $M/compare_$S > $M/logs/table_$S.log 2>&1 \
    && log "TABLE $S READY: $M/compare_$S.md" || log "table $S failed ($(tail -3 $M/logs/table_$S.log))"
}

# ---- phases (addendum 3): seed 0 of every arm and family first, then seeds 1-2. dopt.cli llm --seeds N runs
# seeds 0..N-1 and skips finished episodes (per-decision checkpoints resume partial ones).
LAST_PHASE=${SEED_PHASES##* }
for NS in $SEED_PHASES; do
  declare -A PID=() FAILS=()
  LASTP=0
  log "phase: seeds 0-$((NS - 1)) for arms '$ARMS', families '$FAMS'"
  while :; do
    for K in "${!PID[@]}"; do
      kill -0 ${PID[$K]} 2>/dev/null && continue
      wait ${PID[$K]}; rc=$?
      A=${K%%:*}; F=${K##*:}
      log "$A $F (seeds <$NS): client exit $rc ($(tail -1 $M/logs/${A}_$F.client.log | cut -c1-200))"
      unset "PID[$K]"
      partial $A $F
      if [ $rc -eq 0 ]; then
        touch $M/state/${A}_$F.n$NS.done
        if [ "$NS" = "$LAST_PHASE" ]; then
          $HPY -m dopt.cli verify --episodes $M/runs/$A/episodes_$F --problems $(pf $F) --workers 16 \
            --out $M/runs/$A/verify_$F.json > $M/logs/${A}_$F.verify.log 2>&1
          $HPY -m dopt.cli score --episodes $M/runs/$A/episodes_$F --out $M/runs/$A/score_$F.json >> $M/logs/${A}_$F.verify.log 2>&1
          log "$A $F verify: $(head -c 140 $M/runs/$A/verify_$F.json | tr -d '\n')"
        fi
      else
        FAILS[$K]=$(( ${FAILS[$K]:-0} + 1 ))
        [ ${FAILS[$K]} -ge 3 ] && { touch $M/state/${A}_$F.bad; log "$A $F: 3 client failures; stopped"; }
      fi
    done
    for A in $ARMS; do
      for F in $FAMS; do
        K=$A:$F
        [ -f $M/state/${A}_$F.n$NS.done ] || [ -f $M/state/${A}_$F.bad ] || [ -n "${PID[$K]:-}" ] && continue
        ready $F || continue
        log "$A $F: seeds 0-$((NS - 1)) start (model $(arm_model $A))"
        $HPY -m dopt.cli llm --problems $(pf $F) --base-url $URLS --model $(arm_model $A) \
          --tokenizer $MODEL --method $(arm_method $A) --actor-id "$(arm_actor $A)" --checkpoint "$(arm_ckpt $A)" \
          --seeds $NS --concurrency $CONC --think-budget 8000 --answer-cap 1024 --max-model-len 131072 $SAMPLING \
          --no-token-ids --out $M/runs/$A/episodes_$F >> $M/logs/${A}_$F.client.log 2>&1 &
        PID[$K]=$!
      done
    done
    if [ $(( $(date +%s) - LASTP )) -ge 1200 ]; then
      for A in $ARMS; do for F in $FAMS; do [ -d $M/runs/$A/episodes_$F ] && partial $A $F; done; done; LASTP=$(date +%s)
    fi
    left=0
    for A in $ARMS; do for F in $FAMS; do
      [ -f $M/state/${A}_$F.n$NS.done ] || [ -f $M/state/${A}_$F.bad ] || [ -f $M/state/$F.bad ] || left=1
    done; done
    if [ $left -eq 0 ] && [ ${#PID[@]} -eq 0 ]; then log "phase seeds <$NS done"; break; fi
    sleep 60
  done
  tables s$NS
  unset PID FAILS
done
if [ -n "${NO_BACKUP:-}" ]; then
  :                                             # the caller backs up after it has freed the GPU
elif [ -x ~/bin/gbk.sh ]; then
  ~/bin/gbk.sh $M drc/storage/qwen4/meas_q4 keep >> $M/logs/backup.log 2>&1 && log "backed up to gdrive:dopt_backup/drc/storage/qwen4/meas_q4"
else
  rclone copy $M gdrive:dopt_backup/drc/storage/qwen4/meas_q4 >> $M/logs/backup.log 2>&1 && log "copied to gdrive:dopt_backup/drc/storage/qwen4/meas_q4"
fi
log "done"
