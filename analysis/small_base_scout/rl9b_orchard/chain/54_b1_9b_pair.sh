#!/bin/bash
# Chain stage (dopt_sft/chain_v3.sh): 9B same-state pair mode (coordinator 12-07 15:35, second method; prepared, not
# installed). The P7 pair form of dopt_rl (design_v2 section 9) on the 9B:
#   start      merged_run3 (SWITCH.env MODEL) + fresh LoRA r64/a128 (B = 0), fresh optimizer and sampler
#   reference  veRL's stock adapter-off pass (no_lora_adapter -> PeftModel.disable_adapter) = merged_run3
#   pairs      per prefix draw at most one: the siblings' largest R difference between different branch decisions,
#              chosen valid, and (new) at least the cell's floor (configs/pair_floor_9b.json, cell = family|phase0)
#   loss       softplus(-70 (rho_c - rho_r)) + 1.0 x chosen NLL, as gpg rows (dopt_rl/pairs.py), one optimizer step
#              per chunk of up to 64 pairs, lr 1e-5 constant, no warm-up, betas [.9, .95], grad clip 1.0
#   round 1    run2's update-1 branch rows (run2/fallback/update1_branch_rows.pt, md5 477a00c7: 512 j = 0 rows sampled
#              from merged_run3 + B = 0 LoRA = this run's start), copied here; later rounds sample four siblings per
#              prefix with the same agent loop, reward, repair continuation and sampler
#   pool       pool_r3_9b (r3's: pool_v1_9b byte-identical + 493 unused train problems' initial states)
# This stage writes trigger.json (mode pair) itself on the first start, so b1_stage_9b.sh skips the GPG phase and runs
# the pair phase directly. Code = $R9/impl_pair: impl_r3 with dopt_rl/{pairs,trainer}.py, configs/b1_9b.yaml and
# scripts/b1_stage_9b.sh replaced and configs/pair_floor_9b.json added (MD5SUMS in the dir).
# Exit codes: those of b1_stage_9b.sh (0 finished, 5 pool / merged weights / impl missing, 7 trainer failed,
# 9 a path inside dopt_b1, 75 time limit), 2 SWITCH.env missing.
set -uo pipefail
W=/project/community/wxu2
R9=$W/dopt_b1_9b
CONF=$R9/SWITCH.env
IMPL=$R9/impl_pair
RUN=$R9/run3pair
POOL=$R9/pool_r3_9b
DREL=trace/scratch/dopt/b1/pool_r3_9b
SEED=$IMPL/configs/adv_scale_seed_9b_r3.json
U1=$R9/run2/fallback/update1_branch_rows.pt
U1_MD5=477a00c75c67f9b810a8d3bfa1e58dde
log() { echo "$(date '+%F %T') [54_b1_9b_pair] $*"; }
[ -s $CONF ] || { log "ABORT: $CONF missing (template dopt_sft/pending/SWITCH.env.template)"; exit 2; }
source $CONF
: "${MODEL:?SWITCH.env: MODEL unset}"
for p in "$IMPL" "$RUN" "$POOL" "$MODEL"; do
  case "$(realpath -m "$p")/" in
    $W/dopt_b1/*) log "ABORT: $p is inside the 27B run's $W/dopt_b1"; exit 9 ;;
  esac
done
[ -s $MODEL/MERGE.json ] || { log "ABORT: merged start weights $MODEL/MERGE.json missing"; exit 5; }
[ -s $IMPL/configs/b1_9b.yaml ] && [ -s $IMPL/configs/pair_floor_9b.json ] && [ -s $SEED ] \
  && [ -s $IMPL/scripts/b1_stage_9b.sh ] && grep -q '^  pair_dr_floor:' $IMPL/configs/b1_9b.yaml \
  || { log "ABORT: $IMPL lacks scripts/b1_stage_9b.sh, configs/pair_floor_9b.json, $SEED or a b1_9b.yaml with dopt.pair_dr_floor"; exit 5; }
rclone lsf gdrive:dopt_backup/$DREL/pool.jsonl --contimeout 30s --timeout 120s >/dev/null 2>&1 \
  || [ -s $POOL/pool.jsonl ] \
  || { log "ABORT: pool_r3_9b is neither on Drive ($DREL) nor in $POOL"; exit 5; }
mkdir -p $RUN/fallback
# First start only (no trigger.json, no pair checkpoint): round 1's rows, the scale state the trainer's statistics code
# keeps (not used by the pair loss; S empty so nothing is read from the 27B run), and trigger.json, written last.
if [ ! -f $RUN/trigger.json ] && [ ! -f $RUN/ckpt_pair/latest_checkpointed_iteration.txt ]; then
  F=$RUN/fallback/update1_branch_rows.pt
  if [ "$(md5sum < $F 2>/dev/null | cut -c1-32)" != "$U1_MD5" ]; then
    cp $U1 $F.tmp && [ "$(md5sum < $F.tmp | cut -c1-32)" = "$U1_MD5" ] && mv $F.tmp $F \
      || { rm -f $F.tmp; log "ABORT: could not copy $U1 (md5 $U1_MD5) to $F"; exit 5; }
  fi
  [ -f $RUN/adv_scale.json ] || { cp $SEED $RUN/adv_scale.json.tmp && mv $RUN/adv_scale.json.tmp $RUN/adv_scale.json; } \
    || { log "ABORT: could not write $RUN/adv_scale.json"; exit 5; }
  python3 -c "
import json, os, sys, time
run, src, md5 = sys.argv[1:4]
rec = {'update': 1, 'mode': 'pair', 'branch_rows': os.path.join(run, 'fallback', 'update1_branch_rows.pt'),
       'branch_rows_source': src, 'branch_rows_md5': md5, 'sampler_state': None,
       'note': 'written by stages/54_b1_9b_pair.sh: same-state pair mode from the start; round 1 = run2 update-1 branch rows',
       'time': time.strftime('%Y-%m-%dT%H:%M:%S')}
json.dump(rec, open(os.path.join(run, 'trigger.json.tmp'), 'w'), indent=1)
os.replace(os.path.join(run, 'trigger.json.tmp'), os.path.join(run, 'trigger.json'))
" $RUN $U1 $U1_MD5 || { log "ABORT: could not write $RUN/trigger.json"; exit 5; }
  log "first start: round-1 rows from $U1, trigger.json (mode pair), adv_scale.json (S empty)"
fi
log "start: run $RUN, impl $IMPL, pool $POOL, floor $(tr -d ' \n' < $IMPL/configs/pair_floor_9b.json | cut -c1-200), DOPT_B1_9B_MODEL=$MODEL ($(python3 -c "import json; m=json.load(open('$MODEL/MERGE.json')); print(m.get('adapter'), m.get('adapter_sha1','')[:12])" 2>/dev/null))"
export DOPT_B1_9B_MODEL=$MODEL DOPT_B1_9B_IMPL=$IMPL DOPT_B1_9B_RUN=$RUN DOPT_B1_9B_POOL=$POOL POOL_DREL=$DREL POOL_WAIT_MIN=0
exec bash $IMPL/scripts/b1_stage_9b.sh
