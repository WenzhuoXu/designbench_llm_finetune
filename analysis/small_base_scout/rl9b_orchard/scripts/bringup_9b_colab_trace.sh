#!/bin/bash
#SBATCH -p biosimmlab
#SBATCH --qos=normal
#SBATCH -A biosimmlab
#SBATCH -c 64
#SBATCH --mem=96G
#SBATCH -t 0-01:30:00
#SBATCH -J dopt_9bpool_bringup
#SBATCH -o /trace/scratch/biosimmlab/wxu2/dopt/runs/v4_train_sft9b_bringup/logs/job_%j.out
# Bring-up of the Colab serving layout (coordinator 12-06 ~01:00; binding rule 8 infra vetting) with run2/final, so the
# 05:3x round-3 start is not the first run of pairing, upload, merge, gateway and tunnel. Everything goes to a separate
# directory; the episodes are discarded. Same client settings as trainpool_9b_colab_trace.sh, at its planned concurrency
# (88 problems = vLLM max-num-seqs on the G4), for BRINGUP_MIN minutes, plus one long request (> 100 s) through the tunnel.
# Then the runtime is told to delete itself. Measured: vLLM version and args, KV, GPU memory peak, generation tokens/s,
# decisions finished, the long request's duration and padding.
set -uo pipefail
S=/trace/scratch/biosimmlab/wxu2/dopt
C=$S/code/b1_9b
H=$C/harness
PY=$S/envs/harness/bin/python
TOK=$S/hf/home/hub/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a
V4=$S/data/families/v4
OUT=$S/runs/v4_train_sft9b_bringup
AD=$OUT/adapter/run2/final
RC=${RCLONE:-$HOME/bin/rclone}
CTL="$PY -I $C/colab/colab_ctl.py"
BRINGUP_MIN=${BRINGUP_MIN:-9}
NPROB=${NPROB:-22}                        # per family -> 88 episodes at once
mkdir -p $OUT/logs $OUT/state $OUT/episodes $S/tmp
LOG=$OUT/LOG.txt
log() { echo "=== $(date '+%F %T') $*" | tee -a $LOG; }
export CONDA_PKGS_DIRS=$S/cache/conda_pkgs PIP_CACHE_DIR=$S/cache/pip XDG_CACHE_HOME=$S/cache/xdg HF_HOME=$S/hf/home
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=0 TMPDIR=$S/tmp PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH=$H LD_LIBRARY_PATH=$S/envs/harness/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH} DOPT_PYTHON=$PY
export DOPT_ENDPOINT_FILE=$HOME/.colab_vllm
cd $H
mkdir -p $AD
$RC copy gdrive:dopt_backup/drc/home/dopt_9b/run2/final $AD --contimeout 30s --timeout 300s --retries 5 || { log "ABORT: run2/final fetch"; exit 2; }
WANT=$(sha1sum < $AD/adapter_model.safetensors | cut -d' ' -f1)
log "bring-up start on $(hostname): adapter run2/final sha1 $WANT"
$CTL newkey --marker $OUT/state/key_new >> $OUT/logs/ctl.log 2>&1
: > $OUT/problems.jsonl
for F in T4 T1 T3 T2; do head -n $NPROB $V4/$F/train.jsonl >> $OUT/problems.jsonl; done
T0=$(date +%s)
$CTL ensure --adapter $AD --merge-script $C/scripts/merge_sft_adapter.py --want-sha1 $WANT \
  --merged-dir $OUT/merged_unused --sums-out $OUT/merged.SHA1SUMS --wait-min 40 >> $OUT/logs/ctl.log 2>&1
E=$?
log "ensure rc $E after $(( $(date +%s) - T0 )) s: $(tail -1 $OUT/logs/ctl.log | cut -c1-900)"
if [ $E -ne 0 ]; then
  $CTL status >> $OUT/logs/ctl.log 2>&1
  for n in colab_side pip merge vllm; do $PY -I - "$n" >> $OUT/logs/colab_$n.log 2>&1 <<'EOF'
import os, sys, urllib.request
l = open(os.path.expanduser("~/.colab_vllm")).read().splitlines()
u = (l[0].split(",")[0] if l[0] else open(os.path.expanduser("~/.colab_pair")).read().split()[0]).rstrip("/")
r = urllib.request.Request(u + "/dopt/log?name=" + sys.argv[1], headers={"Authorization": "Bearer " + l[1].strip()})
print(urllib.request.urlopen(r, timeout=60).read().decode())
EOF
  done
  $CTL shutdown >> $OUT/logs/ctl.log 2>&1
  log "bring-up FAILED before serving; logs in $OUT/logs; shutdown requested"
  exit 4
fi
URLS=$(sed -n 1p $HOME/.colab_vllm)
( $PY -I $C/colab/colab_longreq.py 14000 >> $OUT/logs/longreq.log 2>&1 ) &
LP=$!
setsid $PY -m dopt.cli llm --problems $OUT/problems.jsonl --base-url "$URLS" --model base --tokenizer $TOK \
  --method bringup_r2 --actor-id "bring-up run2" --checkpoint "bring-up" --seeds 1 --concurrency 88 \
  --think-budget 8000 --answer-cap 1024 --max-model-len 131072 \
  --temperature 1.0 --top-p 0.95 --top-k 20 --presence-penalty 1.5 --no-token-ids --out $OUT/episodes \
  >> $OUT/logs/client.log 2>&1 &
CP=$!
TC=$(date +%s)
while [ $(( $(date +%s) - TC )) -lt $(( BRINGUP_MIN * 60 )) ] && kill -0 $CP 2>/dev/null; do
  echo "$(date +%s) $($CTL status 2>&1 | tail -1)" >> $OUT/logs/rate.log
  sleep 60
done
kill -TERM -- -$CP 2>/dev/null; sleep 10; kill -KILL -- -$CP 2>/dev/null
for i in $(seq 1 30); do kill -0 $LP 2>/dev/null || break; sleep 10; done
kill $LP 2>/dev/null
echo "$(date +%s) $($CTL status 2>&1 | tail -1)" >> $OUT/logs/rate.log
for n in vllm pip; do $PY -I - "$n" > $OUT/logs/colab_$n.log 2>&1 <<'EOF'
import os, sys, urllib.request
l = open(os.path.expanduser("~/.colab_vllm")).read().splitlines()
r = urllib.request.Request(l[0].split(",")[0].rstrip("/") + "/dopt/log?name=" + sys.argv[1],
                           headers={"Authorization": "Bearer " + l[1].strip()})
print(urllib.request.urlopen(r, timeout=60).read().decode())
EOF
done
$CTL shutdown >> $OUT/logs/ctl.log 2>&1
log "client stopped after $(( $(date +%s) - TC )) s; shutdown requested; long request: $(tail -1 $OUT/logs/longreq.log)"
$PY -I - $OUT <<'EOF' | tee -a $LOG
import glob, json, os, sys
out = sys.argv[1]
rows = [l.split(" ", 1) for l in open(out + "/logs/rate.log")]
pts = []
for t, s in rows:
    kv = dict(x.split("=", 1) for x in s.strip().split(" | ") if "=" in x)
    if "gen_tokens_total" in kv:
        pts.append((int(t), float(kv["gen_tokens_total"]), kv.get("gpu_mem_peak_mib"), kv.get("vllm_version"), kv.get("kv")))
dec, think = 0, []
for p in glob.glob(out + "/episodes/*/*.jsonl*"):
    for l in open(p):
        try:
            r = json.loads(l)
        except ValueError:
            continue
        if r.get("type") == "node":
            dec += 1
            rep = (r.get("reply") or {}) if isinstance(r.get("reply"), dict) else {}
            tt = rep.get("think_tokens") if rep else r.get("think_tokens")
            if isinstance(tt, (int, float)):
                think.append(tt)
if len(pts) >= 2:
    (t0, g0, *_), (t1, g1, peak, ver, kv) = pts[0], pts[-1]
    print("generation %.0f tok/s over %d s (%d tokens); GPU memory peak %s MiB; vLLM %s; %s" % ((g1 - g0) / max(1, t1 - t0), t1 - t0, g1 - g0, peak, ver, kv))
print("decisions logged: %d; think tokens per decision: mean %s" % (dec, round(sum(think) / len(think)) if think else "n/a"))
EOF
log "bring-up done"
