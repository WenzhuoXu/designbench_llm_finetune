#!/bin/bash
#SBATCH -p biosimmlab
#SBATCH --qos=normal
#SBATCH -A biosimmlab
#SBATCH -c 64
#SBATCH --mem=128G
#SBATCH -t 1-00:00:00
#SBATCH -J dopt_b1_pool
#SBATCH -o /trace/scratch/biosimmlab/wxu2/dopt/b1/logs/pool_%j.out
# B1 prefix pool (design_v2 section 1), CPU job on trace (spec_v1 section 9).
#   sbatch scripts/build_pool.sh                  (pass --qos=normal explicitly if submitting through the slurm MCP)
# Inputs (v4, train split only):
#   problems   $V4/<FAM>/train.jsonl
#   teacher    $R/teacher_<FAM>/<method>/<pid>__s<seed>.jsonl     (run roots, dopt.cli._episode_files layout)
#   base       $BASE_RUNS (optional, space-separated run roots of base / student episodes on train problems)
# TODO(confirm): where the drc base-on-train episodes (slurm/dopt_v4_train_base_drc.sh, /storage/wxu/dopt/runs/
#   v4_train_base, Drive keep) land on trace; set BASE_RUNS to that run root once copied.
# $S/envs/harness has torch (slurm/dopt_toy_run.sh:16-21; DoptPrefixDataset subclasses torch Dataset) and
#   transformers (slurm/dopt_teacher_check.sh:14), whose transformers / tokenizers / jinja2 versions the solver
#   bundle pins for measurement (slurm/dopt_bundle_build.sh:7, 52-53), so pool renders equal measurement's.
# Each episode is admitted only with think budget 8,000 and k_recent 3 in its header, replay-verified by
# re-solving every call, rejected on an episode-level mismatch other than ledger / score, cut at the first
# mismatching decision; prefixes upto = 1 .. t_m, plus the initial state of every train problem. Every
# candidate is rendered once with the harness render (Qwen3.8-27B tokenizer) for k_used and prompt_len.
# Output: $OUT/{pool.jsonl (written last), episodes/*.jsonl (compact logs), family_units.json, pool_report.json};
# entries' `log` paths are relative to $OUT, so the directory can be copied to Orchard as is.
# Then a Drive copy (gbk.sh keep) for the Orchard login node to fetch.
# Exit codes: 0 done, 2 inputs missing, 3 harness checkout lacks format v2, 4 build failed, 5 relay failed.
set -uo pipefail
S=/trace/scratch/biosimmlab/wxu2/dopt
PY=${PY:-$S/envs/harness/bin/python}
TOK=${TOK:-$S/hf/Qwen3.8-27B-tok}
H=${H:-/trace/home/wxu2/dopt/repo/harness}
IMPL=${IMPL:-/trace/home/wxu2/dopt/b1/impl}          # holds dopt_rl/ (this package)
V4=${V4:-$S/data/families/v4}
R=${R:-$S/runs/harness/v4}
FAMS=${FAMS:-"T1 T2 T3 T4"}
BASE_RUNS=${BASE_RUNS:-$S/runs/v4_train_base/episodes}   # v3: run root of base-on-train episodes (drc j2878 + Orchard stage 15, both relayed to <root>/base_qwen38/)
OUT=${OUT:-$S/b1/pool_v1}
DREL=${DREL:-trace/scratch/dopt/b1/pool_v1}
W=${SLURM_CPUS_PER_TASK:-${WORKERS:-32}}
log() { echo "=== $(date '+%F %T') $*"; }
mkdir -p $OUT $S/b1/logs $S/tmp
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=0 TMPDIR=$S/tmp
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
export CONDA_PKGS_DIRS=$S/cache/conda_pkgs PIP_CACHE_DIR=$S/cache/pip XDG_CACHE_HOME=$S/cache/xdg HF_HOME=$S/hf/home
export PYTHONPATH=$H:$IMPL
export LD_LIBRARY_PATH=$S/envs/harness/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}   # the env's libstdc++ (numpy needs GLIBCXX_3.4.29; trace's /lib64 is older)
# T1 LOADBench re-solves run the extractor as $DOPT_PYTHON (dopt/families/t1_analog/records.py:587, default `python`
# from PATH). At RL time that is the bundle python, whose packages are pinned to this env (dopt_bundle_build.sh:52), so
# replay verification here uses the same interpreter instead of whatever `python` the submitting shell's PATH holds.
export DOPT_PYTHON=$PY
[ -f $H/dopt/FORMAT_V2 ] || { log "ABORT: $H lacks dopt/FORMAT_V2"; exit 3; }
[ -d $IMPL/dopt_rl ] || { log "ABORT: $IMPL/dopt_rl missing"; exit 2; }
[ -f $OUT/pool.jsonl ] && { log "pool exists: $OUT/pool.jsonl ($(wc -l < $OUT/pool.jsonl) prefixes); skip build"; }
$PY -c 'import skfem' 2>/dev/null || $S/envs/harness/bin/pip install -q scikit-fem==12.0.2   # as slurm/dopt_pilot.sh

PROBS=(); RUNS=()
for F in $FAMS; do
  [ -s $V4/$F/train.jsonl ] || { log "ABORT: $V4/$F/train.jsonl missing"; exit 2; }
  PROBS+=($V4/$F/train.jsonl)
  # v3: teacher episodes are NOT prefix sources (off-policy histories; records_attack B3, Gemini v3 review (3)).
  if [ "${TEACHER_SOURCES:-0}" = 1 ] && [ -d $R/teacher_$F ]; then RUNS+=($R/teacher_$F); fi
done
for D in $BASE_RUNS; do
  nb=$(ls $D/*/*.jsonl 2>/dev/null | wc -l)
  [ $nb -gt 0 ] || { log "ABORT: base run root $D has no <method>/*.jsonl episodes (v3 needs them)"; exit 2; }
  RUNS+=($D); log "base run root $D: $nb episodes"
done
log "pool build on $(hostname): $W workers; problems ${PROBS[*]}; runs ${RUNS[*]:-none}"

if [ ! -f $OUT/pool.jsonl ]; then
  cd $H
  # --max-model-len defaults to dopt.context.MAX_MODEL_LEN (131072 at cd22e3f), the length the harness worker fits
  # against at RL time; pool_report.json records the value used
  log "max_model_len $($PY -c 'from dopt.context import MAX_MODEL_LEN; print(MAX_MODEL_LEN)')"
  $PY -m dopt_rl.pool build --problems "${PROBS[@]}" ${RUNS[@]:+--runs "${RUNS[@]}"} --tokenizer $TOK --out $OUT \
      --k-calls 2 --answer-cap 1024 --think-budget 8000 --k-recent 3 --workers $W \
      > $OUT/build.log 2>&1
  rc=$?
  [ $rc -eq 0 ] && [ -f $OUT/pool.jsonl ] || { log "build failed rc=$rc ($(tail -5 $OUT/build.log | tr '\n' ' '))"; exit 4; }
fi
log "pool: $(wc -l < $OUT/pool.jsonl) prefixes, $(ls $OUT/episodes | wc -l) compact logs; report $OUT/pool_report.json"
sha1sum $OUT/pool.jsonl | cut -c1-40 > $OUT/pool.sha1

# Drive copy for Orchard (the Orchard login node fetches it into $DOPT_B1_POOL; README "Inputs")
if [ "${RELAY:-1}" = "1" ]; then
  ~/bin/gbk.sh $OUT $DREL keep > $OUT/relay.log 2>&1 || { log "relay failed (see $OUT/relay.log)"; exit 5; }
  log "relayed to gdrive:dopt_backup/$DREL"
fi
log "done"
