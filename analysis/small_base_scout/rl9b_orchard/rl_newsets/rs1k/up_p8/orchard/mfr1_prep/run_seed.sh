#!/bin/bash
# mfr1: merged T3 finish cache (every stored run's fin_cache_t3 incl. cbr1's, read only, copied without overwrite), the
# 7-regime archive warm seed over pkb1 / exr1 / fcr1 / cbr1 (seed_t3_archive.py) and the T2pub anchor starts
# (make_anchor_pool.py) into dopt_b1_9b/mfr1_prep. CPU only (srun --overlap on the chain job).
set -uo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; X=$R9/mfr1_prep; IMPL=${IMPL:-$X/up/impl_mfr1}
HARN=$R9/harness_rs1; KIT3=$R9/pkb1_prep/kit_t3; SITE=$R9/t4d1_prep/site; FPY=$W/dopt/solvers/bin/python_pinned
FC=$X/fin_cache_t3; mkdir -p $FC
for r in $R9/*/fin_cache_t3; do
  [ "$r" = "$FC" ] && continue
  (cd $r && find . -name '*.json' ! -name '*.tmp*' -print0 | while IFS= read -r -d '' f; do
     [ -e "$FC/$f" ] || { mkdir -p "$FC/$(dirname "$f")"; cp "$f" "$FC/$f.cp$$" && mv "$FC/$f.cp$$" "$FC/$f"; }
   done)
done
echo "merged fin cache: $(find $FC -name '*.json' | wc -l) entries from $(ls -d $R9/*/fin_cache_t3 | grep -v mfr1_prep | tr '\n' ' ')"
$W/envs/verl/bin/python $X/make_anchor_pool.py $R9/pool_exr1/pool.jsonl $R9/lab27/step5/data/T2pub_v1_heldout_lab.jsonl \
  $X/anchor_t2pub || { echo "anchor pool failed"; exit 3; }
(cd / && md5sum ${X#/}/anchor_t2pub/pool.jsonl > $X/ANCHOR.md5.tmp && mv $X/ANCHOR.md5.tmp $X/ANCHOR.md5)
source $W/dopt/solvers/env.sh; [ -f $W/dopt/solvers/env_pinned.sh ] && source $W/dopt/solvers/env_pinned.sh
export PYTHONNOUSERSITE=1 PYTHONPATH=$HARN:$IMPL DOPT_PKB1_T3_KIT=$KIT3 DOPT_T4D1_FIN_PYTHON=$FPY DOPT_T4D1_FIN_SITE=$SITE \
  DOPT_PKB1_T3_FIN_CACHE=$FC OMP_NUM_THREADS=1
$FPY $X/seed_t3_archive.py --runs $R9/pkb1 $R9/exr1 $R9/fcr1 $R9/cbr1 --pool $R9/pool_pkb1/pool.jsonl \
  --heldout $R9/rs1_prep/heldout/T3.jsonl --out $X/arch_seed --workers ${WORKERS:-24}
rc=$?
[ $rc = 0 ] && [ -s $X/arch_seed/arch_seed.jsonl ] && (cd / && md5sum ${X#/}/arch_seed/arch_seed.jsonl > $X/ARCH_SEED.md5.tmp && mv $X/ARCH_SEED.md5.tmp $X/ARCH_SEED.md5)
echo "seed rc=$rc"; exit $rc
