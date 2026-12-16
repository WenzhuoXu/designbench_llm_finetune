#!/bin/bash
# imp1 (drc excluded, 12-16 09:40): assemble pool_imp1c (impl_imp1/scripts/make_pool_rs1.py, the same file in impl_imp1c, plain python3, copies only)
# from imp1c_prep/SPEC.env's sources, copy the finished local searches of SEED_CACHE into its lsearch_seed/, then place it
# by mv and append POOL_SHA1 to imp1c_prep/SPEC.env. With OUT given: a trial assembly into OUT (no placement).
#   bash assemble_pool.sh [OUT]
set -euo pipefail
R9=/project/community/wxu2/dopt_b1_9b; I5=$R9/imp1c_prep; IMPL=$R9/impl_imp1; D=$R9/pool_imp1c
source ${SPEC:-$I5/SPEC.env}
OUT=${1:-$R9/pool_imp1c.build}
[ -n "${1:-}" ] || [ ! -e $D ] || { echo "ABORT: $D exists"; exit 1; }
[ -z "${POOL_SHA1:-}" ] || [ -n "${1:-}" ] || { echo "ABORT: SPEC.env already carries POOL_SHA1"; exit 1; }
rm -rf $OUT $OUT.tmp
ARGS=(--out $OUT --copy)
for s in $POOL_SRC; do ARGS+=(--src $s); done
for t in $POOL_TRAIN; do ARGS+=(--train $t); done
for a in $POOL_ASIS; do ARGS+=(--asis $a); done
for e in $POOL_EXPECT; do ARGS+=(--expect $e); done
echo "make_pool_rs1.py ${ARGS[*]}"
python3 $IMPL/scripts/make_pool_rs1.py "${ARGS[@]}"
python3 - $OUT/pool.jsonl <<'PY'
import json, sys
from collections import Counter
c, p = Counter(), Counter()
for l in open(sys.argv[1]):
    e = json.loads(l); c[(e["family_id"], e["phase"], e["source"])] += 1; p[(e["family_id"], e["phase"], e["problem_id"])] += 1
for k in sorted(c): print("cell/source", *k, c[k])
for k in sorted(p): print("cell/problem", *k, p[k])
PY
[ -n "${1:-}" ] && exit 0
# the local searches finished for the pool's starts (dopt_rl.lsearch cache layout; finished .json files only, no locks)
if [ -n "${SEED_CACHE:-}" ] && [ -d "$SEED_CACHE" ]; then
  mkdir -p $OUT/lsearch_seed
  (cd $SEED_CACHE && find . -mindepth 2 -maxdepth 2 -name '*.json' | while read f; do
     python3 -c "import json,sys; json.load(open(sys.argv[1]))" $f 2>/dev/null && mkdir -p $OUT/lsearch_seed/$(dirname $f) && cp $f $OUT/lsearch_seed/$f; done)
  echo "lsearch_seed: $(find $OUT/lsearch_seed -name '*.json' | wc -l) finished searches from $SEED_CACHE"
fi
SHA=$(sha1sum < $OUT/pool.jsonl | cut -c1-40)
mv $OUT $D
printf 'POOL_SHA1=%s\n' $SHA > $I5/.spec_sha1.tmp && cat $I5/SPEC.env $I5/.spec_sha1.tmp > $I5/.SPEC.env.tmp && mv $I5/.SPEC.env.tmp $I5/SPEC.env && rm $I5/.spec_sha1.tmp
echo "placed $D, POOL_SHA1 $SHA"
