#!/bin/bash
# t4d1 install on Orchard (login node; copies, md5s, one wheel, one pool pass of about 40 s single process; no model).
# NOT RUN until the coordinator orders it. Upload this directory's parent (rl_newsets/: impl_t4d1/, t4d1/) to
# $R9/t4d1_prep/up and the finisher kit (the stdeval session's files, unchanged, with KIT.md5) to $R9/t4d1_prep/kit,
# then:  bash $R9/t4d1_prep/up/t4d1/install_t4d1.sh [stages]
# Without the word `stages` everything but the chain stages is installed. Creates only new names: $R9/impl_t4d1,
# $R9/pool_t4d1, t4d1_prep/{site, SPEC.env, *.sh, *.py, MD5SUMS_stage} and, with `stages`, last, the chain stages
# dopt_sft/stages/89_t4d1_9b.sh and 90_evalt4d1_9b.sh (temp name + mv). Nothing a running stage reads is written:
# impl_rs1, harness_rs1, rs1_prep, lab27/r5work/pool are only read.
# Exit codes: 0 installed; 2 an input is missing or fails its md5; 4 pool assembly failed; 6 quadprog / finisher import.
set -euo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; P=$R9/t4d1_prep; U=$P/up; DS=$W/dopt_sft/stages
IMPL=$R9/impl_t4d1; HARN=$R9/harness_rs1; POOL=$R9/pool_t4d1; KIT=$P/kit; SITE=$P/site
cd $U
find . -type f \( -name '*.sh' -o -name '*.py' -o -name '*.yaml' -o -name '*.json' -o -name '*.env' -o -name MD5SUMS \) -exec sed -i 's/\r$//' {} +
source $U/t4d1/SPEC.env
(cd $U/impl_t4d1 && md5sum -c --quiet MD5SUMS) || { echo "ABORT: uploaded impl_t4d1 fails its MD5SUMS"; exit 2; }
(cd $KIT && md5sum -c --quiet KIT.md5) || { echo "ABORT: $KIT fails KIT.md5"; exit 2; }
(cd $HARN && md5sum -c --quiet $R9/rs1_prep/HARNESS_RS1.md5) || { echo "ABORT: $HARN fails rs1_prep/HARNESS_RS1.md5"; exit 2; }
# files that must equal rs1's (everything the stage did not change)
for f in dopt_rl/__init__.py dopt_rl/losses.py dopt_rl/pairs.py dopt_rl/ref_adapter.py dopt_rl/reward.py \
         scripts/b1_stage_9b.sh scripts/ckpt_backup_loop.sh scripts/host_solver_check.sh scripts/phase_times.py scripts/progress_rule.py; do
  cmp -s $U/impl_t4d1/$f $R9/impl_rs1/$f || { echo "ABORT: $f differs from impl_rs1's"; exit 2; }
done
for f in 89_t4d1_9b.sh 90_evalt4d1_9b.sh eval_t4d1.sh score_t4d1.sh write_start_t4d1.sh merge_start_t4d1.sh; do bash -n $U/t4d1/$f; done
[ "$(md5sum < $HELDOUT_T4 | cut -c1-8)" = "$HELDOUT_T4_MD5" ] && [ "$(ls $CS3_T4/*.jsonl | wc -l)" -eq 30 ] \
  || { echo "ABORT: held-out file md5 or cs3's 30 stored episodes"; exit 2; }
# 1. code
if [ ! -e $IMPL ]; then
  rm -rf $IMPL.tmp && cp -a $U/impl_t4d1 $IMPL.tmp && chmod +x $IMPL.tmp/scripts/*.sh && mv $IMPL.tmp $IMPL
elif ! diff -rq $U/impl_t4d1 $IMPL > /dev/null; then
  [ ! -e $R9/t4d1 ] || { echo "ABORT: $IMPL differs from the upload and $R9/t4d1 exists (the stage has started)"; exit 2; }
  rm -rf $IMPL.tmp && cp -a $U/impl_t4d1 $IMPL.tmp && chmod +x $IMPL.tmp/scripts/*.sh \
    && mv $IMPL $IMPL.replaced_$(date +%m%d_%H%M%S) && mv $IMPL.tmp $IMPL
fi
# 2. quadprog for the bundle python (fin_t4's QP step), in a directory only the finisher processes put on their path
source $W/dopt/solvers/env.sh; [ -f $W/dopt/solvers/env_pinned.sh ] && source $W/dopt/solvers/env_pinned.sh
FPY=${DOPT_PYTHON:-$DOPT_PY}
# The bundle python cannot open a connection to PyPI from the login node ([Errno 16]); the wheel is downloaded first with
# another python's pip (download only, nothing installed there):
#   $W/envs/verl/bin/python -m pip download --no-deps --only-binary :all: --python-version 3.11 --implementation cp \
#     --abi cp311 --platform manylinux_2_28_x86_64 --platform manylinux_2_17_x86_64 --platform manylinux2014_x86_64 \
#     -d $P/wheel quadprog
# and installed here from that directory.
QSRC=""; ls $P/wheel/quadprog-*.whl > /dev/null 2>&1 && QSRC="--no-index --find-links $P/wheel"
if ! PYTHONNOUSERSITE=1 PYTHONPATH=$SITE $FPY -c "import quadprog" 2>/dev/null; then
  rm -rf $SITE.tmp && $FPY -m pip install --no-deps --only-binary :all: $QSRC --target $SITE.tmp quadprog > $P/quadprog_install.log 2>&1 \
    && rm -rf $SITE && mv $SITE.tmp $SITE || { echo "ABORT: quadprog wheel install failed: $(tail -2 $P/quadprog_install.log | tr '\n' ' ')"; exit 6; }
fi
PYTHONNOUSERSITE=1 PYTHONPATH=$SITE:$KIT:$HARN:$IMPL $FPY -c "
import numpy, quadprog, fin_t4d1, dopt_rl.t4val, dopt_rl.fin_worker
print('finisher imports: numpy', numpy.__version__, 'quadprog', getattr(quadprog, '__version__', '?'))" \
  || { echo "ABORT: the finisher does not import under $FPY"; exit 6; }
# 3. pool (T4 v4.2 train boards, draw classes; the class key is the kit scorer's)
if [ ! -e $POOL ]; then
  DOPT_T4D1_KIT=$KIT PYTHONNOUSERSITE=1 PYTHONPATH=$HARN:$IMPL OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    $FPY $IMPL/scripts/make_pool_t4d1.py --src $POOL_SRC --train $POOL_TRAIN --drop $POOL_DROP --out $POOL \
    > $P/make_pool.log 2> $P/make_pool.err || { echo "ABORT: pool assembly failed: $(tail -2 $P/make_pool.err)"; exit 4; }
fi
PSHA=$(sha1sum < $POOL/pool.jsonl | cut -c1-40)
[ "$PSHA" = "$(cat $POOL/pool.sha1)" ] || { echo "ABORT: $POOL/pool.sha1 does not match pool.jsonl"; exit 4; }
# 4. stage files and SPEC.env (+ the pool's sha1)
for f in eval_t4d1.sh score_t4d1.sh write_start_t4d1.sh merge_start_t4d1.sh start_rule_t4d1.py; do cp $U/t4d1/$f $P/.$f.tmp && mv $P/.$f.tmp $P/$f; done
{ grep -v '^POOL_SHA1=' $U/t4d1/SPEC.env; echo "POOL_SHA1=$PSHA"; } > $P/.SPEC.env.tmp && mv $P/.SPEC.env.tmp $P/SPEC.env
(cd $P && md5sum eval_t4d1.sh score_t4d1.sh write_start_t4d1.sh merge_start_t4d1.sh start_rule_t4d1.py SPEC.env kit/KIT.md5) > $P/.MD5SUMS_stage.tmp && mv $P/.MD5SUMS_stage.tmp $P/MD5SUMS_stage
echo "installed $(date '+%F %T'): impl $(md5sum < $IMPL/MD5SUMS | cut -c1-8); kit $(md5sum < $KIT/KIT.md5 | cut -c1-8); pool $(wc -l < $POOL/pool.jsonl) prefixes sha1 ${PSHA:0:12}"
python3 -c "import json; r=json.load(open('$POOL/pool_report.json')); print(json.dumps({k: r[k] for k in ('by_class','boards_by_class','base_states','r_rep','share_post','dropped')}))"
# 5. the chain stages, last, only on the order
if [ "${1:-}" = stages ]; then
  for s in 89_t4d1_9b.sh 90_evalt4d1_9b.sh; do
    if [ ! -e $DS/$s ] || { [ ! -e $R9/t4d1 ] && ! cmp -s $U/t4d1/$s $DS/$s; }; then
      cp $U/t4d1/$s $DS/.$s.tmp && chmod +x $DS/.$s.tmp && mv $DS/.$s.tmp $DS/$s
    fi
    cmp -s $U/t4d1/$s $DS/$s || { echo "ABORT: installed $s differs from the upload"; exit 2; }
    echo "stage $DS/$s md5 $(md5sum < $DS/$s | cut -c1-8)"
  done
else
  echo "chain stages NOT installed (run again with the word: stages)"
fi
