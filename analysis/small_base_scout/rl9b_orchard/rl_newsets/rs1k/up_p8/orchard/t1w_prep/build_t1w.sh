#!/bin/bash
# T1pub solver stacks with the transient waveform kept per thread (coordinator order 12-29 00:45, part 1). New directories only.
#   (i)  lab27/t1w/stack    <- lab27/t1c/stack   (the held-out interface)
#   (ii) lab27/t1opw/stack  <- lab27/t1op/stack  (the t1op interface; its harness stays harness_t1op)
# Changed text: sor.py's module dictionary _LAST -> threading.local(); the stack's own path in sor.py, agfeas_eval.py, ngspice.sh.
set -euo pipefail
R9=/project/community/wxu2/dopt_b1_9b; P=$R9/t1w_prep
for pair in "t1c t1w" "t1op t1opw"; do
  set -- $pair; S=$R9/lab27/$1/stack; D=$R9/lab27/$2
  [ ! -e $D ] || { echo "exists: $D"; exit 3; }
  mkdir -p $D.tmp/stack
  tar -C $S --exclude=__pycache__ --exclude='*.orig' --exclude=heldout.jsonl -cf - . | tar -C $D.tmp/stack -xf -
  python3 $P/patch_t1w.py $D.tmp/stack $S $D/stack
  mv $D.tmp $D
  (cd $D && find stack -type f | LC_ALL=C sort | xargs md5sum) > $P/STACK_$2.md5.tmp && mv $P/STACK_$2.md5.tmp $P/STACK_$2.md5
  echo "== $D: $(wc -l < $P/STACK_$2.md5) files; differences from $S:"
  diff -r --exclude=__pycache__ --exclude='*.orig' --exclude=heldout.jsonl $S $D/stack || true
done
