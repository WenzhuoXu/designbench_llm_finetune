#!/bin/bash
# install_arm2b.sh: arm 2 with a think stop that reads the records the trainer writes (mode gpg_tlc17). New directories impl_diag1b and diag1_s2;
# impl_diag1 and diag1_s (arm 1, running) stay as they are. Then the stage file 98zz_zm1diag1pinned_9b.sh.
set -euo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; G=$R9/rev29_prep/diag1; ST=$W/dopt_sft/stages; I=$R9/impl_diag1b; S=$R9/diag1_s2; ME=98zz_zm1diag1pinned_9b
[ ! -e $I ] && [ ! -e $S ] && [ ! -e $ST/$ME.sh ] || { echo "installed already"; exit 1; }
once() { [ "$(grep -cF -- "$2" "$1")" = 1 ] || { echo "$1: not once: $2"; exit 1; }; }
(cd $R9/impl_diag1 && md5sum -c --quiet MD5SUMS)
rm -rf $I.tmp $S.tmp; cp -a $R9/impl_diag1 $I.tmp; find $I.tmp -name __pycache__ -prune -exec rm -rf {} +
F=$I.tmp/scripts/diag_stage_9b.sh; once $F 'if r.get("mode") == "gpg_diag1":'
sed -i 's/if r.get("mode") == "gpg_diag1":/if r.get("mode") in ("gpg_tlc17", "gpg_diag1"):/' $F
(cd $I.tmp && awk '{print $2}' MD5SUMS | sed 's/^\*//' | xargs md5sum > MD5SUMS.n && mv MD5SUMS.n MD5SUMS)
mkdir $S.tmp; cp -p $R9/diag1_s/{SPEC.env,START.env,HARNESS_RS1LE.md5,STACK_t1we.md5,run_diag1.sh} $S.tmp/
B=$S.tmp/run_diag1.sh; once $B 'IMPL=$R9/impl_diag1'; once $B 'X=${DIAG1_WALK_X:-$R9/diag1_s}'
sed -i 's#^IMPL=$R9/impl_diag1$#IMPL=$R9/impl_diag1b#; s#^X=${DIAG1_WALK_X:-$R9/diag1_s}$#X=${DIAG1_WALK_X:-$R9/diag1_s2}#; s#^\#   code     impl_diag1 (=#\#   code     impl_diag1b (impl_diag1 with the think stop reading mode gpg_tlc17 =#' $B
grep -q '^IMPL=$R9/impl_diag1b$' $B && grep -q 'diag1_s2}$' $B; bash -n $B; bash -n $F
(cd $S.tmp && md5sum SPEC.env START.env run_diag1.sh HARNESS_RS1LE.md5 STACK_t1we.md5 > MD5_stage.txt)
mv $I.tmp $I; mv $S.tmp $S
diff -r $R9/impl_diag1 $I | grep -v "Only in .*__pycache__\|^Only in .*impl_diag1.*: __pycache__" || true; diff $R9/diag1_s/run_diag1.sh $S/run_diag1.sh || true
# the stop test itself, on records as the trainer writes them
T=$(mktemp -d); sed -n "/<<'PY'/,/^PY$/p" $I/scripts/diag_stage_9b.sh | sed '1d;$d' > $T/t.py
printf '{"mode":"gpg_tlc17","step":1,"think_budget":0.16}\n{"mode":"gpg_tlc17","step":2,"think_budget":0.17}\n' > $T/a; printf '{"mode":"gpg_tlc17","step":1,"think_budget":0.16}\n{"mode":"gpg_tlc17","step":2,"think_budget":0.1}\n' > $T/b
python3 $T/t.py $T/a 0.15 && { echo "stop test fails"; exit 1; } || [ $? -eq 10 ]; python3 $T/t.py $T/b 0.15 && echo "stop test ok"; rm -rf $T
sed 's#^X=$R9/diag1_s$#X=$R9/diag1_s2#; s#checks $R9/diag1_s against#checks $R9/diag1_s2 against#' $G/stage/$ME.sh > $ST/.$ME.tmp; grep -q '^X=$R9/diag1_s2$' $ST/.$ME.tmp; bash -n $ST/.$ME.tmp; chmod 755 $ST/.$ME.tmp; mv $ST/.$ME.tmp $ST/$ME.sh
cp $ST/$ME.sh $G/stage/$ME.installed.sh
(cd $S && md5sum -c --quiet MD5_stage.txt); (cd $I && md5sum -c --quiet MD5SUMS); ls $ST | grep 98zz_z
