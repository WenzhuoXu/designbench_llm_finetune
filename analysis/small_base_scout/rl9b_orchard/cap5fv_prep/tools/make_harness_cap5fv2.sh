#!/bin/bash
# cap5fv2 (stage 68/69, coordinator 12-11 late morning; copy of make_harness_cap5fv.sh with new names): the two harness copies
# that carry the cap5fv2 T4 hand-off sentence (raw-incumbent fallback) switch, and their md5 lists, on record. make_harness_cap5fv.sh:
# cap5fv (stage 66/67, coordinator 12-11 install order item 1): the two harness copies that carry the T4 hand-off sentence
# switch, and their md5 lists, on record.
#   $R9/harness_cap5fv2                          = $R9/harness (dopt 55159df)                    -> stage 68 (DOPT_B1_9B_HARNESS)
#   $R9/rl9beval_orch/drc/repo_meas_cap5fv2      = $R9/rl9beval_orch/drc/repo_meas (55159df)     -> stage 69 (measure H)
# each with dopt/context.py and dopt/cli.py replaced by $P/harness_patch2/dopt/{context,cli}.py, no __pycache__, a COMMIT line,
# and HARNESS_CAP5FV2.md5 = md5 of every file in the copy except the list itself and byte code. The list is written to a temp
# file OUTSIDE the copy and moved in, so it never names itself or a temp file. The sources are only read.
# A copy that exists is not rebuilt: its two patched files must equal harness_patch and every other file must equal the
# source (diff -rq); then only its md5 list is rewritten.
set -uo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; P=$R9/cap5fv_prep; HP=$P/harness_patch2/dopt
CTX_55=cb17d5d48626; CLI_55=ccab0f602537                                  # md5/12 of 55159df's dopt/context.py, dopt/cli.py
[ -s $HP/context.py ] && [ -s $HP/cli.py ] || { echo "ABORT: $HP lacks context.py / cli.py"; exit 4; }
mklist() {   # $1 = copy; md5 list via a temp file outside it
  local D=$1 T
  T=$(mktemp /tmp/harness_cap5fv2_md5.XXXXXX) || return 1
  (cd $D && find . -type f ! -name HARNESS_CAP5FV2.md5 ! -path '*/__pycache__/*' ! -name '*.pyc' | sort | xargs md5sum) > $T \
    && mv $T $D/HARNESS_CAP5FV2.md5 && chmod 644 $D/HARNESS_CAP5FV2.md5 || { rm -f $T; return 1; }
}
for pair in "$R9/harness $R9/harness_cap5fv2" "$R9/rl9beval_orch/drc/repo_meas $R9/rl9beval_orch/drc/repo_meas_cap5fv2"; do
  set -- $pair; SRC=$1; D=$2
  [ "$(md5sum < $SRC/dopt/context.py | cut -c1-12)" = $CTX_55 ] && [ "$(md5sum < $SRC/dopt/cli.py | cut -c1-12)" = $CLI_55 ] \
    || { echo "ABORT: $SRC dopt/context.py / dopt/cli.py are not 55159df's"; exit 4; }
  if [ ! -e $D ]; then
    T=$D.tmp.$$
    cp -a $SRC $T && find $T -name __pycache__ -type d -prune -exec rm -rf {} + \
      && cp $HP/context.py $T/dopt/context.py && cp $HP/cli.py $T/dopt/cli.py \
      && echo "55159df + cap5fv2 T4 hand-off sentence switch (dopt/context.py, dopt/cli.py from dopt_b1_9b/cap5fv_prep/harness_patch2; copy of $SRC)" > $T/COMMIT \
      && mv $T $D || { echo "ABORT: copy to $D failed"; rm -rf $T; exit 4; }
    echo "$D: created from $SRC"
  fi
  cmp -s $HP/context.py $D/dopt/context.py && cmp -s $HP/cli.py $D/dopt/cli.py \
    || { echo "ABORT: $D dopt/context.py / dopt/cli.py differ from $HP"; exit 4; }
  DIFF=$(diff -rq -x __pycache__ -x '*.pyc' -x COMMIT -x HARNESS_CAP5FV2.md5 $SRC $D | grep -v -e '/dopt/context.py ' -e '/dopt/cli.py ')
  [ -z "$DIFF" ] || { echo "ABORT: $D differs from $SRC beyond the two patched files: $DIFF"; exit 4; }
  mklist $D || { echo "ABORT: md5 list of $D failed"; exit 4; }
  (cd $D && md5sum -c --quiet HARNESS_CAP5FV2.md5) || { echo "ABORT: $D fails its new HARNESS_CAP5FV2.md5"; exit 4; }
  echo "$D: HARNESS_CAP5FV2.md5 $(wc -l < $D/HARNESS_CAP5FV2.md5) files, md5 $(md5sum < $D/HARNESS_CAP5FV2.md5 | cut -d' ' -f1), check ok; tmp entries $(grep -c '\.tmp' $D/HARNESS_CAP5FV2.md5)"
done
