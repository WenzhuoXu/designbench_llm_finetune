#!/bin/bash
# install_sgo1L2.sh UPDIR MODE: sgo1L2 = the sgo1L run continued with the value-wait overlap (coordinator 12-23 00:30).
#   MODE impl    builds $R9/impl_sgo1L2 = a copy of impl_sgo1L with dopt_rl/trainer_sgo.py from UPDIR (impl_sgo1/dopt_rl/)
#                and its MD5SUMS. impl_sgo1L is not touched.
#   MODE stage   builds $R9/sgo1L2_s: run_98x_sgo1L2.sh, walk_98x3L2.sh, walk_sgo.py; SPEC.env, START.env from sgo1L_s; md5s.
#   MODE chain   puts 98x3_sgo1L0_9b.sh into the chain's stages directory (after $B/WALK_OK5). It sorts before
#                98x3_sgo1L_9b.sh, which is not touched: the chain runs it at its next start of the stage.
# New files and directories only; every file by temp name + mv; no CR; md5s in $B/MD5_install_sgo1.txt.
set -euo pipefail
U=$(realpath $1); MODE=$2
W=/project/community/wxu2; R9=$W/dopt_b1_9b; S=$W/dopt_sft/stages; B=$R9/sgo1_build
I0=$R9/impl_sgo1L; I=$R9/impl_sgo1L2; X=$R9/sgo1L2_s; X0=$R9/sgo1L_s
f() { local x; x=$(find $U -type f -path "*/$1" | head -1); [ -n "$x" ] || { echo "missing $1" >&2; exit 2; }; echo $x; }
put() { cp "$1" "$2.tmp.$$" && mv "$2.tmp.$$" "$2"; }
if grep -rlI $'\r' $U >/dev/null; then echo "CR in $U" >&2; exit 4; fi
case $MODE in
impl)
  [ ! -e $X ] || { echo "$X exists: impl_sgo1L2 is fixed" >&2; exit 3; }
  (cd $I0 && md5sum -c --quiet MD5SUMS) || { echo "$I0 fails its MD5SUMS" >&2; exit 3; }
  rm -rf $I.tmp; cp -a $I0 $I.tmp; rm -f $I.tmp/MD5SUMS; find $I.tmp -name __pycache__ -prune -exec rm -rf {} +
  put $(f impl_sgo1/dopt_rl/trainer_sgo.py) $I.tmp/dopt_rl/trainer_sgo.py
  (cd $I.tmp && find . -type f ! -name MD5SUMS | sort | xargs md5sum > MD5SUMS)
  rm -rf $I; mv $I.tmp $I
  echo "$(date '+%F %T') impl $(md5sum < $I/MD5SUMS | cut -c1-32) $I ($(wc -l < $I/MD5SUMS) files); changed: $(cd $I && md5sum dopt_rl/trainer_sgo.py | tr '\n' ' ')" | tee -a $B/MD5_install_sgo1.txt ;;
stage)
  [ ! -e $X ] || { echo "$X exists" >&2; exit 3; }
  mkdir -p $X.tmp
  for w in run_98x_sgo1L2.sh walk_98x3L2.sh; do put $(f sgo1_prep/stage_L2/$w) $X.tmp/$w; done
  put $(f sgo1_prep/stage/walk_sgo.py) $X.tmp/walk_sgo.py
  cp $X0/SPEC.env $X0/START.env $X.tmp/
  ( cd $X.tmp && md5sum run_98x_sgo1L2.sh SPEC.env START.env > MD5_stage.txt )
  mv $X.tmp $X
  echo "$(date '+%F %T') stage5 $(md5sum < $X/MD5_stage.txt | cut -c1-32) $X" | tee -a $B/MD5_install_sgo1.txt ;;
chain)
  [ -s $X/MD5_stage.txt ] && [ -s $B/WALK_OK5 ] && [ $B/WALK_OK5 -nt $X/MD5_stage.txt ] || { echo "$X or a newer $B/WALK_OK5 missing" >&2; exit 3; }
  [ ! -e $S/98x3_sgo1L0_9b.sh ] || { echo "$S/98x3_sgo1L0_9b.sh exists" >&2; exit 3; }
  for loc in "${LC_ALL:-}" C en_US.UTF-8 C.UTF-8; do          # the chain lists stages with `ls | sort` in its locale
    first=$(printf '%s\n' $S/98x3_sgo1L_9b.sh $S/98x3_sgo1L0_9b.sh | LC_ALL=$loc sort | head -1)
    [ "$first" = "$S/98x3_sgo1L0_9b.sh" ] || { echo "98x3_sgo1L0_9b.sh would not sort first under LC_ALL=$loc" >&2; exit 3; }
  done
  put $(f sgo1_prep/stage_L2/stage_98x3_sgo1L0_9b.sh) $S/98x3_sgo1L0_9b.sh
  md5sum $S/98x3_sgo1L0_9b.sh $X/MD5_stage.txt $I/MD5SUMS | tee -a $B/MD5_install_sgo1.txt
  LC_ALL=C.UTF-8 ls $S | sed -n '/98x2/,$p'; echo "chain order: $(ls $S/*.sh | sort | sed 's|.*/||' | sed -n '/98x2/,$p' | tr '\n' ' ')" ;;
*) echo "MODE impl | stage | chain" >&2; exit 2 ;;
esac
