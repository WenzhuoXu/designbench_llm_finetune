#!/bin/bash
# install_sgo1b.sh UPDIR MODE: sgo1 continued as sgo1b (coordinator 12-22 20:35).
#   MODE impl    builds $R9/impl_sgo1b = a copy of impl_sgo1 with dopt_rl/{harness_worker, trainer_sgo}.py from UPDIR
#                (impl_sgo1/dopt_rl/) and its MD5SUMS. impl_sgo1 is not touched.
#   MODE stage   builds $R9/sgo1b_s: run_98x_sgo1b.sh, seed_sgo1b.py, eval_sgo1b.sh, readouts_sgo1b.sh, walk_98x3.sh,
#                walk_sgo.py; SPEC.env, START.env from sgo1_s2 and REFS_sgo1.env from sgo1_s (unchanged); md5 files.
#   MODE chain   puts 98x3_sgo1b_9b.sh and 98y3_evalsgo1b_9b.sh into the chain's stages directory (after $B/WALK_OK3).
# New files and directories only; every file by temp name + mv; no CR; md5s in $B/MD5_install_sgo1.txt.
set -euo pipefail
U=$(realpath $1); MODE=$2
W=/project/community/wxu2; R9=$W/dopt_b1_9b; S=$W/dopt_sft/stages; B=$R9/sgo1_build
I0=$R9/impl_sgo1; I=$R9/impl_sgo1b; X=$R9/sgo1b_s
f() { local x; x=$(find $U -type f -path "*/$1" | head -1); [ -n "$x" ] || { echo "missing $1" >&2; exit 2; }; echo $x; }
put() { cp "$1" "$2.tmp.$$" && mv "$2.tmp.$$" "$2"; }
if grep -rlI $'\r' $U >/dev/null; then echo "CR in $U" >&2; exit 4; fi
case $MODE in
impl)
  [ ! -e $X ] || { echo "$X exists: impl_sgo1b is fixed" >&2; exit 3; }
  (cd $I0 && md5sum -c --quiet MD5SUMS) || { echo "$I0 fails its MD5SUMS" >&2; exit 3; }
  rm -rf $I.tmp; cp -a $I0 $I.tmp; rm -f $I.tmp/MD5SUMS; find $I.tmp -name __pycache__ -prune -exec rm -rf {} +
  for m in harness_worker trainer_sgo; do put $(f impl_sgo1/dopt_rl/$m.py) $I.tmp/dopt_rl/$m.py; done
  (cd $I.tmp && find . -type f ! -name MD5SUMS | sort | xargs md5sum > MD5SUMS)
  rm -rf $I; mv $I.tmp $I
  echo "$(date '+%F %T') impl $(md5sum < $I/MD5SUMS | cut -c1-32) $I ($(wc -l < $I/MD5SUMS) files); changed: $(cd $I && md5sum dopt_rl/harness_worker.py dopt_rl/trainer_sgo.py | tr '\n' ' ')" | tee -a $B/MD5_install_sgo1.txt ;;
stage)
  [ ! -e $X ] || { echo "$X exists" >&2; exit 3; }
  for d in $R9/sgo1b $R9/sgo1b_eval; do [ ! -e $d ] || { echo "$d exists" >&2; exit 3; }; done
  mkdir -p $X.tmp
  for w in run_98x_sgo1b.sh seed_sgo1b.py eval_sgo1b.sh readouts_sgo1b.sh walk_98x3.sh; do put $(f sgo1_prep/stage_b/$w) $X.tmp/$w; done
  put $(f sgo1_prep/stage/walk_sgo.py) $X.tmp/walk_sgo.py
  cp $R9/sgo1_s2/SPEC.env $R9/sgo1_s2/START.env $R9/sgo1_s/REFS_sgo1.env $X.tmp/
  ( cd $X.tmp && md5sum run_98x_sgo1b.sh seed_sgo1b.py SPEC.env START.env > MD5_stage.txt \
      && md5sum eval_sgo1b.sh readouts_sgo1b.sh REFS_sgo1.env > MD5SUMS_evalsgo1 )
  mv $X.tmp $X
  echo "$(date '+%F %T') stage3 $(cat $X/MD5_stage.txt $X/MD5SUMS_evalsgo1 | md5sum | cut -c1-32) $X" | tee -a $B/MD5_install_sgo1.txt ;;
chain)
  [ -s $X/MD5_stage.txt ] && [ -s $B/WALK_OK3 ] && [ $B/WALK_OK3 -nt $X/MD5_stage.txt ] || { echo "$X or a newer $B/WALK_OK3 missing" >&2; exit 3; }
  for s in 98x3_sgo1b_9b.sh 98y3_evalsgo1b_9b.sh; do [ ! -e $S/$s ] || { echo "$S/$s exists" >&2; exit 3; }; done
  put $(f sgo1_prep/stage_b/stage_98x3_sgo1b_9b.sh) $S/98x3_sgo1b_9b.sh
  put $(f sgo1_prep/stage_b/98y3_evalsgo1b_9b.sh) $S/98y3_evalsgo1b_9b.sh
  md5sum $S/98x3_sgo1b_9b.sh $S/98y3_evalsgo1b_9b.sh $X/MD5_stage.txt $X/MD5SUMS_evalsgo1 $I/MD5SUMS | tee -a $B/MD5_install_sgo1.txt
  LC_ALL=C.UTF-8 ls $S | sed -n '/98wf/,$p' ;;
*) echo "MODE impl | stage | chain" >&2; exit 2 ;;
esac
