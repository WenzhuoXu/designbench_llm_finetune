#!/bin/bash
# install_stage.sh prep | arm1 | arm2: diag1_s (SPEC, START, body, md5 lists), then the arm's stage file into the chain's stages/
set -euo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; G=$R9/rev29_prep/diag1; S=$R9/diag1_s; ST=$W/dopt_sft/stages
put() { ! grep -q $'\r' "$1" || { echo "$1 holds CR"; exit 1; }; cp "$1" "$2.tmp$$"; chmod ${3:-644} "$2.tmp$$"; mv "$2.tmp$$" "$2"; }
case $1 in
prep)
  [ ! -e $S/MD5_stage.txt ] || { echo "$S is installed"; exit 1; }
  mkdir -p $S
  put $G/diag1_s/SPEC.env $S/SPEC.env; put $G/diag1_s/START.env $S/START.env; put $G/diag1_s/run_diag1.sh $S/run_diag1.sh 755
  put $G/prep/HARNESS_RS1LE.md5 $S/HARNESS_RS1LE.md5; put $G/prep/STACK_t1we.md5 $S/STACK_t1we.md5
  (cd $S && md5sum SPEC.env START.env run_diag1.sh HARNESS_RS1LE.md5 STACK_t1we.md5 > MD5_stage.txt); ls -la $S ;;
arm1) put $G/stage/98zz_zk1diag1unpin_9b.sh $ST/98zz_zk1diag1unpin_9b.sh 755; ls $ST | tail -5 ;;
arm2) put $G/stage/98zz_zm1diag1pinned_9b.sh $ST/98zz_zm1diag1pinned_9b.sh 755; ls $ST | tail -5 ;;
esac
