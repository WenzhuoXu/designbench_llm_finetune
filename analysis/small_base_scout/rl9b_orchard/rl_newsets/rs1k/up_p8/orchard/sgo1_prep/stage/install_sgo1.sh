#!/bin/bash
# install_sgo1.sh UPDIR MODE: path stage 13, sgo1 (coordinator 12-22; STAGE13_GEMINI_v2.md with the coordinator gate).
#   MODE impl    builds $R9/impl_sgo1 = a copy of impl_mfr1 with the sgo1 overlay (dopt_rl/{trainer_sgo, losses_sgo,
#                pool_sgo, teacher_worker, sgo_value, sgo_forecast, agent_loop, harness_worker}.py, configs/{b1_9b_sgo1,
#                agent_loops_9b_pkb1}.yaml, scripts/{sgo_stage_9b.sh, phase_times_sgo.py}) and its MD5SUMS. Refused when
#                $R9/sgo1_s exists (the stage directory names impl_sgo1 through its md5s).
#   MODE stage   builds $R9/sgo1_s (run_98x_sgo1.sh, eval_sgo1.sh, readouts_sgo1.sh, walk files, SPEC.env from the pool,
#                the anchors and the token ids, START.env = merged_fcr1g17, REFS_sgo1.env = cbd1's references) and its
#                md5 files; nothing in the chain.
#   MODE chain   puts 98x_sgo1_9b.sh and 98y_evalsgo1_9b.sh into the chain's stages directory (after the walk passed).
# New files and directories only; every file by temp name + mv; no CR; md5s in $B/MD5_install_sgo1.txt.
set -euo pipefail
U=$(realpath $1); MODE=$2
W=/project/community/wxu2; R9=$W/dopt_b1_9b; S=$W/dopt_sft/stages; B=$R9/sgo1_build
I=$R9/impl_sgo1; X=$R9/sgo1_s; POOL=$R9/pool_sgo1
f() { local x; x=$(find $U -type f -path "*/$1" | head -1); [ -n "$x" ] || { echo "missing $1" >&2; exit 2; }; echo $x; }
put() { cp "$1" "$2.tmp.$$" && mv "$2.tmp.$$" "$2"; }
if grep -rlI $'\r' $U >/dev/null; then echo "CR in $U" >&2; exit 4; fi
case $MODE in
impl)
  [ ! -e $X ] || { echo "$X exists: impl_sgo1 is fixed" >&2; exit 3; }
  rm -rf $I.tmp; cp -a $R9/impl_mfr1 $I.tmp; rm -f $I.tmp/MD5SUMS; find $I.tmp -name __pycache__ -prune -exec rm -rf {} +
  for m in trainer_sgo losses_sgo pool_sgo teacher_worker sgo_value sgo_forecast agent_loop harness_worker; do
    put $(f impl_sgo1/dopt_rl/$m.py) $I.tmp/dopt_rl/$m.py
  done
  put $(f impl_sgo1/configs/b1_9b_sgo1.yaml) $I.tmp/configs/b1_9b_sgo1.yaml
  put $(f impl_sgo1/configs/agent_loops_9b_pkb1.yaml) $I.tmp/configs/agent_loops_9b_pkb1.yaml
  put $(f impl_sgo1/scripts/sgo_stage_9b.sh) $I.tmp/scripts/sgo_stage_9b.sh
  put $(f impl_sgo1/scripts/phase_times_sgo.py) $I.tmp/scripts/phase_times_sgo.py
  (cd $I.tmp && find . -type f ! -name MD5SUMS | sort | xargs md5sum > MD5SUMS)
  rm -rf $I; mv $I.tmp $I
  echo "$(date '+%F %T') impl $(md5sum < $I/MD5SUMS | cut -c1-32) $I ($(wc -l < $I/MD5SUMS) files)" | tee -a $B/MD5_install_sgo1.txt ;;
stage)
  [ ! -e $X ] || { echo "$X exists" >&2; exit 3; }
  for d in $R9/sgo1 $R9/sgo1_eval; do [ ! -e $d ] || { echo "$d exists" >&2; exit 3; }; done
  [ -s $POOL/pool.jsonl ] && [ -s $POOL/pool_report.json ] || { echo "$POOL/pool.jsonl missing" >&2; exit 3; }
  [ -s $B/token_ids.env ] || { echo "$B/token_ids.env missing (walk step tok_align)" >&2; exit 3; }
  mkdir -p $X.tmp
  put $(f sgo1_prep/stage/run_98x_sgo1.sh) $X.tmp/run_98x_sgo1.sh
  put $(f sgo1_prep/stage/eval_sgo1.sh) $X.tmp/eval_sgo1.sh
  put $(f sgo1_prep/stage/readouts_sgo1.sh) $X.tmp/readouts_sgo1.sh
  for w in walk_98x.sh walk_sgo.py tok_align_sgo.py; do put $(f sgo1_prep/stage/$w) $X.tmp/$w; done
  put $R9/cbd1_s5e/REFS_cbd1.env $X.tmp/REFS_sgo1.env
  grep -v '^START_REASON=' $R9/cbd1_s5e/START.env > $X.tmp/START.env
  echo 'START_REASON="coordinator 12-22 (STAGE13_GEMINI_v2.md: sgo1 starts from merged_fcr1g17 = pi_ref)"' >> $X.tmp/START.env
  { echo "# sgo1 spec (install_sgo1.sh stage, $(date '+%F %T')), read by run_98x_sgo1.sh"
    echo 'FAMILIES="T1pub T3 T4 T2pub"'
    echo "POOL_SHA1=$(sha1sum < $POOL/pool.jsonl | cut -c1-40)"
    echo "T2A_SHA1=$(sha1sum < $R9/mfr1_prep/anchor_t2pub/pool.jsonl | cut -c1-40)"
    echo "T3A_SHA1=$(sha1sum < $R9/pool_pkb1/pool.jsonl | cut -c1-40)"
    echo "TEACHER_SNAP=$R9/cbd1_s1/hf/models--Qwen--Qwen3.8-27B/snapshots/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"
    echo "SEED_CACHE=$POOL/cache"
    cat $B/token_ids.env; } > $X.tmp/SPEC.env
  ( cd $X.tmp && md5sum run_98x_sgo1.sh SPEC.env START.env > MD5_stage.txt && md5sum eval_sgo1.sh readouts_sgo1.sh REFS_sgo1.env > MD5SUMS_evalsgo1 )
  mv $X.tmp $X
  echo "$(date '+%F %T') stage $(cat $X/MD5_stage.txt $X/MD5SUMS_evalsgo1 | md5sum | cut -c1-32) $X" | tee -a $B/MD5_install_sgo1.txt ;;
chain)
  [ -s $X/MD5_stage.txt ] && [ -s $B/WALK_OK ] || { echo "$X or $B/WALK_OK missing" >&2; exit 3; }
  for s in 98x_sgo1_9b.sh 98y_evalsgo1_9b.sh; do [ ! -e $S/$s ] || { echo "$S/$s exists" >&2; exit 3; }; done
  put $(f sgo1_prep/stage/stage_98x_sgo1_9b.sh) $S/98x_sgo1_9b.sh
  put $(f sgo1_prep/stage/98y_evalsgo1_9b.sh) $S/98y_evalsgo1_9b.sh
  md5sum $S/98x_sgo1_9b.sh $S/98y_evalsgo1_9b.sh $X/MD5_stage.txt $X/MD5SUMS_evalsgo1 $I/MD5SUMS | tee -a $B/MD5_install_sgo1.txt
  LC_ALL=C.UTF-8 ls $S | sed -n '/98w/,$p' ;;
s2)
  # 12-22 19:10: 98x_sgo1_9b aborted at its first check (its entry read X=$R9/sgo1e, a name substitution of the generated
  # entry) and 98y_evalsgo1_9b then ended on the missing sgo1/DONE; both are done in the chain. sgo1_s2 = sgo1_s's SPEC.env,
  # START.env and walk files with the body whose ME is 98x2_sgo1_9b; entries 98x2_sgo1_9b.sh (X = sgo1_s2) and
  # 98y2_evalsgo1_9b.sh (eval files stay in sgo1_s). sgo1_s and the done stages are not touched.
  X2=$R9/sgo1_s2
  [ ! -e $X2 ] && [ ! -e $R9/sgo1 ] || { echo "$X2 or $R9/sgo1 exists" >&2; exit 3; }
  for s in 98x2_sgo1_9b.sh 98y2_evalsgo1_9b.sh; do [ ! -e $S/$s ] || { echo "$S/$s exists" >&2; exit 3; }; done
  mkdir -p $X2.tmp
  put $(f sgo1_prep/stage/run_98x_sgo1.sh) $X2.tmp/run_98x_sgo1.sh
  for w in walk_98x.sh walk_sgo.py tok_align_sgo.py; do put $(f sgo1_prep/stage/$w) $X2.tmp/$w; done
  cp $X/SPEC.env $X/START.env $X2.tmp/
  ( cd $X2.tmp && md5sum run_98x_sgo1.sh SPEC.env START.env > MD5_stage.txt )
  mv $X2.tmp $X2
  echo "$(date '+%F %T') stage2 $(md5sum < $X2/MD5_stage.txt | cut -c1-32) $X2" | tee -a $B/MD5_install_sgo1.txt ;;
s2chain)
  X2=$R9/sgo1_s2
  [ -s $B/WALK_OK2 ] && [ $B/WALK_OK2 -nt $X2/MD5_stage.txt ] || { echo "walk of $X2 missing ($B/WALK_OK2)" >&2; exit 3; }
  for s in 98x2_sgo1_9b.sh 98y2_evalsgo1_9b.sh; do [ ! -e $S/$s ] || { echo "$S/$s exists" >&2; exit 3; }; done
  [ ! -e $R9/sgo1_eval/ABORTED ] || mv $R9/sgo1_eval/ABORTED $R9/sgo1_eval/ABORTED_98y_evalsgo1_9b_entry.txt
  put $(f sgo1_prep/stage/stage_98x_sgo1_9b.sh) $S/98x2_sgo1_9b.sh
  put $(f sgo1_prep/stage/98y_evalsgo1_9b.sh) $S/98y2_evalsgo1_9b.sh
  md5sum $S/98x2_sgo1_9b.sh $S/98y2_evalsgo1_9b.sh $X2/MD5_stage.txt | tee -a $B/MD5_install_sgo1.txt
  LC_ALL=C.UTF-8 ls $S | sed -n '/98wf/,$p' ;;
*) echo "MODE impl | stage | chain | s2 | s2chain" >&2; exit 2 ;;
esac
