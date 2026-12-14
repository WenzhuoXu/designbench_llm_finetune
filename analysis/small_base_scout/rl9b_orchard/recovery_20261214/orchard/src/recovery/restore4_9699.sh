#!/bin/bash
# Recovery 12-14: everything stages 96-99 read (t4d1c from global_step_17, rs1k), rebuilt from git copies, Drive and the
# pieces restore2/restore3 put back. New names only; no stage file is installed here (install_9699.sh does that, last).
# Run on the chain node: srun --overlap --jobid <chain job> -n1 -c8 bash restore4_9699.sh
set -uo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; HS=$HOME/dopt_stack; SRC=$HS/src; N=$SRC/rl_newsets; K=$SRC/rs1k
RL=$HS/RECOVERY_LOG.txt; D=gdrive:dopt_backup
log() { echo "=== $(date '+%F %T') [restore4] $*" | tee -a $RL; }
die() { log "ABORT: $*"; exit 2; }
T1C=$R9/lab27/t1c; P=$R9/rs1_prep; P4=$R9/t4d1_prep; HARN=$R9/harness_rs1; S5=$R9/lab27/step5; S6=$R9/lab27/step6
put() { cp "$1" "$2.tmp" && mv "$2.tmp" "$2"; }
log "start on $(hostname -s)"
find $N $K $SRC/kit_src $SRC/lab27_step6 -type f \( -name '*.sh' -o -name '*.py' -o -name '*.yaml' -o -name '*.json' -o -name '*.env' -o -name '*.template' -o -name 'MD5SUMS*' \) -exec sed -i 's/\r$//' {} +
[ -e $W/dopt/solvers/.unpacked ] && [ -s $T1C/stack/agfeas/obj/sor.py ] && [ -s $R9/merged_run3/MERGE.json ] || die "solvers, T1pub stack or merged_run3 missing"
mkdir -p $P $P4

# 1. harness_rs1 = a copy of lab27/t1c/harness_t1c (install_rs1.sh step 2)
if [ ! -e $HARN ]; then
  [ "$(cat $T1C/harness_t1c/COMMIT)" = 55159df ] || die "harness_t1c is not 55159df"
  rm -rf $HARN.tmp && cp -a $T1C/harness_t1c $HARN.tmp && find $HARN.tmp -name __pycache__ -type d -prune -exec rm -rf {} + && mv $HARN.tmp $HARN
fi
(cd $HARN && find dopt -type f -name '*.py' | sort | xargs md5sum) > $P/.HARNESS_RS1.md5.tmp && mv $P/.HARNESS_RS1.md5.tmp $P/HARNESS_RS1.md5
(cd $T1C/harness_t1c && md5sum -c --quiet $P/HARNESS_RS1.md5) || die "harness_rs1 differs from harness_t1c"
(cd $T1C && md5sum stack/agfeas/agfeas_eval.py stack/agfeas/obj/sor.py stack/ngspice_trace/ngspice.sh stack/ngspice_trace/ngspice) > $P/.T1PUB_STACK.md5.tmp \
  && mv $P/.T1PUB_STACK.md5.tmp $P/T1PUB_STACK.md5 || die "T1PUB_STACK.md5"
put $T1C/up/t1c_d0_ok.py $P/t1c_d0_ok.py
log "harness_rs1 ($(wc -l < $P/HARNESS_RS1.md5) py files, list md5 $(md5sum < $P/HARNESS_RS1.md5 | cut -c1-8)); T1PUB_STACK.md5 $(cut -c1-8 $P/T1PUB_STACK.md5 | tr '\n' ' ')"

# 2. code trees (git copies; MD5SUMS checked)
inst_impl() {
  [ -e $2 ] && { (cd $2 && md5sum -c --quiet MD5SUMS) || die "$2 exists and fails its MD5SUMS"; return 0; }
  (cd $1 && md5sum -c --quiet MD5SUMS) || die "$1 fails its MD5SUMS"
  rm -rf $2.tmp && cp -r $1 $2.tmp && chmod +x $2.tmp/scripts/*.sh && mv $2.tmp $2 || die "install of $2"
}
inst_impl $N/impl_rs1 $R9/impl_rs1
inst_impl $N/impl_t4d1 $R9/impl_t4d1
if [ ! -e $R9/impl_rs1k ]; then
  rm -rf $R9/.impl_rs1k.tmp && cp -r $N/impl_rs1 $R9/.impl_rs1k.tmp \
    && cp $K/installed/impl_rs1k/configs/b1_9b.yaml $R9/.impl_rs1k.tmp/configs/b1_9b.yaml \
    && cp $K/installed/impl_rs1k/dopt_rl/trainer.py $R9/.impl_rs1k.tmp/dopt_rl/trainer.py \
    && cp $K/installed/impl_rs1k/MD5SUMS $R9/.impl_rs1k.tmp/MD5SUMS && chmod 755 $R9/.impl_rs1k.tmp/scripts/*.sh \
    && (cd $R9/.impl_rs1k.tmp && md5sum -c --quiet MD5SUMS) && mv $R9/.impl_rs1k.tmp $R9/impl_rs1k || die "impl_rs1k"
fi
log "impl MD5SUMS md5: rs1 $(md5sum < $R9/impl_rs1/MD5SUMS | cut -c1-8), t4d1 $(md5sum < $R9/impl_t4d1/MD5SUMS | cut -c1-8), rs1k $(md5sum < $R9/impl_rs1k/MD5SUMS | cut -c1-8)"

# 3. held-out files, cs3's stored episodes (install_eval_rs1.sh)
mkdir -p $P/heldout $P/t3ref $P/start_ref/cs3
put $R9/lab27/step7/data/T1pub_heldout_0e77b22a.jsonl $P/heldout/T1pub.jsonl
put $S5/data/T4_v42_heldout_final.jsonl $P/heldout/T4.jsonl
put $SRC/t3ref/heldout_ref20261213.jsonl $P/t3ref/heldout_ref20261213.jsonl
[ "$(md5sum < $P/t3ref/heldout_ref20261213.jsonl | cut -c1-8)" = 3616ee6f ] || die "T3 held-out md5 is not 3616ee6f"
put $P/t3ref/heldout_ref20261213.jsonl $P/heldout/T3.jsonl
[ "$(md5sum < $P/heldout/T1pub.jsonl | cut -c1-8)" = 0e77b22a ] && [ "$(md5sum < $P/heldout/T4.jsonl | cut -c1-8)" = 6b967bd3 ] || die "T1pub / T4 held-out md5"
[ "$(wc -l < $P/heldout/T1pub.jsonl)" -eq 4 ] && [ "$(wc -l < $P/heldout/T4.jsonl)" -eq 10 ] && [ "$(wc -l < $P/heldout/T3.jsonl)" -eq 10 ] || die "held-out files are not 4 / 10 / 10 problems"
(cd $P/heldout && md5sum T1pub.jsonl T4.jsonl T3.jsonl) > $P/HELDOUT.md5.tmp && mv $P/HELDOUT.md5.tmp $P/HELDOUT.md5
ref() {
  local d=$P/start_ref/cs3/$2
  [ "$(ls $1/*.jsonl | wc -l)" -eq $3 ] || die "$1 holds $(ls $1/*.jsonl | wc -l) episodes, $3 expected"
  if [ "$(ls $d/*.jsonl 2>/dev/null | wc -l)" -ne $3 ]; then rm -rf $d.tmp; mkdir -p $d.tmp && cp $1/*.jsonl $d.tmp/ && rm -rf $d && mv $d.tmp $d; fi
}
ref $S6/cs3_ref/T1pub T1pub 12
ref $S5/work/meas/cs3_T4_final T4 30
ref $R9/rl9beval_orch/drc/rl9beval/meas_cs3_s12/runs/sft/episodes_T3/cs3_qwen35_9b T3 30
(cd $P/start_ref/cs3 && find . -name '*.jsonl' | sort | xargs md5sum) > $P/start_ref/cs3.MD5SUMS
for F in T1pub T4 T3; do
  python3 -c "
import json, os, sys
d, pf = sys.argv[1], sys.argv[2]
miss = [f'{json.loads(l)[\"problem_id\"]}__s{k}' for l in open(pf) if l.strip() for k in (0, 1, 2)
        if not os.path.exists(os.path.join(d, f'{json.loads(l)[\"problem_id\"]}__s{k}.jsonl'))]
sys.exit(f'cs3 episodes missing in {d}: {miss}' if miss else 0)" $P/start_ref/cs3/$F $P/heldout/$F.jsonl || die "cs3 episodes do not cover the $F held-out file"
done
log "held-out $(cut -c1-8 $P/HELDOUT.md5 | tr '\n' ' '); cs3 episodes $(ls $P/start_ref/cs3/*/*.jsonl | wc -l)"

# 4. measurement script: step 5's -> step 6's (make_measure_s6.sh) -> rs1's (make_measure_rs1.sh); md5 of record 6c72dd0e
if [ ! -s $S6/measure_orch_lab27s6.sh ]; then
  bash $SRC/lab27_step6/make_measure_s6.sh/make_measure_s6.sh > $HS/make_measure_s6.out 2>&1 || die "make_measure_s6.sh ($(tail -1 $HS/make_measure_s6.out))"
fi
bash $N/eval_rs1/make_measure_rs1.sh > $HS/make_measure_rs1.out 2>&1 || die "make_measure_rs1.sh ($(tail -1 $HS/make_measure_rs1.out))"
[ "$(md5sum < $P/measure_orch_rs1.sh | cut -d' ' -f1)" = 6c72dd0efb3bee8bca76f8ec34796a3a ] || die "measure_orch_rs1.sh md5 $(md5sum < $P/measure_orch_rs1.sh | cut -c1-8) is not 6c72dd0e"
for f in eval_rs1.sh readouts_rs1.sh write_start.sh start_rule.py START.env.cs3 START.env.step6; do put $N/eval_rs1/$f $P/$f; done
(cd $P && md5sum eval_rs1.sh readouts_rs1.sh measure_orch_rs1.sh) > $P/MD5SUMS_eval.tmp && mv $P/MD5SUMS_eval.tmp $P/MD5SUMS_eval
put $K/installed/rs1_prep/START_rs1k.env $P/START_rs1k.env
for f in eval_rs1k.sh readouts_rs1k.sh; do put $K/installed/rs1_prep/$f $P/$f && chmod 755 $P/$f; done
(cd $P && md5sum eval_rs1k.sh readouts_rs1k.sh measure_orch_rs1.sh) > $P/.MD5SUMS_evalk.tmp && mv $P/.MD5SUMS_evalk.tmp $P/MD5SUMS_evalk
diff <(sed 's/ \*/  /' $K/installed/rs1_prep/MD5SUMS_evalk) $P/MD5SUMS_evalk > /dev/null || die "MD5SUMS_evalk differs from the installed copy in git"
log "measure_orch_rs1.sh md5 6c72dd0e (= record); MD5SUMS_evalk md5 $(md5sum < $P/MD5SUMS_evalk | cut -c1-8)"

# 5. T3 train file of the host solver lines (stage 98)
T3D=$W/dopt/data/families/v4/T3
if [ ! -s $T3D/train.jsonl ]; then
  mkdir -p $T3D.tmp && rclone copy $D/orchard/community/dopt/data/families/v4/T3 $T3D.tmp --contimeout 30s --timeout 300s --retries 5 \
    && rclone check $D/orchard/community/dopt/data/families/v4/T3 $T3D.tmp --one-way --contimeout 30s --timeout 300s 2>> $HS/pulls.err && mv $T3D.tmp $T3D || die "T3 v4 files from Drive"
fi
log "dopt/data/families/v4/T3: $(ls $T3D | tr '\n' ' ') train.jsonl md5 $(md5sum < $T3D/train.jsonl | cut -c1-8)"

# 6. pool_rs1 (install_rs1.sh step 4; sha1 of record 20892ee9)
source $N/SPEC.env
if [ ! -e $R9/pool_rs1 ]; then
  SA=(); for s in $POOL_SRC; do SA+=(--src "$s"); done
  TA=(); for t in $POOL_TRAIN; do TA+=(--train "$t"); done
  EA=(); for e in ${POOL_EXPECT:-}; do EA+=(--expect "$e"); done
  for e in ${POOL_PHASE:-}; do EA+=(--phase "$e"); done
  for e in ${POOL_ASIS:-}; do EA+=(--asis "$e"); done
  python3 $R9/impl_rs1/scripts/make_pool_rs1.py --out $R9/pool_rs1 "${SA[@]}" "${TA[@]}" "${EA[@]}" > $P/make_pool.log 2> $P/make_pool.err \
    || die "pool_rs1 assembly failed: $(tail -2 $P/make_pool.err | tr '\n' ' ')"
fi
PSHA=$(sha1sum < $R9/pool_rs1/pool.jsonl | cut -c1-40)
[ "$PSHA" = "$(cat $R9/pool_rs1/pool.sha1)" ] || die "pool_rs1/pool.sha1 does not match pool.jsonl"
{ grep -v '^POOL_SHA1=' $N/SPEC.env; echo "POOL_SHA1=$PSHA"; } > $P/.SPEC.env.tmp && mv $P/.SPEC.env.tmp $P/SPEC.env
log "pool_rs1: $(wc -l < $R9/pool_rs1/pool.jsonl) prefixes, sha1 $PSHA (record: 1,199 prefixes, 20892ee9); rs1_prep/SPEC.env md5 $(md5sum < $P/SPEC.env | cut -c1-8)"
[ "${PSHA:0:8}" = 20892ee9 ] || die "pool_rs1 sha1 is not the recorded 20892ee9"

# 7. t4d1_prep: kit, quadprog, pool_t4d1, stage files (install_t4d1.sh, install_c.sh, install_c2.sh)
KIT=$P4/kit; SITE=$P4/site
if [ ! -s $KIT/KIT.md5 ]; then
  rm -rf $KIT.tmp && mkdir -p $KIT.tmp && cp $SRC/kit_src/t4d1_pkg/fin_t4.py $SRC/kit_src/t4d1_pkg/fin_t4d1.py $SRC/kit_src/t4d1/t4d1_score.py $KIT.tmp/ || die "kit copy"
  ok=""
  for fl in "fin_t4.py fin_t4d1.py t4d1_score.py" "fin_t4d1.py t4d1_score.py fin_t4.py" "fin_t4d1.py fin_t4.py t4d1_score.py" "t4d1_score.py fin_t4d1.py fin_t4.py" "fin_t4.py t4d1_score.py fin_t4d1.py" "t4d1_score.py fin_t4.py fin_t4d1.py"; do
    for b in "" "-b"; do
      (cd $KIT.tmp && md5sum $b $fl > KIT.md5)
      [ "$(md5sum < $KIT.tmp/KIT.md5 | cut -d' ' -f1)" = ef7d6afea6b7f4c2e32991de61be8ca2 ] && { ok="$b $fl"; break 2; }
    done
  done
  [ -n "$ok" ] || die "no KIT.md5 form gives the md5 of record ef7d6afe (kit files: $(cd $KIT.tmp && md5sum fin_t4.py fin_t4d1.py t4d1_score.py | cut -c1-8 | tr '\n' ' '))"
  rm -rf $KIT && mv $KIT.tmp $KIT
  log "kit: KIT.md5 md5 ef7d6afe (= record; md5sum $ok)"
fi
(cd $KIT && md5sum -c --quiet KIT.md5) || die "kit fails KIT.md5"
source $W/dopt/solvers/env.sh; source $W/dopt/solvers/env_pinned.sh
FPY=${DOPT_PYTHON:-$DOPT_PY}
if ! PYTHONNOUSERSITE=1 PYTHONPATH=$SITE $FPY -c "import quadprog" 2>/dev/null; then
  mkdir -p $P4/wheel
  ls $P4/wheel/quadprog-*.whl > /dev/null 2>&1 || $W/envs/verl/bin/python -m pip download --no-deps --only-binary :all: --python-version 3.11 --implementation cp \
    --abi cp311 --platform manylinux_2_28_x86_64 --platform manylinux_2_17_x86_64 --platform manylinux2014_x86_64 -d $P4/wheel quadprog==0.1.14 > $P4/quadprog_download.log 2>&1 \
    || die "quadprog wheel download failed: $(tail -2 $P4/quadprog_download.log | tr '\n' ' ')"
  rm -rf $SITE.tmp && $FPY -m pip install --no-deps --only-binary :all: --no-index --find-links $P4/wheel --target $SITE.tmp quadprog > $P4/quadprog_install.log 2>&1 \
    && rm -rf $SITE && mv $SITE.tmp $SITE || die "quadprog wheel install failed: $(tail -2 $P4/quadprog_install.log | tr '\n' ' ')"
fi
FIN=$(PYTHONNOUSERSITE=1 PYTHONPATH=$SITE:$KIT:$HARN:$R9/impl_t4d1 $FPY -c "
import numpy, quadprog, fin_t4d1, dopt_rl.t4val, dopt_rl.fin_worker
print('numpy', numpy.__version__, 'quadprog', getattr(quadprog, '__version__', '?'))" 2>&1) || die "the finisher does not import under $FPY: $(echo "$FIN" | tail -1)"
log "finisher imports under $FPY: $FIN; wheel $(ls $P4/wheel 2>/dev/null | tr '\n' ' ') sha256 $(sha256sum $P4/wheel/quadprog-*.whl 2>/dev/null | cut -c1-8)"
source $N/t4d1/SPEC.env
if [ ! -e $R9/pool_t4d1 ]; then
  DOPT_T4D1_KIT=$KIT PYTHONNOUSERSITE=1 PYTHONPATH=$HARN:$R9/impl_t4d1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    $FPY $R9/impl_t4d1/scripts/make_pool_t4d1.py --src $POOL_SRC --train $POOL_TRAIN --drop $POOL_DROP --out $R9/pool_t4d1 \
    > $P4/make_pool.log 2> $P4/make_pool.err || die "pool_t4d1 assembly failed: $(tail -2 $P4/make_pool.err | tr '\n' ' ')"
fi
PSHA4=$(sha1sum < $R9/pool_t4d1/pool.jsonl | cut -c1-40)
[ "$PSHA4" = "$(cat $R9/pool_t4d1/pool.sha1)" ] || die "pool_t4d1/pool.sha1 does not match pool.jsonl"
for f in eval_t4d1.sh score_t4d1.sh write_start_t4d1.sh merge_start_t4d1.sh start_rule_t4d1.py; do put $N/t4d1/$f $P4/$f; done
put $N/t4d1/cs3_run/up_c/out/START_cs3.env $P4/START_cs3.env
{ grep -v '^POOL_SHA1=' $N/t4d1/SPEC.env; echo "POOL_SHA1=$PSHA4"; } > $P4/.SPEC.env.tmp && mv $P4/.SPEC.env.tmp $P4/SPEC.env
log "pool_t4d1: $(wc -l < $R9/pool_t4d1/pool.jsonl) prefixes, sha1 $PSHA4 (record: 3,177 prefixes, 58c8e09b5813); t4d1_prep/SPEC.env md5 $(md5sum < $P4/SPEC.env | cut -c1-8) (record 7882dff8)"
[ "$(md5sum < $P4/SPEC.env | cut -d' ' -f1)" = 7882dff820ef122a39f16cc123de6118 ] || die "t4d1_prep/SPEC.env md5 is not the installed 7882dff8 (pool sha1 differs from the lost run's)"
python3 -c "import json; r=json.load(open('$R9/pool_t4d1/pool_report.json')); print(json.dumps({k: r[k] for k in ('by_class','boards_by_class','base_states','r_rep','share_post','dropped')}))" >> $RL
# stage 97's script: the continuation starts at step 17, whose model has no stored held-out episodes; the second table's
# reference stays stage 92's stored step-18 episodes (t4d1c_eval, restored from Drive)
X18=$R9/t4d1c_eval/meas/runs/sft/episodes_T4/t4d1c_qwen35_9b_g18
[ "$(ls $X18/*.jsonl 2>/dev/null | wc -l)" -eq 30 ] || die "$X18 does not hold 30 episodes"
E0=$N/t4d1/cont_run/up_c2/out/eval_t4d1c2.sh
[ "$(md5sum < $E0 | cut -d' ' -f1)" = 73b3585a77a8d91d2a21aa9918bc6edb ] || die "git eval_t4d1c2.sh md5"
sed -e 's|^REF2=t4d1cg\$FROM; X2=\$R9/t4d1c_eval/meas/runs/sft/episodes_T4/t4d1c_qwen35_9b_g\$FROM$|# recovery 12-14: the continuation starts at step 17 (step 18 lost); the reference of the second table stays stage 92'"'"'s stored step-18 episodes\nREF2=t4d1cg18; X2=$R9/t4d1c_eval/meas/runs/sft/episodes_T4/t4d1c_qwen35_9b_g18|' \
    -e 's|does not hold step \$FROM'"'"'s 30 episodes (stage 92)|does not hold step 18'"'"'s 30 episodes (stage 92)|' $E0 > $P4/.eval_t4d1c2.sh.tmp
[ "$(diff $E0 $P4/.eval_t4d1c2.sh.tmp | grep -c '^>')" -eq 3 ] && bash -n $P4/.eval_t4d1c2.sh.tmp || die "eval_t4d1c2.sh edit: $(diff $E0 $P4/.eval_t4d1c2.sh.tmp | grep -c '^>') changed lines, 3 expected"
chmod 755 $P4/.eval_t4d1c2.sh.tmp && mv $P4/.eval_t4d1c2.sh.tmp $P4/eval_t4d1c2.sh
(cd $P4 && md5sum eval_t4d1c2.sh score_t4d1.sh merge_start_t4d1.sh start_rule_t4d1.py SPEC.env kit/KIT.md5 START_cs3.env > .MD5SUMS_stage_c2.tmp \
  && [ "$(wc -l < .MD5SUMS_stage_c2.tmp)" -eq 7 ] && mv .MD5SUMS_stage_c2.tmp MD5SUMS_stage_c2 && md5sum -c --quiet MD5SUMS_stage_c2) || die "MD5SUMS_stage_c2"
log "t4d1_prep/MD5SUMS_stage_c2: $(diff <(sed 's/ \*/  /' $N/t4d1/cont_run/MD5SUMS_stage_c2) $P4/MD5SUMS_stage_c2 | grep '^>' | tr '\n' ' ') (the only line that differs from the installed list of 10:30)"

# 8. run directory t4d1c at step 17
RUN=$R9/t4d1c; CK=$RUN/ckpt_gpg
[ -s $CK/global_step_17/data.pt ] && [ -s $RUN/progress.jsonl.drive ] || die "$CK/global_step_17 or progress.jsonl.drive missing (restore3_pulls.sh)"
[ -e $RUN/CONT_FROM ] && die "$RUN/CONT_FROM exists: the continuation has started"
printf 17 > $CK/.latest.tmp && mv $CK/.latest.tmp $CK/latest_checkpointed_iteration.txt
python3 - $RUN <<'EOF' || die "progress.jsonl"
import json, sys, os
run = sys.argv[1]
rows = [l for l in open(os.path.join(run, "progress.jsonl.drive")) if l.strip()]
keep = [l for l in rows if int(json.loads(l)["step"]) <= 17]
assert [int(json.loads(l)["step"]) for l in keep] == list(range(1, 18)), [json.loads(l)["step"] for l in keep]
with open(os.path.join(run, "progress.jsonl.tmp"), "w", newline="\n") as f:
    f.writelines(keep)
os.replace(os.path.join(run, "progress.jsonl.tmp"), os.path.join(run, "progress.jsonl"))
print(len(rows), "records on Drive,", len(keep), "kept (steps 1-17)")
EOF
[ -s $RUN/adv_scale.json ] || put $R9/impl_t4d1/configs/adv_scale_seed_t4d1.json $RUN/adv_scale.json
if [ ! -s $RUN/trigger.json ]; then
  echo '{"update": 1, "mode": "gpg", "note": "GPG continues; this file was written again on 2026-12-14 after the storage loss (the record of update 1 with its rate is lost; the run continued in gpg mode to step 18)"}' > $RUN/trigger.json.tmp && mv $RUN/trigger.json.tmp $RUN/trigger.json
fi
python3 - $R9/pool_t4d1/pool_report.json $RUN/QUOTAS.json <<'EOF' || die "QUOTAS.json"
# The quota file of record (PAGE_t4d1.md: repair 5, post 12, sheets 23, bare 24; fixed/learner [3,2] [6,6] [12,11]
# [12,12]) written again with quotas_t4d1.py's formulas on the rebuilt pool report. p_contrast,rep was read from rs1's
# training log, which is lost: its floor is not recomputed (n_rep = 5 is the value of record, the share term's value).
import json, math, os, sys
rep = json.load(open(sys.argv[1])); out_path = sys.argv[2]
STARTS, SIB, MIN_ROWS, REGAIN, REGAIN_OF, K = 64, 4, 12, 19, 254, 2
n_rep_share = round(STARTS * rep["r_rep"]); n_rep = 5
assert n_rep_share == 5, n_rep_share
p_post = 1.0 - (1.0 - REGAIN / REGAIN_OF) ** SIB
n_post_share = round((STARTS - n_rep) * rep["share_post"]); n_post_floor = math.ceil(MIN_ROWS / (SIB * p_post))
n_post = max(n_post_share, n_post_floor)
tot = {k: v.get("total", 0) for k, v in rep["by_class"].items()}
assert tot.get("post") and tot.get("sheets") and tot.get("bare"), tot
rest = STARTS - n_rep - n_post
big = "sheets" if tot.get("sheets", 0) >= tot.get("bare", 0) else "bare"
n = {"sheets": rest // 2, "bare": rest // 2}; n[big] += rest % 2
counts = {"T4|repair": n_rep, "T4|improve#post": n_post, "T4|improve#sheets": n["sheets"], "T4|improve#bare": n["bare"]}
assert counts == {"T4|repair": 5, "T4|improve#post": 12, "T4|improve#sheets": 23, "T4|improve#bare": 24}, counts
fl = {k: [v - v // 2, v // 2] for k, v in counts.items()}
assert list(fl.values()) == [[3, 2], [6, 6], [12, 11], [12, 12]], fl
out = {"cell_counts": counts, "cell_fix_lrn": fl,
       "inputs": {"k": K, "r_rep": rep["r_rep"], "share_post": rep["share_post"], "p_contrast_rep": None,
                  "rs1_update_lines": None, "regain": [REGAIN, REGAIN_OF], "p_contrast_post": p_post,
                  "n_rep": {"share": n_rep_share, "floor": None}, "n_post": {"share": n_post_share, "floor": n_post_floor},
                  "pool_entries": tot, "pool_report": sys.argv[1], "pool_sha1": rep.get("pool_sha1")},
       "rewritten": "2026-12-14 after the storage loss: counts and slots are the lost file's (PAGE_t4d1.md); p_contrast_rep and its floor came from rs1's lost log and are not recomputed"}
if not os.path.exists(out_path):
    with open(out_path + ".tmp", "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, indent=1)
    os.replace(out_path + ".tmp", out_path)
print(json.dumps({"cell_counts": counts, "cell_fix_lrn": fl, "n_post": out["inputs"]["n_post"], "r_rep": rep["r_rep"], "share_post": rep["share_post"]}))
EOF
touch $RUN/DONE
mkdir -p $R9/rs1 && touch $R9/rs1/DONE
[ -s $R9/rs1/RECOVERY_NOTE.txt ] || echo "2026-12-14: rs1's run directory was lost with /project/community/wxu2 on 12-14 (checkpoints 1-8 and progress.jsonl are on gdrive:dopt_backup/orchard/project/dopt_b1_9b/rs1). DONE is the marker stage 96 reads: rs1 stopped at update 8." > $R9/rs1/RECOVERY_NOTE.txt
log "t4d1c at step 17: $(ls $RUN | tr '\n' ' '); progress.jsonl $(wc -l < $RUN/progress.jsonl) records; adv_scale.json = the seed file ($(md5sum < $RUN/adv_scale.json | cut -c1-8)); data.pt $(md5sum < $CK/global_step_17/data.pt | cut -c1-8)"
log "QUOTAS.json: $(python3 -c "import json; q=json.load(open('$RUN/QUOTAS.json')); print(q['cell_counts'], q['cell_fix_lrn'])")"
log "end"
touch $HS/markers/restore4
