#!/bin/bash
# rs1k install (decision 12-14): new files only, each by temp name + mv; nothing existing is changed.
# Order: the code tree, the start file, the eval files and their md5 list, stage 99, stage 98.
set -euo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; P=$R9/rs1_prep; S=$W/dopt_sft/stages; O=$P/up_k/out
cd $O
for f in 98_rs1k_9b.sh 99_evalrs1k_9b.sh eval_rs1k.sh readouts_rs1k.sh; do bash -n $f; done
if grep -rl $'\r' $O; then echo "ABORT: CR characters in the files above"; exit 2; fi
(cd impl_rs1k && md5sum -c --quiet MD5SUMS)
$W/envs/verl/bin/python -c "import ast,sys; ast.parse(open('impl_rs1k/dopt_rl/trainer.py').read()); import yaml; c=yaml.safe_load(open('impl_rs1k/configs/b1_9b.yaml')); a=c['actor_rollout_ref']['actor']; assert (a['use_kl_loss'], a['kl_loss_coef'], a['kl_loss_type'], a['loss_agg_mode']) == (True, 0.05, 'low_var_kl', 'seq-mean-token-mean'), a; print('trainer.py parses; yaml: KL', a['kl_loss_coef'], a['kl_loss_type'], a['loss_agg_mode'])"
for t in $R9/impl_rs1k $R9/.impl_rs1k.tmp $P/START_rs1k.env $P/eval_rs1k.sh $P/readouts_rs1k.sh $P/MD5SUMS_evalk \
         $S/98_rs1k_9b.sh $S/99_evalrs1k_9b.sh $R9/rs1k $R9/rs1k_eval; do
  [ ! -e $t ] || { echo "ABORT: $t exists"; exit 2; }
done
[ -s $R9/merged_run3/MERGE.json ] || { echo "ABORT: merged_run3/MERGE.json missing"; exit 3; }
keep() { md5sum $S/8[6-9]_*.sh $S/9[0-7]_*.sh $P/eval_rs1.sh $P/readouts_rs1.sh $P/measure_orch_rs1.sh $P/MD5SUMS_eval $P/START.env \
           $P/START.env.cs3 $P/SPEC.env $P/HELDOUT.md5 $P/HARNESS_RS1.md5 $P/T1PUB_STACK.md5 $R9/impl_rs1/MD5SUMS $R9/impl_t4d1/MD5SUMS \
           $R9/rs1/START_USED.env; (cd $R9/impl_rs1 && md5sum -c --quiet MD5SUMS && echo impl_rs1 ok); (cd $R9/impl_t4d1 && md5sum -c --quiet MD5SUMS && echo impl_t4d1 ok); }
before=$(keep | md5sum)
cp -r impl_rs1k $R9/.impl_rs1k.tmp && chmod -R u+rwX,go+rX $R9/.impl_rs1k.tmp && chmod 755 $R9/.impl_rs1k.tmp/scripts/*.sh \
  && (cd $R9/.impl_rs1k.tmp && md5sum -c --quiet MD5SUMS) && mv $R9/.impl_rs1k.tmp $R9/impl_rs1k
cp START_rs1k.env $P/.START_rs1k.env.tmp && mv $P/.START_rs1k.env.tmp $P/START_rs1k.env
cp eval_rs1k.sh $P/.eval_rs1k.sh.tmp && chmod 755 $P/.eval_rs1k.sh.tmp && mv $P/.eval_rs1k.sh.tmp $P/eval_rs1k.sh
cp readouts_rs1k.sh $P/.readouts_rs1k.sh.tmp && chmod 755 $P/.readouts_rs1k.sh.tmp && mv $P/.readouts_rs1k.sh.tmp $P/readouts_rs1k.sh
(cd $P && md5sum eval_rs1k.sh readouts_rs1k.sh measure_orch_rs1.sh > .MD5SUMS_evalk.tmp \
  && [ "$(wc -l < .MD5SUMS_evalk.tmp)" -eq 3 ] && mv .MD5SUMS_evalk.tmp MD5SUMS_evalk && md5sum -c --quiet MD5SUMS_evalk)
cp 99_evalrs1k_9b.sh $S/.99_evalrs1k_9b.tmp && chmod 755 $S/.99_evalrs1k_9b.tmp && mv $S/.99_evalrs1k_9b.tmp $S/99_evalrs1k_9b.sh
cp 98_rs1k_9b.sh $S/.98_rs1k_9b.tmp && chmod 755 $S/.98_rs1k_9b.tmp && mv $S/.98_rs1k_9b.tmp $S/98_rs1k_9b.sh
after=$(keep | md5sum)
[ "$before" = "$after" ] && echo "existing files unchanged" || echo "WARNING: an existing file changed"
cmp $O/98_rs1k_9b.sh $S/98_rs1k_9b.sh && cmp $O/99_evalrs1k_9b.sh $S/99_evalrs1k_9b.sh && cmp $O/eval_rs1k.sh $P/eval_rs1k.sh \
  && cmp $O/readouts_rs1k.sh $P/readouts_rs1k.sh && cmp $O/START_rs1k.env $P/START_rs1k.env && diff -r $O/impl_rs1k $R9/impl_rs1k \
  && echo "installed copies equal the built files"
(cd $P && md5sum -c --quiet MD5SUMS_eval && echo "MD5SUMS_eval (stage 88) still passes" && md5sum -c --quiet MD5SUMS_evalk && echo "MD5SUMS_evalk passes")
(cd $R9/impl_rs1k && md5sum -c --quiet MD5SUMS && echo "impl_rs1k MD5SUMS passes")
echo "--- md5"
md5sum $S/98_rs1k_9b.sh $S/99_evalrs1k_9b.sh $P/eval_rs1k.sh $P/readouts_rs1k.sh $P/START_rs1k.env $P/MD5SUMS_evalk $R9/impl_rs1k/MD5SUMS
sha1sum $P/START_rs1k.env; cat $R9/impl_rs1k/MD5SUMS
ls -la --time-style=long-iso $S | grep -E ' 9[3-9]_'
echo "installed $(date '+%F %T')"
