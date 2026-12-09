#!/bin/bash
# Builds $R9/impl_cap1 = impl_r2 (MD5SUMS checked first) with dopt_rl/pool.py and configs/b1_9b.yaml replaced by
# cap1_prep's, writes MD5SUMS, renames into place, then copies 60_cap1_9b.sh to dopt_sft/pending (never stages/).
# Login node, CPU, seconds. Refuses to overwrite an existing impl_cap1.
set -euo pipefail
W=/project/community/wxu2
R9=$W/dopt_b1_9b
SRC=$R9/cap1_prep
[ -e $R9/impl_cap1 ] && { echo "impl_cap1 exists; not rebuilt"; exit 3; }
(cd $R9/impl_r2 && md5sum -c --quiet MD5SUMS)
rm -rf $R9/impl_cap1.tmp
mkdir -p $R9/impl_cap1.tmp
rsync -a --exclude __pycache__ --exclude '*.pyc' --exclude MD5SUMS $R9/impl_r2/ $R9/impl_cap1.tmp/
cp $SRC/pool.py $R9/impl_cap1.tmp/dopt_rl/pool.py
cp $SRC/b1_9b_cap1.yaml $R9/impl_cap1.tmp/configs/b1_9b.yaml
cat > $R9/impl_cap1.tmp/CAP1.md <<'EOF'
impl_cap1 (coordinator 12-08 20:15, final recipe 20:35) = impl_r2 with two files replaced:
  dopt_rl/pool.py       cap1 draw keys dopt_fam_counts / dopt_fam_phase / dopt_fam_fix_lrn / dopt_fix_min_entries
                        and the phase filter in _admit (keys absent = run2's draw)
  configs/b1_9b.yaml    run2's config + those four keys under data, bypass_mode true, total_training_steps 20
Every other file is byte-identical to impl_r2 (trainer.py 326a2421, adv.py 8e341b68, losses.py 7eb47ad1,
harness_worker.py b716c2fb, reward.py 4a42cede, agent_loop.py 38e405ab, scripts/b1_stage_9b.sh 78b6d004).
Local sources: analysis/small_base_scout/rl9b_orchard/cap1_prep/.
EOF
(cd $R9/impl_cap1.tmp && find . -type f ! -name MD5SUMS | sort | xargs md5sum > MD5SUMS)
mv $R9/impl_cap1.tmp $R9/impl_cap1
(cd $R9/impl_cap1 && md5sum -c --quiet MD5SUMS) && echo "impl_cap1 MD5SUMS ok"
echo "--- files differing from impl_r2:"
diff -rq -x __pycache__ -x MD5SUMS -x CAP1.md $R9/impl_r2 $R9/impl_cap1 || true
cp $SRC/60_cap1_9b.sh $W/dopt_sft/pending/60_cap1_9b.sh.tmp && chmod +x $W/dopt_sft/pending/60_cap1_9b.sh.tmp \
  && mv $W/dopt_sft/pending/60_cap1_9b.sh.tmp $W/dopt_sft/pending/60_cap1_9b.sh
sha1sum $W/dopt_sft/pending/60_cap1_9b.sh $R9/impl_cap1/dopt_rl/pool.py $R9/impl_cap1/configs/b1_9b.yaml
md5sum $W/dopt_sft/pending/60_cap1_9b.sh $R9/impl_cap1/dopt_rl/pool.py $R9/impl_cap1/configs/b1_9b.yaml
