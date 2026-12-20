#!/bin/bash
# fcr1b install (new files only; temp name + mv; CR stripped; md5s in fcr1_prep/INSTALL_fcr1b.md5).
set -euo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; X=$R9/fcr1_prep; U=$X/up; S=$W/dopt_sft/stages; T=$R9/.impl_fcr1b.tmp
[ ! -e $R9/impl_fcr1b ] && [ ! -e $S/98p_fcr1b_9b.sh ] || { echo "impl_fcr1b or stage exists"; exit 2; }
rm -rf $T && mkdir -p $T && tar -xzf $U/impl_fcr1b.tgz -C $T --strip-components=1
find $T -type f \( -name '*.py' -o -name '*.sh' -o -name '*.yaml' -o -name '*.json' -o -name MD5SUMS \) -exec sed -i 's/\r$//' {} +
(cd $T && md5sum -c --quiet MD5SUMS) && mv $T $R9/impl_fcr1b
diff <(cd $R9/impl_fcr1 && sort -k2 MD5SUMS) <(cd $R9/impl_fcr1b && sort -k2 MD5SUMS) || true
tr -d '\r' < $U/make_stage_fcr1b.py > $X/make_stage_fcr1b.py.tmp && mv $X/make_stage_fcr1b.py.tmp $X/make_stage_fcr1b.py
tr -d '\r' < $U/98p_fcr1b_9b.sh > $S/.98p_fcr1b_9b.sh.new && chmod 755 $S/.98p_fcr1b_9b.sh.new && bash -n $S/.98p_fcr1b_9b.sh.new \
  && mv $S/.98p_fcr1b_9b.sh.new $S/98p_fcr1b_9b.sh
(md5sum $S/98p_fcr1b_9b.sh $R9/impl_fcr1b/MD5SUMS $R9/impl_fcr1b/dopt_rl/reward.py $X/make_stage_fcr1b.py) > $X/INSTALL_fcr1b.md5
cat $X/INSTALL_fcr1b.md5; ls $S | tail -4
