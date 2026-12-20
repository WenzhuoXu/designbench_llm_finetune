#!/bin/bash
# fcr1d install (new files only; temp name + mv; CR stripped; md5s in fcr1_prep/INSTALL_fcr1d.md5).
set -euo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; X=$R9/fcr1_prep; U=$X/up; S=$W/dopt_sft/stages; T=$R9/.impl_fcr1d.tmp
[ ! -e $R9/impl_fcr1d ] && [ ! -e $S/98p_fcr1d_9b.sh ] || { echo "impl_fcr1d or stage exists"; exit 2; }
rm -rf $T && mkdir -p $T && tar -xzf $U/impl_fcr1d.tgz -C $T --strip-components=1
find $T -type f \( -name '*.py' -o -name '*.sh' -o -name '*.yaml' -o -name '*.json' -o -name MD5SUMS \) -exec sed -i 's/\r$//' {} +
(cd $T && md5sum -c --quiet MD5SUMS) && mv $T $R9/impl_fcr1d
diff <(cd $R9/impl_fcr1c && sort -k2 MD5SUMS) <(cd $R9/impl_fcr1d && sort -k2 MD5SUMS) || true
tr -d '\r' < $U/make_stage_fcr1d.py > $X/make_stage_fcr1d.py.tmp && mv $X/make_stage_fcr1d.py.tmp $X/make_stage_fcr1d.py
tr -d '\r' < $U/98p_fcr1d_9b.sh > $S/.98p_fcr1d_9b.sh.new && chmod 755 $S/.98p_fcr1d_9b.sh.new && bash -n $S/.98p_fcr1d_9b.sh.new \
  && mv $S/.98p_fcr1d_9b.sh.new $S/98p_fcr1d_9b.sh
(md5sum $S/98p_fcr1d_9b.sh $R9/impl_fcr1d/MD5SUMS $R9/impl_fcr1d/dopt_rl/trainer.py $R9/impl_fcr1d/configs/b1_9b_fcr1.yaml $X/make_stage_fcr1d.py) > $X/INSTALL_fcr1d.md5
cat $X/INSTALL_fcr1d.md5; ls $S | tail -4
# MD5SUMS of the new stage (stage script, its generator, impl_fcr1d's MD5SUMS, the changed impl files), checked here
(cd / && md5sum ${S#/}/98p_fcr1d_9b.sh ${X#/}/make_stage_fcr1d.py ${R9#/}/impl_fcr1d/MD5SUMS ${R9#/}/impl_fcr1d/dopt_rl/trainer.py ${R9#/}/impl_fcr1d/configs/b1_9b_fcr1.yaml) > $X/MD5SUMS_fcr1d.tmp && mv $X/MD5SUMS_fcr1d.tmp $X/MD5SUMS_fcr1d
(cd / && md5sum -c $X/MD5SUMS_fcr1d) && grep -c $'\r' $S/98p_fcr1d_9b.sh $R9/impl_fcr1d/dopt_rl/trainer.py || true
