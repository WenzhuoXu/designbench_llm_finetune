#!/bin/bash
# install_t4ichain.sh: checks gpk1_bcode5, writes its MD5SUMS, installs the build entry 98zg2_t4ichain_9b and 98zg3_gpk1h_9b (the
# same body as 98zg1, resumes gpk1g on the old pool behind the build). Entries go in by temp name + mv; no existing file is touched.
set -euo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; C=$R9/gpk1_bcode5; S=$W/dopt_sft/stages
cd $C; rm -f t4i_rehearse.py; ! grep -l $'\r' *.py *.sh
for f in *.sh; do bash -n $f; done
python3 -c "
import ast,glob
for f in glob.glob('*.py'): ast.parse(open(f).read())"
rm -rf __pycache__
md5sum $(ls *.py chain_helper.sh run_t4ichain_orch.sh) > MD5SUMS; cat MD5SUMS
for n in 98zg2_t4ichain_9b 98zg3_gpk1h_9b; do [ ! -e $S/$n.sh ] || { echo "$n exists"; exit 1; }; done
sed 's/98zg1_gpk1h_9b/98zg3_gpk1h_9b/g; s/^# 98zg3_gpk1h_9b: .*/# 98zg3_gpk1h_9b: gpk1g resumed after the T4|improve chain build (98zg2) with impl_gpk1h (body in gpk1_s10, run dir gpk1g)/' $S/98zg1_gpk1h_9b.sh > $S/.98zg3.tmp
bash -n $S/.98zg3.tmp; mv $S/.98zg3.tmp $S/98zg3_gpk1h_9b.sh
cp 98zg2_t4ichain_9b.sh $S/.98zg2.tmp; mv $S/.98zg2.tmp $S/98zg2_t4ichain_9b.sh
md5sum $S/98zg2_t4ichain_9b.sh $S/98zg3_gpk1h_9b.sh; ls $S | grep '^98zg\|^98zh\|^98zi'
grep -n "ME=" $R9/gpk1_s10/run_98z_gpk1.sh | head -3
