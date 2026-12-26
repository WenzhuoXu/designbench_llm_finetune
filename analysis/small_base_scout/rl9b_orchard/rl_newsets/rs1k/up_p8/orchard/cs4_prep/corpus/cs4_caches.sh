#!/bin/bash
# cs4_caches.sh: the finishes and operator runs stored by the stages, into the caches cs4 reads (no file replaced).
R9=/project/community/wxu2/dopt_b1_9b; B=$R9/rev16_build/cache
for r in fcr1 cbr1 mfr1 gpk1c2 gpk1g mpr1 sgo1 pkb1 txr1 exr1; do
  [ -d $R9/$r/fin_cache ] && cp -r --update=none $R9/$r/fin_cache/. $B/fin_t4/
  [ -d $R9/$r/op1p_cache ] && cp -r --update=none $R9/$r/op1p_cache/. $B/op1p/
  echo $r $(find $B/fin_t4 -type f | wc -l) $(find $B/op1p -type f | wc -l)
done
echo DONE
