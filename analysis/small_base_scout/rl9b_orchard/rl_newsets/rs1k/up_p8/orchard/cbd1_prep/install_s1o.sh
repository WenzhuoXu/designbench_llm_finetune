#!/bin/bash
# cbd1 Stream 1 Orchard install (new files only, temp name + mv, CR stripped). Uploads in dopt_b1_9b/cbd1_s1/up.
# usage: bash install_s1o.sh N_DRC STARTED_ON_DRC(comma list)
set -euo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; D=$R9/cbd1_s1; U=$D/up; XF=$R9/cbd1_xfer
put() { tr -d '\r' < $1 > $2.new && { [ -z "${3:-}" ] || chmod $3 $2.new; } && mv $2.new $2; }
[ ! -e $D/code ] && [ ! -e $D/starts ] && [ ! -e $D/run_s1_orch.sh ] || { echo "code, starts or body exists"; exit 2; }
echo "1310d4441bca6e07b5aa5c361741ccba  $XF/roots.json" | md5sum -c --quiet
mkdir -p $D/code.tmp && put $U/beam_collect.py $D/code.tmp/beam_collect.py && mv $D/code.tmp $D/code
put $XF/roots.json $D/roots.json
mkdir -p $D/starts.tmp && tar xzf $XF/starts.tgz -C $D/starts.tmp && mv $D/starts.tmp $D/starts
n=0; while read -r f; do [ -s $D/starts/$f ] && n=$((n + 1)); done < $XF/files.txt; echo "starts present: $n of $(wc -l < $XF/files.txt)"
put $U/split_roots.py $D/split_roots.py; put $U/write_markers.py $D/write_markers.py
python3 $D/split_roots.py $D/roots.json $1 "$2" $D/split.tmp && for f in $D/split.tmp/*; do mv $f $D/; done && rmdir $D/split.tmp
put $U/run_s1_orch.sh $D/run_s1_orch.sh 755 && bash -n $D/run_s1_orch.sh
(cd $D/code && md5sum beam_collect.py ../roots.json ../run_s1_orch.sh ../roots_orchard.txt ../roots_orch_a.txt \
   ../roots_orch_b.txt > MD5SUMS_s1o.tmp && mv MD5SUMS_s1o.tmp MD5SUMS_s1o && md5sum -c --quiet MD5SUMS_s1o) && echo "MD5SUMS_s1o ok"
grep -l $'\r' $D/run_s1_orch.sh $D/code/beam_collect.py && echo "CR FOUND" || echo "no CR"
cat $D/code/MD5SUMS_s1o
