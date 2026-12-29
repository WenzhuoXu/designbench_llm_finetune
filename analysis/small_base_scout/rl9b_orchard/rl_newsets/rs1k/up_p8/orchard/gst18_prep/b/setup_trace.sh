#!/bin/bash
# The bank's solves on trace: the packed stack, harness and lists under ~/dopt/gst18; ngspice is trace's own 44.2 binary (md5 28ec22e5, the one the Orchard stack carries).
set -euo pipefail
N=$HOME/dopt/gst18; O=/project/community/wxu2/dopt_b1_9b; NG=$HOME/dopt/envs/ngspice
[ "$(sha1sum < $N/in/t1ope_pack.tgz | cut -c1-40)" = 41ed37a810e7174f15be9a0a7ee9ab9b46213593 ]
cd $N; tar xzf in/t1ope_pack.tgz
(cd lab27/t1ope && md5sum -c --quiet $N/gst18_prep/b/STACK_t1ope.md5) && echo "stack files: md5 list passes"
cmp $NG/bin/ngspice lab27/t1ope/stack/ngspice_trace/ngspice && echo "ngspice binary: same file"
sed -i "s#$O/lab27#$N/lab27#g" lab27/t1ope/stack/agfeas/obj/sor.py lab27/t1ope/stack/agfeas/agfeas_eval.py
printf '#!/bin/sh\nSPICE_LIB_DIR=%s/share/ngspice SPICE_SCRIPTS=%s/share/ngspice/scripts exec %s/bin/ngspice "$@"\n' $NG $NG $NG > lab27/t1ope/stack/ngspice_trace/ngspice.sh
chmod +x lab27/t1ope/stack/ngspice_trace/ngspice.sh
cp in/bank.py gst18_prep/b/bank.py; grep -rn "/project/community" lab27/t1ope/stack/agfeas/*.py lab27/t1ope/stack/agfeas/obj/*.py harness_t1opw/dopt/families/t1pub_analog/env.py | head
