#!/bin/bash
# fix_workers_ek.sh (12-27): the installed tlc17b_ek measurement's replay check on all CPUs of the job (as install_ek.sh now writes it); not started yet
set -euo pipefail
cd /project/community/wxu2/dopt_b1_9b/tlc17b_ek
sed 's/--workers 16 /--workers $(nproc) /' measure_orch_tlc17b.sh > .m.tmp; diff measure_orch_tlc17b.sh .m.tmp || true
[ "$(grep -c 'workers $(nproc)' .m.tmp)" = 1 ]; bash -n .m.tmp; chmod +x .m.tmp; mv .m.tmp measure_orch_tlc17b.sh
md5sum < measure_orch_tlc17b.sh | cut -d' ' -f1 > .h.tmp; mv .h.tmp measure_orch_tlc17b.sh.md5
md5sum $(ls | grep -v -e MD5_stage -e T1PUB_SEEDS) > .s.tmp; mv .s.tmp MD5_stage.txt; md5sum -c --quiet MD5_stage.txt && echo ok; cat T1PUB_SEEDS
