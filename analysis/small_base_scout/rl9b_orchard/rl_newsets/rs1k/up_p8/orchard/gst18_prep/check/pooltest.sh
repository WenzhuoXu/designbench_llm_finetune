#!/bin/bash
# pooltest.sh: the pools from a partial bank, the improve rows of pool_pkb1 in place of missing anchors, then the walk (code check only)
R9=/project/community/wxu2/dopt_b1_9b; G=$R9/gst18_prep; T=$G/pooltest
cd $G/bank_part && tar xzf bank_part.tgz
source $G/env18.sh; rm -rf $T; mkdir -p $T
$DOPT_PY $G/pool/build_pool.py $G/bank_part $T || exit 1
python3 - $R9 $T <<'E'
import json, sys
R9, T = sys.argv[1:]
with open(T + "/pool_gst18/pool.jsonl", "a") as f:
    for l in open(R9 + "/pool_pkb1/pool.jsonl"):
        e = json.loads(l)
        if e.get("source") != "learner" and e["family_id"] == "T1pub" and e["phase"] == "improve":
            f.write(json.dumps(dict(e, log=R9 + "/pool_pkb1/" + e["log"])) + "\n")
E
rm -rf $R9/gst18_walk
WALK_POOLS=$T WALK_RUN=$R9/gst18_walk WALK_THREADS=${1:-12} WALK_SLOTS="[0,1,2,3,48,49]" bash $G/check/walk.sh
tail -5 $R9/gst18_walk/walk.log
