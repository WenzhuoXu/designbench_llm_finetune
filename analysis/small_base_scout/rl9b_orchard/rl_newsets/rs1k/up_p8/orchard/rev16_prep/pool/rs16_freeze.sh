#!/bin/bash
# rs16_freeze.sh OUT: rev16's pool = reverse pool v1 (enum) + every complete T4 board round (t4new, enum_t4new); T1s stays its own
# directory (pool_t1s), T1L is not in it. Run after pull5.sh, so that the rounds are merged, valued and labelled. OUT must not exist.
set -euo pipefail
R9=/project/community/wxu2/dopt_b1_9b; B=$R9/rev16_build; OUT=$1
[ ! -e $OUT ] || { echo "$OUT exists"; exit 1; }
python3 - $B <<'PY'
import json, sys
b = sys.argv[1]
r = json.load(open(b + "/t4new/run/rounds.json")); ids = [x for y in r["boards"] for x in y]
lab = {json.loads(l)["problem_id"]: json.loads(l) for l in open(b + "/t4new/records_labelled.jsonl")}
assert set(ids) == set(lab), "labels do not cover the complete rounds"
assert all(lab[x]["witnesses_private"].get("better") for x in ids)
assert set(ids) == set(json.load(open(b + "/enum_t4new/problems.json"))["t4new|T4"]), "entries do not cover the complete rounds"
n = {json.loads(l)["id"] for l in open(b + "/enum_t4new/entries0.jsonl")}; v = {json.loads(l)["id"] for l in open(b + "/enum_t4new/value_out.jsonl")}
print("rounds", len(r["boards"]), "boards", len(ids), "entries", len(n), "valued", len(n & v))
PY
python3 $B/code/rs16_pool.py $OUT $R9/pool_mpr1/fixed_27b.jsonl $B/t4new $B/enum $B/enum_t4new
(cd $OUT && sha1sum -c --quiet POOL_SHA1.txt) && wc -l $OUT/*.jsonl
