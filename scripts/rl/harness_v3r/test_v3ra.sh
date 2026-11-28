#!/bin/bash
# Plumbing test of harness v3ra (CPU, no model): build it from the deployed v3rc, run the 8 training families against
# fake_api_server.py, check accounting / prompts / forced close / ends (test_v3ra.py episodes), the reply cap, one-turn
# mode (test_v3ra.py turn), and that without --budget v3ra writes exactly what v3rc writes (--checks 1, the 3 native
# families, fake_chat_server.py).
#   bash test_v3ra.sh REPO WORKDIR
set -uo pipefail
R=$1; W=$2
PY=${PY:-/project/community/wxu2/rl/envs/sim/bin/python}
HS=${HS:-$HOME/rl/harness}
CODE=$HS/dataxp_code_v3
H3=$R/scripts/rl/harness_v3r
FAMS=engibench,grid2op,photonics,circuit2,frame3d2,grid2,seir2,traffic2
export DATAXP_SPELLING=multitool DX_ORIG_SCRIPTS=$HS/scripts PYTHONHASHSEED=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore
mkdir -p $W; rm -f $W/*.jsonl $W/*.json
cp $HS/scripts/dataxp_policy_eval_v3rc.py $W/v3rc.py
"$PY" $H3/make_v3ra.py $W/v3rc.py $W/dataxp_policy_eval_v3ra.py || exit 2
"$PY" $H3/gen_moves.py $W/dataxp_policy_eval_v3ra.py $CODE $HOME/rl/problems/train_p2_datav4.jsonl $FAMS $W 2>&1 | grep -v -i warn || exit 2
P=$((20000 + RANDOM % 20000)); P2=$((P + 1))
"$PY" $H3/fake_api_server.py --port $P --log $W/req.jsonl --moves $W/moves.json & SRV=$!
"$PY" $H3/fake_chat_server.py --port $P2 --log $W/req_c.jsonl & SRV2=$!
trap 'kill $SRV $SRV2 2>/dev/null' EXIT
sleep 3
BASEA=(--code $CODE --native-prompt served --instruction-file $HS/configs/task_instruction_V2.txt --open-rules
       --policy llm --model fake --temperature 0.8 --problems-file $W/test_problems.jsonl --n 1)
API=(--budget 6 --think-cap 3000 --keep-token-ids)
RC=0
echo "=== 1. episodes, B 6"
"$PY" $W/dataxp_policy_eval_v3ra.py episodes "${BASEA[@]}" "${API[@]}" --base-url http://127.0.0.1:$P/v1 \
  --variants ${FAMS//,/ } --workers 8 --out $W/api 2>&1 | grep -v -i warn | tail -12
"$PY" $H3/test_v3ra.py episodes $W/api.episodes.jsonl $W/req.jsonl 6 | grep -v "^ok" ; RC=$((RC + PIPESTATUS[0]))
echo "=== 2. reply cap 5"
"$PY" $W/dataxp_policy_eval_v3ra.py episodes "${BASEA[@]}" "${API[@]}" --max-replies 5 --base-url http://127.0.0.1:$P/v1 \
  --variants ${FAMS//,/ } --workers 8 --out $W/api_rc 2>&1 | grep -v -i warn | tail -3
"$PY" - $W/api_rc.episodes.jsonl <<'EOF' || RC=$((RC + 1))
import json, sys
bad = [(e["variant"], e["api"]) for e in map(json.loads, open(sys.argv[1]))
       if not (e["api"]["replies"] <= 5 and (e["api"]["end"] in ("replies", "feasible", "budget")))]
n = sum(1 for e in map(json.loads, open(sys.argv[1])) if e["api"]["end"] == "replies")
print("reply cap: %d episodes ended on the cap; bad %s" % (n, bad))
sys.exit(1 if bad or n == 0 else 0)
EOF
echo "=== 3. one-turn mode"
"$PY" -c "import json,sys; print(json.dumps(sys.argv[1:]))" "${BASEA[@]:0:7}" "${API[@]}" --policy llm --model fake \
  --temperature 1.0 --top-p 1.0 --top-k 0 --base-url http://127.0.0.1:$P/v1 --turns 20 --out /dev/null > $W/argv.json
(cd $R && "$PY" $H3/test_v3ra.py turn $W/dataxp_policy_eval_v3ra.py $W/argv.json $W/api.episodes.jsonl \
  $W/test_problems.jsonl $W/turns.jsonl | grep -v "^ok"; exit ${PIPESTATUS[0]}) || RC=$((RC + 1))
echo "=== 4. flag off: v3rc and v3ra --checks 1, native families"
for S in v3rc dataxp_policy_eval_v3ra; do
  "$PY" $W/$S.py episodes --code $CODE --native-prompt served --instruction-file $HS/configs/task_instruction_V2.txt \
    --open-rules --checks 1 --variants engibench grid2op photonics --problems-file $W/test_problems.jsonl --n 1 \
    --policy llm --model fake --temperature 0 --base-url http://127.0.0.1:$P2/v1 --workers 3 --out $W/flagoff_$S \
    2>&1 | grep -v -i warn | tail -2
done
"$PY" - $W/flagoff_v3rc.episodes.jsonl $W/flagoff_dataxp_policy_eval_v3ra.episodes.jsonl <<'EOF' || RC=$((RC + 1))
import json, sys
a, b = ({e["problem_id"]: e for e in map(json.loads, open(p))} for p in sys.argv[1:3])
same = sorted(a) == sorted(b) and all(json.dumps(a[k], sort_keys=True) == json.dumps(b[k], sort_keys=True) for k in a)
print("flag off: %d episodes, identical %s; turns %s" % (len(a), same, [len(a[k]["turns"]) for k in sorted(a)]))
sys.exit(0 if same and len(a) == 3 else 1)
EOF
echo "TEST_V3RA_SH rc=$RC sha1 $(sha1sum $W/dataxp_policy_eval_v3ra.py | cut -c1-12)"
exit $RC
