#!/bin/bash
# tables_t1pubc.sh: readout of fcr1g17 on t1opc, and its pairs with the stored fcr1g17 lines on t1pubw and t1pubo and with cs3 on t1pubw, seeds 0-20. Reads episodes only.
set -uo pipefail
WO=/project/community/wxu2; R9=$WO/dopt_b1_9b; X=$R9/t1pubc; E=${T1PUBC_EPS:-$R9/t1pubc_eval}; OUT=${T1PUBC_TAB:-$E/tables}; S5=$R9/lab27/step5; S4=$R9/lab27/step4
H=$R9/harness_t1opc; SEED3=$R9/rl9beval_orch/drc/rl9beval/seed3; PF=$R9/t1opc_prep/heldout/T1pub_t1opc.jsonl; PY=$WO/envs/kshot/bin/python; W1=$R9/t1pubw_eval; W2=$R9/t1pubo_eval
M=runs/sft/episodes_T1pub
declare -A DIR=([fcr1c]=$E/meas_fcr1c/$M/fcr1_qwen35_9b_g17 [fcr1w]=$W1/meas_fcr1g17/$M/fcr1_qwen35_9b_g17 [fcr1o]=$W2/meas_fcr1g17/$M/fcr1_qwen35_9b_g17 [cs3w]=$W1/meas_cs3/$M/cs3_qwen35_9b)
rc=0; mkdir -p $OUT; TD=$(mktemp -d); trap 'rm -rf $TD' EXIT; mkdir -p $TD/agf; TH=()
for L in fcr1c fcr1w fcr1o cs3w; do
  mkdir -p $TD/$L; ln -sf ${DIR[$L]}/*__s*.jsonl $TD/$L/; TH+=("$L=$TD/$L/*.jsonl")
  TITLE="# $L on T1pub held-out (4 problems), seeds 0-20, B 40, stored episodes (c = t1opc, w = t1pubw, o = t1pubo interface)" $PY -I $S5/readout_s5.py $TD/$L $PF $OUT/readout_${L}_T1pub && echo "TABLE $OUT/readout_${L}_T1pub.md" || rc=1
done
for P in "fcr1c fcr1w" "fcr1c fcr1o" "fcr1c cs3w"; do
  set -- $P
  ( source $WO/dopt/solvers/env.sh; source $WO/dopt/solvers/env_pinned.sh
    export DOPT_CODE=$H PYTHONPATH=$X:$S5:$S4:$H:$SEED3 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 DOPT_AGFEAS=$R9/lab27/t1opw/stack/agfeas AGF_TMP=$TD/agf
    $DOPT_PY $X/pair3_fam_k.py --seeds $(seq -s, 0 20) --family T1pub --ref "${DIR[$2]}/*__s{k}.jsonl" --ref-name $2 --arm "$1=${DIR[$1]}/*__s{k}.jsonl" --problems $PF --out $OUT/pair3_$1_vs_$2_T1pub ) \
    && echo "TABLE $OUT/pair3_$1_vs_$2_T1pub.md" || rc=1
  $PY -I - $OUT/pair3_$1_vs_$2_T1pub.json $1 $2 <<'PY' || rc=1
import json, sys
d = json.load(open(sys.argv[1])); a, r = sys.argv[2:4]
c = d["pairs"][a]["cells"]; c = c.get("all") or c[next(iter(c))]
print("PAIR %s - %s:" % (a, r), "; ".join("%s %+.4f (%.4f; %.4f)" % (n, c[k]["mean"], c[k]["se_problems"], c[k]["se_seeds"]) for n, k in (("total", "d"), ("(a)", "a"), ("(b)", "b"))),
      "| S_40", {k: round(v["S_B"], 4) for k, v in d["lines"].items()}, "| feasible", {k: v["feasible_by_problem"] for k, v in d["lines"].items()})
PY
done
$PY -I - fcr1c "${DIR[fcr1c]}" fcr1w "${DIR[fcr1w]}" fcr1o "${DIR[fcr1o]}" <<'PY' > $OUT/prompt_T1pub.txt && echo "TABLE $OUT/prompt_T1pub.txt" || rc=1
import collections, glob, json, sys
print("prompt tokens per decision, mean / max, by circuit")
for n, d in zip(sys.argv[1::2], sys.argv[2::2]):
    v = collections.defaultdict(list)
    for f in glob.glob(d + "/*__s*.jsonl"):
        for l in open(f):
            if '"type": "decision"' in l[:400] or '"decision"' in l:
                r = json.loads(l); c = r.get("context") or {}
                if r.get("type") == "decision" and c.get("prompt_len"): v[f.split("/")[-1].rsplit("__s", 1)[0]].append(c["prompt_len"])
    a = [x for w in v.values() for x in w]
    print(n, "all %.0f / %d" % (sum(a) / len(a), max(a)), "; ".join("%s %.0f / %d" % (p, sum(w) / len(w), max(w)) for p, w in sorted(v.items())), "| decisions", len(a))
PY
python3 ~/rs1_genread/think_heldout.py "${TH[@]}" > $OUT/think_T1pub.txt && echo "TABLE $OUT/think_T1pub.txt" || rc=1
exit $rc
