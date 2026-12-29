#!/bin/bash
# tables_j2pub.sh: readouts of lab27s8 and rs1k2, and the pairs lab27s8 - cs3, rs1k2 - cs3, rs1k2 - lab27s8, fcr1g17 - lab27s8, fcr1g17 - rs1k2, seeds 0-20 on the
# fixed stack; cs3 and fcr1g17 are the stored lines of t1pubw_eval. Reads episodes only.
set -uo pipefail
WO=/project/community/wxu2; R9=$WO/dopt_b1_9b; X=$R9/j2pub; E=${J2PUB_EPS:-$R9/j2pub_eval}; OUT=${J2PUB_TAB:-$E/tables}; S5=$R9/lab27/step5; S4=$R9/lab27/step4
H=$R9/harness_rs1; SEED3=$R9/rl9beval_orch/drc/rl9beval/seed3; PF=$R9/rs1_prep/heldout/T1pub.jsonl; PY=$WO/envs/kshot/bin/python; W1=$R9/t1pubw_eval
declare -A DIR=([lab27s8]=$E/meas_lab27s8/runs/sft/episodes_T1pub/lab27s8_qwen35_9b [rs1k2]=$E/meas_rs1k2/runs/sft/episodes_T1pub/rs1k2_qwen35_9b_g17 \
  [cs3]=$W1/meas_cs3/runs/sft/episodes_T1pub/cs3_qwen35_9b [fcr1g17]=$W1/meas_fcr1g17/runs/sft/episodes_T1pub/fcr1_qwen35_9b_g17)
rc=0; mkdir -p $OUT; TD=$(mktemp -d); trap 'rm -rf $TD' EXIT; mkdir -p $TD/agf; TH=()
for L in lab27s8 rs1k2 cs3 fcr1g17; do
  mkdir -p $TD/$L; ln -sf ${DIR[$L]}/*__s*.jsonl $TD/$L/; TH+=("$L=$TD/$L/*.jsonl")
  TITLE="# $L on T1pub held-out, fixed stack (4 problems), seeds 0-20, B 40, stored episodes" $PY -I $S5/readout_s5.py $TD/$L $PF $OUT/readout_${L}_T1pub && echo "TABLE $OUT/readout_${L}_T1pub.md" || rc=1
done
for P in "lab27s8 cs3" "rs1k2 cs3" "rs1k2 lab27s8" "fcr1g17 lab27s8" "fcr1g17 rs1k2"; do
  set -- $P
  A=$2 B=$1 TITLE="# $1 minus $2 on T1pub held-out, fixed stack (4 problems), seeds 0-20" $PY -I $S5/pair_s5.py $OUT/readout_$2_T1pub.json $OUT/readout_$1_T1pub.json $OUT/pair_$1_$2_T1pub \
    && echo "TABLE $OUT/pair_$1_$2_T1pub.md" || rc=1
  ( source $WO/dopt/solvers/env.sh; source $WO/dopt/solvers/env_pinned.sh
    export DOPT_CODE=$H PYTHONPATH=$X:$S5:$S4:$H:$SEED3 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 DOPT_AGFEAS=$R9/lab27/t1w/stack/agfeas AGF_TMP=$TD/agf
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
python3 ~/rs1_genread/think_heldout.py "${TH[@]}" > $OUT/think_T1pub.txt && echo "TABLE $OUT/think_T1pub.txt" || rc=1
exit $rc
