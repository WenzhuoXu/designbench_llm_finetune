#!/bin/bash
# tables_t1pubo.sh "LINES": each line's readout and feasible counts, fcr1g17 - cs3 (and tlc17b - each when it was measured), seeds 0-20. Reads episodes only.
set -uo pipefail
WO=/project/community/wxu2; R9=$WO/dopt_b1_9b; X=$R9/t1pubo; E=${T1PUBO_EPS:-$R9/t1pubo_eval}; OUT=${T1PUBO_TAB:-$E/tables}; S5=$R9/lab27/step5; S4=$R9/lab27/step4
H=$R9/harness_t1opw; SEED3=$R9/rl9beval_orch/drc/rl9beval/seed3; PF=${T1PUBO_PF:-$R9/t1op_prep/heldout/T1pub_t1op.jsonl}; PY=$WO/envs/kshot/bin/python
declare -A N=([tlc17b]=tlc17b_qwen35_9b_g112 [fcr1g17]=fcr1_qwen35_9b_g17 [cs3]=cs3_qwen35_9b)
dir() { echo $E/meas_$1/runs/sft/episodes_T1pub/${N[$1]}; }
rc=0; mkdir -p $OUT; TD=$(mktemp -d); trap 'rm -rf $TD' EXIT; mkdir -p $TD/agf; TH=()
for L in $1; do
  mkdir -p $TD/$L; ln -sf $(dir $L)/*__s*.jsonl $TD/$L/; TH+=("$L=$TD/$L/*.jsonl")
  TITLE="# $L on T1pub held-out, t1op interface (4 problems), seeds 0-20, B 40, stored episodes" $PY -I $S5/readout_s5.py $TD/$L $PF $OUT/readout_${L}_T1pub && echo "TABLE $OUT/readout_${L}_T1pub.md" || rc=1
done
for P in "tlc17b fcr1g17" "tlc17b cs3" "fcr1g17 cs3"; do
  set -- "$1" $P; case " $1 " in *" $2 "*) ;; *) continue ;; esac
  A=$3 B=$2 TITLE="# $2 minus $3 on T1pub held-out, t1op interface (4 problems), seeds 0-20" $PY -I $S5/pair_s5.py $OUT/readout_$3_T1pub.json $OUT/readout_$2_T1pub.json $OUT/pair_$2_$3_T1pub \
    && echo "TABLE $OUT/pair_$2_$3_T1pub.md" || rc=1
  ( source $WO/dopt/solvers/env.sh; source $WO/dopt/solvers/env_pinned.sh
    export DOPT_CODE=$H PYTHONPATH=$X:$S5:$S4:$H:$SEED3 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 DOPT_AGFEAS=$R9/lab27/t1opw/stack/agfeas AGF_TMP=$TD/agf
    $DOPT_PY $X/pair3_fam_k.py --seeds $(seq -s, 0 20) --family T1pub --ref "$(dir $3)/*__s{k}.jsonl" --ref-name $3 --arm "$2=$(dir $2)/*__s{k}.jsonl" --problems $PF --out $OUT/pair3_$2_vs_$3_T1pub ) \
    && echo "TABLE $OUT/pair3_$2_vs_$3_T1pub.md" || rc=1
  $PY -I - $OUT/pair3_$2_vs_$3_T1pub.json $2 $3 <<'PY' || rc=1
import json, sys
d = json.load(open(sys.argv[1])); a, r = sys.argv[2:4]
c = d["pairs"][a]["cells"]; c = c.get("all") or c[next(iter(c))]
print("PAIR %s - %s:" % (a, r), "; ".join("%s %+.4f (%.4f; %.4f)" % (n, c[k]["mean"], c[k]["se_problems"], c[k]["se_seeds"]) for n, k in (("total", "d"), ("(a)", "a"), ("(b)", "b"))),
      "| S_40", {k: round(v["S_B"], 4) for k, v in d["lines"].items()}, "| feasible", {k: v["feasible_by_problem"] for k, v in d["lines"].items()})
PY
done
python3 ~/rs1_genread/think_heldout.py "${TH[@]}" > $OUT/think_T1pub.txt && echo "TABLE $OUT/think_T1pub.txt" || rc=1
exit $rc
