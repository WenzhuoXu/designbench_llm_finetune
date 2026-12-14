#!/bin/bash
# Installs rs1's held-out measurement (chain stage 88) on Orchard. Run on the login node from the upload directory
# (rs1_prep/up_eval): bash install_eval_rs1.sh. Only new files are written (rs1_prep/..., stages/88_evalrs1_9b.sh by temp
# name + mv); the lab27 and rl9beval directories are only read. Nothing a running stage reads is touched.
set -euo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; P=$R9/rs1_prep; ST=$W/dopt_sft/stages
UP=$(cd "$(dirname "$0")" && pwd)
S5=$R9/lab27/step5; S6=$R9/lab27/step6; DW=$R9/rl9beval_orch/drc
for f in $UP/*.sh $UP/START.env.*; do grep -q $'\r' "$f" && sed -i 's/\r$//' "$f"; done
for f in 88_evalrs1_9b.sh 86_zrs1start_9b.sh eval_rs1.sh readouts_rs1.sh make_measure_rs1.sh write_start.sh; do bash -n $UP/$f; done
[ -d $R9/harness_rs1 ] && [ -s $P/SPEC.env ] || { echo "ABORT: install_rs1.sh has not run ($R9/harness_rs1, $P/SPEC.env)"; exit 2; }
for f in $S5/readout_s5.py $S5/pair_s5.py $S5/pair3_fam.py $R9/lab27/step4/t4pair3.py $R9/lab27/step4/t4pair.py \
         $DW/rl9beval/src/convert_verl_lora.py $DW/rl9beval/src/merge_sft_adapter.py $DW/rl9beval/seed3/readout_seed3.py; do
  [ -s $f ] || { echo "ABORT: $f missing"; exit 2; }
done
# held-out problem files (copies; the md5 list is checked by the stage)
mkdir -p $P/heldout
put() { [ -s $2 ] && cmp -s $1 $2 && return 0; cp $1 $2.tmp && mv $2.tmp $2; }
put $S6/data/T1pub_heldout_0e77b22a.jsonl $P/heldout/T1pub.jsonl
put $S5/data/T4_v42_heldout_final.jsonl $P/heldout/T4.jsonl
# T3: the held-out file of record since 12-13 (coordinator 21:2x): trace dopt/data/families/v4.1/T3/heldout_ref20261213.jsonl,
# md5 3616ee6f (the same ten problems with re-issued `better` references), copied from trace to rs1_prep/t3ref by md5
T3F=$P/t3ref/heldout_ref20261213.jsonl
[ "$(md5sum < $T3F | cut -c1-8)" = 3616ee6f ] || { echo "ABORT: $T3F md5 is not 3616ee6f"; exit 3; }
python3 -c "
import json, sys
ids = [[json.loads(l)['problem_id'] for l in open(f) if l.strip()] for f in sys.argv[1:3]]
sys.exit(0 if sorted(ids[0]) == sorted(ids[1]) and len(set(ids[0])) == 10 else f'ABORT: T3 problems differ from the old held-out file: {ids}')" $T3F $DW/meas/data/v4.1/T3/heldout.jsonl
put $T3F $P/heldout/T3.jsonl
[ "$(md5sum < $P/heldout/T1pub.jsonl | cut -c1-8)" = 0e77b22a ] || { echo "ABORT: T1pub held-out md5 is not 0e77b22a"; exit 3; }
[ "$(wc -l < $P/heldout/T1pub.jsonl)" -eq 4 ] && [ "$(wc -l < $P/heldout/T4.jsonl)" -eq 10 ] && [ "$(wc -l < $P/heldout/T3.jsonl)" -eq 10 ] \
  || { echo "ABORT: held-out files are not 4 / 10 / 10 problems"; exit 3; }
(cd $P/heldout && md5sum T1pub.jsonl T4.jsonl T3.jsonl) > $P/HELDOUT.md5.tmp && mv $P/HELDOUT.md5.tmp $P/HELDOUT.md5
# cs3's stored held-out episodes (copies): T1pub drc j3525, T4 v4.2 final as stage 83 paired it, T3 seeds 0-2
ref() {   # SRC_DIR FAMILY N
  local d=$P/start_ref/cs3/$2
  [ "$(ls $1/*.jsonl | wc -l)" -eq $3 ] || { echo "ABORT: $1 holds $(ls $1/*.jsonl | wc -l) episodes, $3 expected"; exit 3; }
  if [ "$(ls $d/*.jsonl 2>/dev/null | wc -l)" -ne $3 ]; then rm -rf $d.tmp; mkdir -p $d.tmp && cp $1/*.jsonl $d.tmp/ && rm -rf $d && mv $d.tmp $d; fi
}
mkdir -p $P/start_ref/cs3
ref $S6/cs3_ref/T1pub T1pub 12
ref $S5/work/meas/cs3_T4_final T4 30
ref $DW/rl9beval/meas_cs3_s12/runs/sft/episodes_T3/cs3_qwen35_9b T3 30
(cd $P/start_ref/cs3 && find . -name '*.jsonl' | sort | xargs md5sum) > $P/start_ref/cs3.MD5SUMS
# every held-out problem has its three cs3 episodes
for F in T1pub T4 T3; do
  python3 -c "
import json, os, sys
d, pf = sys.argv[1], sys.argv[2]
miss = [f'{json.loads(l)[\"problem_id\"]}__s{k}' for l in open(pf) if l.strip() for k in (0, 1, 2)
        if not os.path.exists(os.path.join(d, f'{json.loads(l)[\"problem_id\"]}__s{k}.jsonl'))]
sys.exit(f'ABORT: cs3 episodes missing in {d}: {miss}' if miss else 0)" $P/start_ref/cs3/$F $P/heldout/$F.jsonl
done
# the measurement copy, the scripts, the start files
bash $UP/make_measure_rs1.sh
for f in eval_rs1.sh readouts_rs1.sh write_start.sh start_rule.py START.env.cs3 START.env.step6; do cp $UP/$f $P/$f.tmp && mv $P/$f.tmp $P/$f; done
(cd $P && md5sum eval_rs1.sh readouts_rs1.sh measure_orch_rs1.sh) > $P/MD5SUMS_eval.tmp && mv $P/MD5SUMS_eval.tmp $P/MD5SUMS_eval
cp $UP/88_evalrs1_9b.sh $ST/.88_evalrs1_9b.sh.tmp && mv $ST/.88_evalrs1_9b.sh.tmp $ST/88_evalrs1_9b.sh
# the start-model stage (between 86 and 87): only while START.env is not written and stage 86 has no end marker
if [ ! -e $P/START.env ] && [ ! -e $ST/86_zrs1start_9b.done ]; then
  cp $UP/86_zrs1start_9b.sh $ST/.86_zrs1start_9b.sh.tmp && mv $ST/.86_zrs1start_9b.sh.tmp $ST/86_zrs1start_9b.sh
  echo "installed: $ST/86_zrs1start_9b.sh (md5 $(md5sum < $ST/86_zrs1start_9b.sh | cut -c1-8))"
fi
echo "installed: $ST/88_evalrs1_9b.sh (md5 $(md5sum < $ST/88_evalrs1_9b.sh | cut -c1-8)); held-out $(cut -c1-8 $P/HELDOUT.md5 | tr '\n' ' '); cs3 episodes $(ls $P/start_ref/cs3/*/*.jsonl | wc -l)"
