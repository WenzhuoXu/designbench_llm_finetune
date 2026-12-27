#!/bin/bash
# code check of tlc17b_ek's tables: stored fcr1g17 in the arm's place, seeds 0-2 copied under the labels 3..17 in a temporary folder of /tmp
R=/project/community/wxu2/dopt_b1_9b; cd $R || exit 1
T=$(mktemp -d /tmp/chk_ek.XXXXXX) || exit 1
for r in fcr1g17 cs3; do
  mkdir -p $T/refs/T1pub/$r; cp tlc17b_refs/T1pub/$r/*__s[0-2].jsonl $T/refs/T1pub/$r/
  python3 -c "
import glob, json, sys
for f in glob.glob(sys.argv[1] + '/*__s[0-2].jsonl'):
    L = open(f).read().splitlines(); h = json.loads(L[0])
    for k in range(int(f[-7]) + 3, 18, 3):
        h['seed'] = k; open(f[:-7] + str(k) + '.jsonl', 'w').write('\n'.join([json.dumps(h)] + L[1:]) + '\n')" $T/refs/T1pub/$r
done
mkdir -p $T/meas/runs/sft/episodes_T1pub; ln -s $T/refs/T1pub/fcr1g17 $T/meas/runs/sft/episodes_T1pub/arm
cp -r tlc17b_ek $T/ek; sed -i "s#$R/tlc17b_refs#$T/refs#" $T/ek/REFS_tlc17b.env; sed -i "s#IK=\$R9/tlc17b_ek#IK=$T/ek#" $T/ek/readouts_tlc17b.sh
for k in 15 18; do
  echo "=== K $k"; echo $k > $T/ek/T1PUB_SEEDS
  MS=$T/meas ARM=arm N=0 OUT=$T/out$k FAMS=T1pub bash $T/ek/readouts_tlc17b.sh > $T/log 2>&1; echo "rc $?"
  grep -E "not written|skipped|Error|episodes" $T/log | grep -v "^| \|^Episodes" | sed "s#$T/##g; s#$R/##g" | cut -c1-140; grep -c ^TABLE $T/log
  O=$T/out$k; head -1 $O/pair3_tlc17b_vs_cs3_T1pub.md; grep -h "mean over seeds" $O/pair3_tlc17b_vs_cs3_T1pub.md $O/pair3_tlc17b_vs_cs3_T1pub_s0-2.md
  tail -2 $O/pair3_tlc17b_vs_cs3_T1pub.md; grep "^==" $O/think_T1pub.txt | cut -c1-60
done
echo "temporary folder $T"
