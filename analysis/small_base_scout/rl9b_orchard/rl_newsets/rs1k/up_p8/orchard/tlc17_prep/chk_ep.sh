#!/bin/bash
# chk_ep.sh: the corrected retry loop with a stand-in client on copied stored episodes (T3), and the completeness lines of the readouts and a8; work in $T only
set -uo pipefail
R9=/project/community/wxu2/dopt_b1_9b; T=$(mktemp -d /tmp/chk_ep.XXXX); mkdir -p $T/ck $T/merged $T/m; cp $R9/tlc17b_ek/* $T/ck/
echo '{"adapter_sha1":"0123456789abcdef","r":64,"lora_alpha":64}' > $T/merged/MERGE.json
SRC=$R9/fcr1_eval/meas/runs/sft/episodes_T3/fcr1_qwen35_9b_g17
cat > $T/client.sh <<'C'
#!/bin/bash
# stand-in for `python -m dopt.cli llm`: copies the stored episodes; s1 of the first problem fails $NFAIL times
T=$1 SRC=$2; O=$T/m/runs/sft/episodes_T3/x_g1; mkdir -p $O; echo run >> $T/runs.txt; n=$(wc -l < $T/runs.txt)
cp -n $SRC/*.jsonl $O/; f=$(ls $SRC/*__s1.jsonl | head -1); b=$(basename $f)
if [ $n -le $NFAIL ]; then { head -1 $f; echo '{"type": "footer", "failed": "harness exception: stand-in\nTimeoutError: stand-in", "score": null}'; } > $O/$b; else cp $f $O/$b; fi
C
chmod +x $T/client.sh
sed -e "s#^log \"\$ARM_LABEL measurement.*#:#" -e 's/sleep 60/sleep 1/' -e "s#\$HPY -m dopt.cli llm --problems.*#$T/client.sh $T $SRC \\\\#" -e 's/-m dopt.cli verify/-c pass/; s/-m dopt.cli score/-c pass/; s/-m dopt.solver_check/-c pass/' \
  -e '/^for U in/,/^done/d' $T/ck/measure_orch_tlc17b.sh > $T/ck/m.sh
for NF in 1 2; do
  rm -rf $T/m $T/runs.txt; mkdir -p $T/m
  NFAIL=$NF N=t M=$T/m MERGED=$T/merged URLS=http://none/v1 CONC=30 SEED_PHASES=3 ARMS=sft FAMS=T3 NO_BACKUP=1 PF_T3=$R9/rs1_prep/heldout/T3.jsonl ORCH_TMP=$T \
    ARM_METHOD=x_g1 ARM_TAG=t ARM_ON=t ARM_CKPT=t ARM_LABEL=t timeout 100 bash $T/ck/m.sh > $T/out 2>&1; rc=$?
  echo "--- fails $NF time(s): rc=$rc, client runs $(wc -l < $T/runs.txt)"; grep -v problems: $T/out | tail -8 | cut -c1-300; cat $T/m/STOPPED.txt 2>/dev/null
done
rm -rf $T
