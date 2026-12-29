#!/bin/bash
# two_clients.sh: the two measurement clients of eval_d1.sh (its own functions and block, cut from the installed file) with a stand-in client and server.
# Cases: both finish; TERM while both run; the held-out client fails with 7 while the second still runs.
E=/project/community/wxu2/dopt_b1_9b/d2u_ek/eval_d1.sh; T=$(mktemp -d); cd $T
cat > stub.sh <<'S'
#!/bin/bash
d=$M/runs/sft/episodes_T4/$ARM_METHOD; mkdir -p $d
echo "$FAMS seeds $SEEDS_T4 conc $CONC_T4 pf $PF_T4 label $ARM_LABEL" > $M/ran.txt
case $M in *meas_tr24) sleep ${T24:-6} & ;; *) sleep ${THO:-3} & ;; esac
SL=$!; trap 'kill $SL; echo termed >> $M/ran.txt; exit 143' TERM; wait $SL
case $M in *meas_tr24) for i in $(seq 72); do touch $d/b$i.jsonl; done ;; *) if [ -n "$FAILHO" ]; then echo "T4: failed twice" > $M/STOPPED.txt; exit 7; fi ;; esac
exit 0
S
cat > case.sh <<'S'
#!/bin/bash
set -uo pipefail
E=$1; C=$2; mkdir -p $C; EVD=$PWD/$C; MS=$EVD/meas; MTR=$EVD/meas_tr24; TR24=/x/T4train24_run.jsonl; ORCH_TMP=$EVD/tmp; mkdir -p $ORCH_TMP; CHAIN_DIR=$EVD
MEAS=$PWD/stub.sh; PYHOME=""; CONC=30; T1K=21; P=/p; T1PF=/t1; T2PF=/t2; SPEC=/spec; FAMS="T4 T1pub T3 T2pub"; ARM=armx; N=40; START_NAME=s; START_MODEL=/m; RUN=/r; WO=/w; URLS=u; TERMD=0
trap 'TERMD=1' TERM
log() { echo "$(date +%T) $*"; }
eval "$(sed -n '/^SPS=()/,/^trap .stop_all/p' $E)"
eval "$(sed -n '/^measure() {/,/^}/p' $E)"
setsid sleep 300 & SPS=($!)
eval "$(sed -n '/^  TRP=""$/,/^  \[ \$RC -eq 0 \]/p' $E)"
touch $MS/EVAL_DONE; echo END
S
echo "== both finish"; bash case.sh $E ok; echo "rc $?"; cat ok/meas/ran.txt ok/meas_tr24/ran.txt; ls ok/meas/EVAL_DONE ok/meas_tr24/EVAL_DONE
echo "== TERM"; T24=200 THO=200 bash case.sh $E term & p=$!; sleep 4; kill -TERM $p; wait $p; echo "rc $?"; cat term/meas/ran.txt term/meas_tr24/ran.txt; ls term/*/EVAL_DONE
echo "== held-out client fails"; T24=200 FAILHO=1 bash case.sh $E fail; echo "rc $?"; cat fail/meas_tr24/ran.txt fail/LOG.txt; ls fail/*/EVAL_DONE
echo "== left over"; pgrep -u $(id -u) -f "$T/stub.sh|sleep 200|sleep 300" | wc -l
