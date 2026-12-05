"""measure_q4.sh = drc code_r3/dopt9b_measure_r3.sh with the Qwen4 arm in place of the round-3 SFT arm.
Each change replaces one whole line found by its unique prefix (asserted), or one exact substring.
usage: python make_measure_q4.py <measure_r3.sh> <measure_q4.sh>"""
import sys
src, dst = sys.argv[1], sys.argv[2]
L = open(src).read().split("\n")


def line(prefix, new):
    hits = [i for i, x in enumerate(L) if x.lstrip().startswith(prefix)]
    assert len(hits) == 1, (prefix, hits)
    ind = L[hits[0]][: len(L[hits[0]]) - len(L[hits[0]].lstrip())]
    L[hits[0]] = "\n".join(ind + n for n in new.split("\n"))


HEADER = """# QWEN4 BASE (coordinator 12-05 afternoon, owner-approved): Qwen/Qwen4-35B-A3B-FP8 @ 4d35041f, base, thinking on
# (reasoning_effort unset = the template's default "high"), on the same 40 v4 heldout problems, seed 0, B 40, format v2,
# think budget 8,000 with forced close, answer cap 1,024, k_recent 3, max-model-len 131072. Derived from
# dopt9b_measure_r3.sh. Changes: the harness is repo_q4 (55159df's dopt + two env switches, Q4_PATCH.txt):
# DOPT_TRUST_REMOTE_CODE=1 renders with Qwen4's reference tokenizer (tiktoken; transformers' import scan is satisfied by
# an xgrammar stub in $Q/pylib), DOPT_CLOSE_TEXT='</think>' (Qwen4's template closes thinking with '</think>' right
# after the reasoning; the Qwen3.x form is '\\n</think>\\n\\n'). Sampling: the Qwen4 card's thinking mode (T 1.0,
# top-p .95, top-k 20, presence 0). One arm (q4, method base_qwen4_35b_a3b); the table re-scores it with the round-3,
# round-2, round-1, base-9B and base-27B arms and pairs Qwen4 against base 27B, round-3 9B and base 9B.
# (Round-3 header below.)"""
assert L[0] == "#!/bin/bash"
L[1:1] = HEADER.split("\n")
line("W=/home/wxu/dopt_9b; M=${M:-$W/meas_r3}",
     "W=/home/wxu/dopt_9b; Q=/storage/wxu/qwen4; M=${M:-$Q/meas_q4}; M1=$W/meas; M2=$W/meas_r2; M3=$W/meas_r3   # M3: round-3 arm")
line("H=$W/repo_meas", "H=$Q/repo_q4                                    # 55159df's dopt + DOPT_TRUST_REMOTE_CODE / DOPT_CLOSE_TEXT")
line("MODEL=$W/hf/hub/models--Qwen--Qwen3.5-9B",
     "MODEL=/storage/wxu/huggingface/hub/models--Qwen--Qwen4-35B-A3B-FP8/snapshots/4d35041fcd017a5608bd83bb65388757919d029c")
line("ADAPTER=${ADAPTER:-$W/run3/final}", "ADAPTER=none")
line("BASE_NAME=${BASE_NAME:-base}; SFT_NAME=", "BASE_NAME=${BASE_NAME:-qwen4}; SFT_NAME=$BASE_NAME")
line('ARMS=${ARMS:-"sft"}', 'ARMS=${ARMS:-"q4"}')
line('SAMPLING="--temperature 1.0 --top-p 0.95 --top-k 20 --presence-penalty 1.5"',
     'SAMPLING="--temperature 1.0 --top-p 0.95 --top-k 20"   # Qwen4 card, thinking mode (presence 0, min-p 0)')
line("[ -f $ADAPTER/adapter_config.json ]", "[ -f $MODEL/tokenization_qwen4.py ] || { log \"ABORT: Qwen4 snapshot $MODEL missing\"; exit 4; }")
line("export DOPT_CODE=$H; source $SOLV/env.sh; source $SOLV/env_pinned.sh",
     "export DOPT_CODE=$H; source $SOLV/env.sh; source $SOLV/env_pinned.sh\n"
     "export DOPT_CODE=$H PYTHONPATH=$H:$Q/pylib DOPT_TRUST_REMOTE_CODE=1 DOPT_CLOSE_TEXT='</think>'")
line("ASHA=$(sha1sum < $ADAPTER/adapter_model.safetensors", "ASHA=none")
line("RANK=$($HPY -c", "RANK=none")
line('log "9B measurement: endpoint(s)',
     'log "Qwen4 base measurement: endpoint(s) $(echo $URLS | sed \'s#https\\?://\\([^/]*\\).*#\\1#g\') serve $BASE_NAME; '
     'tokenizer $MODEL (reference, trust_remote_code); close text $(printf %q "$DOPT_CLOSE_TEXT"); arms $ARMS; families $FAMS; CONC $CONC"')
line("arm_model() {", "arm_model() { echo $BASE_NAME; }")
line("arm_method() {", "arm_method() { echo base_qwen4_35b_a3b; }")
line("arm_actor() {", 'arm_actor() { echo "Qwen/Qwen4-35B-A3B-FP8@4d35041f"; }')
line("arm_ckpt() {", 'arm_ckpt() { echo "base"; }')
line("[ -d $M/runs/sft/episodes_$F ] && EP+=",
     "[ -d $M/runs/q4/episodes_$F ] && EP+=(--episodes $M/runs/q4/episodes_$F)             # Qwen4\n"
     "[ -d $M3/runs/sft/episodes_$F ] && EP+=(--episodes $M3/runs/sft/episodes_$F)          # round 3")
t = "\n".join(L)


def sub(old, new, n=1):
    global t
    assert t.count(old) == n, (old, t.count(old))
    t = t.replace(old, new)


sub("--pair cs3_qwen35_9b:base_qwen35_9b --pair cs3_qwen35_9b:cs2_qwen35_9b --pair cs3_qwen35_9b:cs1_qwen35_9b "
    "--pair cs2_qwen35_9b:base_qwen35_9b --pair cs1_qwen35_9b:base_qwen35_9b --pair base_qwen38:cs3_qwen35_9b "
    "--pair base_qwen38:cs2_qwen35_9b",
    "--pair base_qwen4_35b_a3b:base_qwen38 --pair base_qwen4_35b_a3b:cs3_qwen35_9b --pair base_qwen4_35b_a3b:base_qwen35_9b "
    "--pair base_qwen38:cs3_qwen35_9b --pair cs3_qwen35_9b:base_qwen35_9b")
sub('--arm cs3_qwen35_9b="SFT 9B round 3 (cs3)"',
    '--arm base_qwen4_35b_a3b="base Qwen4-35B-A3B (FP8)" --arm cs3_qwen35_9b="SFT 9B round 3 (cs3)"')
sub("--ref base_qwen35_9b", "--ref base_qwen38")
sub("drc/home/dopt_9b/meas_r3", "drc/storage/qwen4/meas_q4", 4)
open(dst, "w").write(t)
print("ok", dst)
