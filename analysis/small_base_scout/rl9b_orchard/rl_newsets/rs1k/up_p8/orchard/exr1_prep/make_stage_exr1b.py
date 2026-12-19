"""Writes stages/98n_exr1b_9b.sh (as exr1_prep/98n_exr1b_9b.sh.staged) from exr1_prep/run_98n_exr1.sh (read, never changed):
the same run dir $R9/exr1 resumed from its last checkpoint with impl_exr1b (uncapped fin_t2cd), config b1_9b_exr1b, mode
gpg_mix1_exr1b, after 98n_exr1_9b ended by STOP_REQUEST (the 98l_txr1e entry rule)."""
R9 = "/project/community/wxu2/dopt_b1_9b"
t = open(f"{R9}/exr1_prep/run_98n_exr1.sh").read()


def rep(a, b, n=1):
    global t
    assert t.count(a) == n, (a, t.count(a))
    t = t.replace(a, b)


head = """#!/bin/bash
# 98n_exr1b_9b: exr1 resumed with impl_exr1b (coordinator 12-19 07:55): fin_t2cd without the 40-call cap (a full sweep
# without acceptance ends a run; safety bound 700 calls = finn's largest count on cs3's final T2pub designs; a run that
# reaches it is not valued), own cache exr1/t2cd_cache_b, progress mode gpg_mix1_exr1b (windows count from the first update
# under impl_exr1b), K_T2pub recomputed by the update-1 rule into exr1/k_table_exr1b.json at that update. Draw, T3, T4,
# replay, stop rules, 98o unchanged. The same run $R9/exr1 continues from its last checkpoint.
# Entry: after 98n_exr1_9b has ended with rc 0 (stages/98n_exr1_9b.done); otherwise nothing to do, exit 0.
#   - 98n_exr1 ended by exr1/STOP_REQUEST (DONE and STOP_REQUEST present): both moved aside to DONE.98n_exr1 and
#     STOP_REQUEST.98n_exr1, a LOG.txt line says so, and the run resumes here
#   - 98n_exr1 ended by its own rule (DONE without STOP_REQUEST): nothing to do, exit 0
#   - a rerun of this stage (chain USR1, rc 75): DONE.98n_exr1 present, DONE absent: resume from the last checkpoint
# Below: exr1_prep/run_98n_exr1.sh's body with IMPL=impl_exr1b, ME=98n_exr1b_9b (built by exr1_prep/make_stage_exr1b.py).
"""
rep("#!/bin/bash\n", head)
rep("IMPL=$R9/impl_exr1\n", "IMPL=$R9/impl_exr1b\n")
rep("ME=98n_exr1_9b\n", "ME=98n_exr1b_9b\n")
rep('[ -f $RUN/DONE ] && { log "$RUN/DONE exists (exr1 ended by its own rule): nothing to do"; exit 0; }\n',
    '[ -e $CHAIN_DIR/stages/98n_exr1_9b.done ] || { log "stage 98n_exr1_9b has not ended with rc 0: nothing to resume"; exit 0; }\n'
    'if [ -f $RUN/DONE ] && [ -f $RUN/STOP_REQUEST ] && [ ! -e $RUN/DONE.98n_exr1 ]; then\n'
    '  mv $RUN/STOP_REQUEST $RUN/STOP_REQUEST.98n_exr1 && mv $RUN/DONE $RUN/DONE.98n_exr1 \\\n'
    '    || { log "ABORT: could not move 98n\'s STOP_REQUEST / DONE aside"; exit 3; }\n'
    '  echo "$(date \'+%F %T\') [b1] 98n_exr1_9b ended by STOP_REQUEST for the impl change (uncapped fin_t2cd, coordinator 12-19 07:55); resumed by 98n_exr1b_9b with impl_exr1b from step $(cat $RUN/ckpt_gpg/latest_checkpointed_iteration.txt 2>/dev/null || echo 0)" >> $RUN/LOG.txt\n'
    '  log "98n_exr1 ended by STOP_REQUEST: DONE and STOP_REQUEST moved aside (*.98n_exr1); resuming with $IMPL"\n'
    'fi\n'
    '[ -f $RUN/DONE ] && { log "$RUN/DONE exists (exr1 ended by its own rule): nothing to do"; exit 0; }\n'
    '[ -e $RUN/DONE.98n_exr1 ] || { log "exr1 was not stopped by STOP_REQUEST for the impl change: nothing to resume"; exit 0; }\n'
    '[ -s $RUN/ckpt_gpg/latest_checkpointed_iteration.txt ] || { log "ABORT: a resume needs a checkpoint"; exit 3; }\n')
rep("Y=$IMPL/configs/b1_9b_exr1.yaml\n", "Y=$IMPL/configs/b1_9b_exr1b.yaml\n")
rep("&& grep -q '^  exr1: true' $Y ", "&& grep -q '^  exr1: true' $Y && grep -q '^  exr1b: true' $Y && grep -q 't2cd_cache_b ' $Y ")
rep("grep -q '^    ppo_mini_batch_size: 288 ' $Y", "grep -q '^    ppo_mini_batch_size: 287 ' $Y")
rep("mini-batch 288", "mini-batch 287")
rep("mkdir -p $RUN/checks $RUN/logs $RUN/fin_cache $RUN/fin_cache_t3 $RUN/op1p_cache $RUN/t2cd_cache\n",
    "mkdir -p $RUN/checks $RUN/logs $RUN/fin_cache $RUN/fin_cache_t3 $RUN/op1p_cache $RUN/t2cd_cache_b\n")
rep("$RUN/op1p_cache $RUN/t2cd_cache -name", "$RUN/op1p_cache $RUN/t2cd_cache_b -name")
rep("DOPT_B1_9B_CONFIG_NAME=b1_9b_exr1 DOPT_B1_PR_WINDOW=6 DOPT_B1_PR_MODE=gpg_mix1_exr1 ",
    "DOPT_B1_9B_CONFIG_NAME=b1_9b_exr1b DOPT_B1_PR_WINDOW=6 DOPT_B1_PR_MODE=gpg_mix1_exr1b ")
rep("C0=0\n", "# the first checkpoint under impl_exr1b is the one after this step (written once)\n"
    "[ -s $RUN/EXR1B_FROM_STEP ] || cat $RUN/ckpt_gpg/latest_checkpointed_iteration.txt > $RUN/EXR1B_FROM_STEP\n"
    "C0=$(tr -dc 0-9 < $RUN/EXR1B_FROM_STEP)\n")
rep("x.get('mode') == 'gpg_mix1_exr1' and", "x.get('mode') == 'gpg_mix1_exr1b' and")
rep("(progress.jsonl, mode gpg_mix1_exr1, one per step)", "(progress.jsonl, mode gpg_mix1_exr1b, one per step)")
rep("$RUN/phase_times_exr1.txt", "$RUN/phase_times_exr1b.txt", t.count("$RUN/phase_times_exr1.txt"))
rep("$RUN/phase_times_exr1.tmp", "$RUN/phase_times_exr1b.tmp", t.count("$RUN/phase_times_exr1.tmp"))
rep("(first of exr1)", "(first under impl_exr1b)")
open(f"{R9}/exr1_prep/98n_exr1b_9b.sh.staged", "w").write(t)
left = [l for l in t.splitlines() if ("gpg_mix1_exr1'" in l or "b1_9b_exr1.yaml" in l or "impl_exr1\n" in l)]
print("ok", len(t.splitlines()), "lines; leftovers", left)
