"""Writes stages/98p_fcr1b_9b.sh from fcr1_prep/run_98p_fcr1.sh (read, never changed): the same run dir $R9/fcr1 with
impl_fcr1b (reward fcr1x pays w(c_feas) q_join, S_40's term, span .5 .. 1.0), after 98p_fcr1_9b ended by STOP_REQUEST (the
98n_exr1b entry rule). Usage: python make_stage_fcr1b.py SRC OUT"""
import sys
t = open(sys.argv[1], encoding="utf-8").read().replace("\r", "")


def rep(a, b, n=1):
    global t
    assert t.count(a) == n, (a[:80], t.count(a))
    t = t.replace(a, b)


head = """#!/bin/bash
# 98p_fcr1b_9b: fcr1 resumed with impl_fcr1b (path stage 9; build fix 12-20 10:00): reward fcr1x of T1pub|repair and
# T3|repair pays w(c_feas) q_join(F(d_feas)), dopt.score.q_of's own q = 0.5 + 0.5 f, i.e. S_40's per-call term with the
# spec's 0.5 .. 1.0 span (STAGE9_GEMINI.md 3.3 C 2); impl_fcr1 wrote w (0.5 + 0.5 q_join), span .75 .. 1.0. Nothing else
# changed (impl_fcr1b = impl_fcr1 byte for byte except dopt_rl/reward.py and MD5SUMS). Same run $R9/fcr1, config, draw,
# mode gpg_mix1_fcr1, stop rules and 98q.
# Entry: after 98p_fcr1_9b has ended with rc 0 (stages/98p_fcr1_9b.done); otherwise nothing to do, exit 0.
#   - 98p_fcr1 ended by fcr1/STOP_REQUEST (DONE and STOP_REQUEST present): both moved aside to DONE.98p_fcr1 and
#     STOP_REQUEST.98p_fcr1, a LOG.txt line says so, and the run resumes here (from its last checkpoint, or from the
#     start when impl_fcr1 checkpointed none)
#   - 98p_fcr1 ended by its own rule (DONE without STOP_REQUEST): nothing to do, exit 0
#   - a rerun of this stage (chain USR1, rc 75): DONE.98p_fcr1 present, DONE absent: resume from the last checkpoint
# Below: fcr1_prep/run_98p_fcr1.sh's body with IMPL=impl_fcr1b, ME=98p_fcr1b_9b (built by fcr1_prep/make_stage_fcr1b.py).
"""
rep("#!/bin/bash\n", head)
rep("IMPL=$R9/impl_fcr1\n", "IMPL=$R9/impl_fcr1b\n")
rep("ME=98p_fcr1_9b\n", "ME=98p_fcr1b_9b\n")
rep('[ -f $RUN/DONE ] && { log "$RUN/DONE exists (fcr1 ended by its own rule): nothing to do"; exit 0; }\n',
    '[ -e $CHAIN_DIR/stages/98p_fcr1_9b.done ] || { log "stage 98p_fcr1_9b has not ended with rc 0: nothing to resume"; exit 0; }\n'
    'if [ -f $RUN/DONE ] && [ -f $RUN/STOP_REQUEST ] && [ ! -e $RUN/DONE.98p_fcr1 ]; then\n'
    '  mv $RUN/STOP_REQUEST $RUN/STOP_REQUEST.98p_fcr1 && mv $RUN/DONE $RUN/DONE.98p_fcr1 \\\n'
    '    || { log "ABORT: could not move 98p\'s STOP_REQUEST / DONE aside"; exit 3; }\n'
    '  echo "$(date \'+%F %T\') [b1] 98p_fcr1_9b ended by STOP_REQUEST for the reward fix (fcr1x pays w q_join); resumed by 98p_fcr1b_9b with impl_fcr1b from step $(cat $RUN/ckpt_gpg/latest_checkpointed_iteration.txt 2>/dev/null || echo 0)" >> $RUN/LOG.txt\n'
    '  log "98p_fcr1 ended by STOP_REQUEST: DONE and STOP_REQUEST moved aside (*.98p_fcr1); resuming with $IMPL"\n'
    '  if [ ! -s $RUN/ckpt_gpg/latest_checkpointed_iteration.txt ]; then   # no update under impl_fcr1: nothing of its rollout carries over\n'
    '    for f in rollout_cache adv_scale.json progress.jsonl exr1_replay fallback trigger.json; do [ -e $RUN/$f ] && mv $RUN/$f $RUN/$f.98p_fcr1; done\n'
    '    log "impl_fcr1 checkpointed no update: its rollout cache, adv_scale.json, progress.jsonl, exr1_replay, fallback, trigger.json moved aside (*.98p_fcr1)"\n'
    '  fi\n'
    'fi\n'
    '[ -f $RUN/DONE ] && { log "$RUN/DONE exists (fcr1 ended by its own rule): nothing to do"; exit 0; }\n'
    '[ -e $RUN/DONE.98p_fcr1 ] || { log "fcr1 was not stopped by STOP_REQUEST for the reward fix: nothing to resume"; exit 0; }\n')
rep("C0=0\n", "# the first checkpoint under impl_fcr1b is the one after this step (written once; 0 when impl_fcr1 checkpointed none)\n"
    "[ -s $RUN/FCR1B_FROM_STEP ] || { cat $RUN/ckpt_gpg/latest_checkpointed_iteration.txt 2>/dev/null || echo 0; } > $RUN/FCR1B_FROM_STEP\n"
    "C0=$(tr -dc 0-9 < $RUN/FCR1B_FROM_STEP); C0=${C0:-0}\n")
rep("$RUN/phase_times_fcr1.txt", "$RUN/phase_times_fcr1b.txt", t.count("$RUN/phase_times_fcr1.txt"))
rep("$RUN/phase_times_fcr1.tmp", "$RUN/phase_times_fcr1b.tmp", t.count("$RUN/phase_times_fcr1.tmp"))
rep("(first of fcr1)", "(first under impl_fcr1b)")
open(sys.argv[2], "w", encoding="utf-8", newline="\n").write(t)
print("ok", len(t.splitlines()), "lines")
