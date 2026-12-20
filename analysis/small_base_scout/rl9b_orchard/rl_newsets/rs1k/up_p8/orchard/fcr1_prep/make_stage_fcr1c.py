"""Writes stages/98p_fcr1c_9b.sh from fcr1_prep/run_98p_fcr1.sh (read, never changed): the same run dir $R9/fcr1 with
impl_fcr1b (reward fcr1x pays w(c_feas) q_join, S_40's term, span .5 .. 1.0), after 98p_fcr1_9b ended by STOP_REQUEST (the
98n_exr1b entry rule). Usage: python make_stage_fcr1b.py SRC OUT"""
import sys
t = open(sys.argv[1], encoding="utf-8").read().replace("\r", "")


def rep(a, b, n=1):
    global t
    assert t.count(a) == n, (a[:80], t.count(a))
    t = t.replace(a, b)


head = """#!/bin/bash
# 98p_fcr1c_9b: fcr1 resumed with impl_fcr1c (path stage 9; build fix 12-20 11:20): the E_c replay of flat cells. In
# update 1 under impl_fcr1b, _exr1_save raised on a one-row tau* (a one-row TransferQueue fetch breaks the 3-D
# position_ids index) and the update ran without injection or E_c admissions (caught, exr1/step_failed 1). impl_fcr1c
# fetches a second batch row with a one-row tau* and puts all injected rows of an update in one call (a lone injected
# row is not put). Nothing else changed (impl_fcr1c = impl_fcr1b byte for byte except dopt_rl/trainer.py and MD5SUMS).
# Same run $R9/fcr1, config, draw, mode gpg_mix1_fcr1, stop rules and 98q; resumes from fcr1b's last checkpoint.
# Entry: after 98p_fcr1b_9b has ended with rc 0 (stages/98p_fcr1b_9b.done); otherwise nothing to do, exit 0.
#   - 98p_fcr1b ended by fcr1/STOP_REQUEST (DONE and STOP_REQUEST present): both moved aside to DONE.98p_fcr1b and
#     STOP_REQUEST.98p_fcr1b, a LOG.txt line says so, and the run resumes here (from its last checkpoint, or from the
#     start when impl_fcr1b checkpointed none)
#   - 98p_fcr1b ended by its own rule (DONE without STOP_REQUEST): nothing to do, exit 0
#   - a rerun of this stage (chain USR1, rc 75): DONE.98p_fcr1b present, DONE absent: resume from the last checkpoint
# Below: fcr1_prep/run_98p_fcr1.sh's body with IMPL=impl_fcr1c, ME=98p_fcr1c_9b (built by fcr1_prep/make_stage_fcr1c.py).
"""
rep("#!/bin/bash\n", head)
rep("IMPL=$R9/impl_fcr1\n", "IMPL=$R9/impl_fcr1c\n")
rep("ME=98p_fcr1_9b\n", "ME=98p_fcr1c_9b\n")
rep('[ -f $RUN/DONE ] && { log "$RUN/DONE exists (fcr1 ended by its own rule): nothing to do"; exit 0; }\n',
    '[ -e $CHAIN_DIR/stages/98p_fcr1b_9b.done ] || { log "stage 98p_fcr1b_9b has not ended with rc 0: nothing to resume"; exit 0; }\n'
    'if [ -f $RUN/DONE ] && [ -f $RUN/STOP_REQUEST ] && [ ! -e $RUN/DONE.98p_fcr1b ]; then\n'
    '  mv $RUN/STOP_REQUEST $RUN/STOP_REQUEST.98p_fcr1b && mv $RUN/DONE $RUN/DONE.98p_fcr1b \\\n'
    '    || { log "ABORT: could not move 98p_fcr1b\'s STOP_REQUEST / DONE aside"; exit 3; }\n'
    '  echo "$(date \'+%F %T\') [b1] 98p_fcr1b_9b ended by STOP_REQUEST for the replay fix (one-row tau*); resumed by 98p_fcr1c_9b with impl_fcr1c from step $(cat $RUN/ckpt_gpg/latest_checkpointed_iteration.txt 2>/dev/null || echo 0)" >> $RUN/LOG.txt\n'
    '  log "98p_fcr1b ended by STOP_REQUEST: DONE and STOP_REQUEST moved aside (*.98p_fcr1b); resuming with $IMPL"\n'
    '  if [ ! -s $RUN/ckpt_gpg/latest_checkpointed_iteration.txt ]; then   # no update under impl_fcr1b: nothing of its rollout carries over\n'
    '    for f in rollout_cache adv_scale.json progress.jsonl exr1_replay fallback trigger.json; do [ -e $RUN/$f ] && mv $RUN/$f $RUN/$f.98p_fcr1b; done\n'
    '    log "impl_fcr1b checkpointed no update: its rollout cache, adv_scale.json, progress.jsonl, exr1_replay, fallback, trigger.json moved aside (*.98p_fcr1b)"\n'
    '  fi\n'
    'fi\n'
    '[ -f $RUN/DONE ] && { log "$RUN/DONE exists (fcr1 ended by its own rule): nothing to do"; exit 0; }\n'
    '[ -e $RUN/DONE.98p_fcr1b ] || { log "fcr1b was not stopped by STOP_REQUEST for the replay fix: nothing to resume"; exit 0; }\n')
rep("C0=0\n", "# the first checkpoint under impl_fcr1c is the one after this step (written once; 0 when impl_fcr1b checkpointed none)\n"
    "[ -s $RUN/FCR1C_FROM_STEP ] || { cat $RUN/ckpt_gpg/latest_checkpointed_iteration.txt 2>/dev/null || echo 0; } > $RUN/FCR1C_FROM_STEP\n"
    "C0=$(tr -dc 0-9 < $RUN/FCR1C_FROM_STEP); C0=${C0:-0}\n")
rep("$RUN/phase_times_fcr1.txt", "$RUN/phase_times_fcr1c.txt", t.count("$RUN/phase_times_fcr1.txt"))
rep("$RUN/phase_times_fcr1.tmp", "$RUN/phase_times_fcr1c.tmp", t.count("$RUN/phase_times_fcr1.tmp"))
rep("(first of fcr1)", "(first under impl_fcr1c)")
open(sys.argv[2], "w", encoding="utf-8", newline="\n").write(t)
print("ok", len(t.splitlines()), "lines")
