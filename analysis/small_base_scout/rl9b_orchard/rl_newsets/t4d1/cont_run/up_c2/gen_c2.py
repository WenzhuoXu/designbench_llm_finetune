"""t4d1c2 = the continuation of t4d1c from global_step_18 (coordinator's order 12-14 10:25): its files, made from the
installed t4d1c files (stages 91 / 92, eval_t4d1c.sh) by exact replacements (each asserted), written to up_c2/out.
Nothing is installed here; install_c2.sh does that."""
import os
W = "/project/community/wxu2"; R9 = W + "/dopt_b1_9b"; P = R9 + "/t4d1_prep"; ST = W + "/dopt_sft/stages"
OUT = P + "/up_c2/out"
os.makedirs(OUT, exist_ok=True)
def rd(p):
    s = open(p).read()
    assert "\r" not in s, p
    return s
def rep(s, a, b, n=1):
    assert (s.count(a) >= 1) if n is None else (s.count(a) == n), (a, s.count(a), n)
    return s.replace(a, b)
def wr(name, s):
    assert "\r" not in s
    open(os.path.join(OUT, name), "w", newline="\n").write(s)
    print("wrote", name, len(s))

# --- stage 96 = stage 91 resumed from its step-18 checkpoint, progress window 12 updates
s = rd(ST + "/91_t4d1c_9b.sh")
s = rep(s, "#!/bin/bash\n", "#!/bin/bash\n"
        "# 96_t4d1c2_9b = the continuation of 91_t4d1c_9b (header below) from its step-18 checkpoint, in the same run\n"
        "# directory dopt_b1_9b/t4d1c (coordinator 12-14 10:25). veRL resumes from ckpt_gpg/global_step_18 (LoRA, Adam state,\n"
        "# data.pt with the sampler; resume_mode auto), with the run's adv_scale.json, fin_cache, QUOTAS.json and\n"
        "# progress.jsonl as stage 91 left them: no fresh LoRA, and the 18 updates already run are the rule's first 18.\n"
        "# Differences from 91, nothing else:\n"
        "#   progress window   DOPT_B1_PR_WINDOW=12 updates (12 x 256 = 3,072 sessions = cap1's window of 6 updates x 512\n"
        "#                     sessions), so the first decision comes at update 36 (stage 91's window of 6 gave 18)\n"
        "#   DONE              stage 91's stop wrote t4d1c/DONE, on which b1_stage_9b.sh exits at once. At the\n"
        "#                     continuation's first start it is renamed DONE_step18 and t4d1c/CONT_FROM (holding 18) is\n"
        "#                     written; from then on DONE means the continuation has stopped.\n"
        "# Held-out: 97_evalt4d1c2_9b. Stop: the progress rule, or touch dopt_b1_9b/t4d1c/STOP_REQUEST.\n"
        "# Further exit code 3: the run is not at its step-18 stop at the continuation's first start.\n")
s = rep(s, "\nME=91_t4d1c_9b\n", "\nME=96_t4d1c2_9b\n")
s = rep(s, '[ -f $RUN/DONE ] && { log "$RUN/DONE exists: nothing to do"; exit 0; }\n',
        "FROM=18; CM=$RUN/CONT_FROM   # the continuation's marker (written at its first start): the step it continues from\n"
        '[ -s $CM ] && [ -f $RUN/DONE ] && { log "$RUN/DONE exists: nothing to do"; exit 0; }\n')
gpu = ('[ "$busy" -eq 0 ] || { log "ABORT: $busy GPU(s) still hold >= 5 GB after 10 min: '
       "$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | tr '\\n' ' ')\"; exit 3; }\n")
s = rep(s, gpu, gpu +
        "if [ ! -s $CM ]; then   # first start of the continuation: stage 91's DONE is kept as DONE_step18\n"
        "  [ -f $RUN/DONE ] || [ -f $RUN/DONE_step$FROM ] || { log \"ABORT: neither $RUN/DONE nor $RUN/DONE_step$FROM: stage 91 has not stopped\"; exit 3; }\n"
        "  N0=$(tr -dc 0-9 < $RUN/ckpt_gpg/latest_checkpointed_iteration.txt 2>/dev/null)\n"
        "  [ \"$N0\" = \"$FROM\" ] && [ -s $RUN/ckpt_gpg/global_step_$FROM/data.pt ] \\\n"
        "    || { log \"ABORT: $RUN/ckpt_gpg is at step '${N0:-none}' or lacks global_step_$FROM/data.pt; the continuation starts from step $FROM\"; exit 3; }\n"
        "  if [ -f $RUN/DONE ]; then mv $RUN/DONE $RUN/DONE_step$FROM || { log \"ABORT: could not rename $RUN/DONE\"; exit 3; }; fi\n"
        "  echo \"$FROM\" > $CM.tmp && mv $CM.tmp $CM || { log \"ABORT: could not write $CM\"; exit 3; }\n"
        "  log \"continuation of $RUN from global_step_$FROM ($(grep -c . $RUN/progress.jsonl) progress records kept); DONE renamed DONE_step$FROM\"\n"
        "fi\n")
s = rep(s, " DOPT_B1_PR_WINDOW=6 ", " DOPT_B1_PR_WINDOW=12 ")
wr("96_t4d1c2_9b.sh", s)

# --- the eval script: its own eval directory, and a second paired table against step 18's stored episodes
s = rd(P + "/eval_t4d1c.sh")
s = rep(s, "#!/bin/bash\n", "#!/bin/bash\n"
        "# eval_t4d1c2.sh = eval_t4d1c.sh (header below) for the continuation of t4d1c (96_t4d1c2_9b): same run dir\n"
        "# dopt_b1_9b/t4d1c, its last checkpoint N > 18 (t4d1c/CONT_FROM), eval dir dopt_b1_9b/t4d1c2_eval, arm\n"
        "# t4d1c_qwen35_9b_g<N> (scorer arm t4d1cg<N>). Two paired tables with the same three readings and the before /\n"
        "# after-both-feasible split: against cs3's stored episodes, and against t4d1c step 18's stored episodes of stage 92\n"
        "# (t4d1c_eval/meas/runs/sft/episodes_T4/t4d1c_qwen35_9b_g18; scorer arm t4d1cg18, already scored in t4d1_score).\n")
s = rep(s, "EVD=${T4D1_EVAL:-$R9/t4d1c_eval}", "EVD=${T4D1_EVAL:-$R9/t4d1c2_eval}")
s = rep(s, "export ORCH_TMP=/tmp/t4d1c_eval_", "export ORCH_TMP=/tmp/t4d1c2_eval_")
s = rep(s, "[t4d1c eval]", "[t4d1c2 eval]")
s = rep(s, "orchard/project/dopt_b1_9b/t4d1c_eval", "orchard/project/dopt_b1_9b/t4d1c2_eval", 3)
s = rep(s, '[ -n "$N" ] && [ "$N" -ge 1 ] || { log "ABORT: no checkpoint in $RUN/ckpt_gpg"; exit 3; }\n',
        '[ -n "$N" ] && [ "$N" -ge 1 ] || { log "ABORT: no checkpoint in $RUN/ckpt_gpg"; exit 3; }\n'
        "FROM=$(tr -dc 0-9 < $RUN/CONT_FROM 2>/dev/null)\n"
        '[ -n "$FROM" ] && [ "$N" -gt "$FROM" ] || { log "ABORT: $RUN/CONT_FROM missing, or the last checkpoint (step $N) is not beyond step ${FROM:-?}"; exit 3; }\n'
        "REF2=t4d1cg$FROM; X2=$R9/t4d1c_eval/meas/runs/sft/episodes_T4/t4d1c_qwen35_9b_g$FROM\n"
        '[ "$(ls $X2/*.jsonl 2>/dev/null | wc -l)" -eq 30 ] || { log "ABORT: $X2 does not hold step $FROM\'s 30 episodes (stage 92)"; exit 3; }\n')
tgt = 'log "TABLE $EVD/tables/score_t4d1cg${N}_vs_cs3.md; target line: $(cut -c1-400 $EVD/tables/target_t4d1cg${N}_vs_cs3.json)"\n'
s = rep(s, tgt, tgt +
        "# the same table against t4d1c step $FROM (stage 92's stored episodes; its finishes are in the scorer directory)\n"
        'run_bg $EVD/logs/score_$REF2.log bash $P/score_t4d1.sh $REF2 "$X2/*.jsonl" || { log "ABORT: $(tail -1 $EVD/logs/score_$REF2.log | cut -c1-300)"; exit 6; }\n'
        'run_bg $EVD/logs/score_t4d1c_vs_$REF2.log bash $P/score_t4d1.sh t4d1cg$N "$X/*.jsonl" $REF2 || { log "ABORT: $(tail -1 $EVD/logs/score_t4d1c_vs_$REF2.log | cut -c1-300)"; exit 6; }\n'
        "cp $SCD/tables/score_t4d1cg${N}_vs_$REF2.md $EVD/tables/\n"
        "cp $SCD/t4rev/finn/t4d1/score_$REF2.json $SCD/t4rev/finn/t4d1/pair_t4d1cg${N}_$REF2.json $EVD/tables/\n"
        "python3 $P/start_rule_t4d1.py $SCD/t4rev/finn/t4d1 t4d1cg$N $REF2 > $EVD/tables/target_t4d1cg${N}_vs_$REF2.json 2> $EVD/logs/target_$REF2.err\n"
        'log "TABLE $EVD/tables/score_t4d1cg${N}_vs_$REF2.md; target line: $(cut -c1-400 $EVD/tables/target_t4d1cg${N}_vs_$REF2.json)"\n')
wr("eval_t4d1c2.sh", s)

# --- stage 97 = stage 92 for the continuation
s = rd(ST + "/92_evalt4d1c_9b.sh")
s = rep(s, "#!/bin/bash\n", "#!/bin/bash\n"
        "# 97_evalt4d1c2_9b = stage 92 (header below) for the continuation of t4d1c (96_t4d1c2_9b): the checkpoint the\n"
        "# continuation stopped at, against cs3's stored episodes and against t4d1c step 18's stored episodes of stage 92.\n"
        "# Runs t4d1_prep/eval_t4d1c2.sh; tables in dopt_b1_9b/t4d1c2_eval/tables; file list MD5SUMS_stage_c2. If the\n"
        "# continuation saved no update beyond step 18, there is nothing to measure (stage 92 measured step 18): exit 0.\n")
s = rep(s, "eval_t4d1c.sh", "eval_t4d1c2.sh", None)
s = rep(s, "t4d1c_eval", "t4d1c2_eval", None)
s = rep(s, "MD5SUMS_stage_c", "MD5SUMS_stage_c2", None)
s = rep(s, "ME=92_evalt4d1c_9b\n", "ME=97_evalt4d1c2_9b\n")
s = rep(s, '[ -e $R9/t4d1c/DONE ] || { log "ABORT: $R9/t4d1c/DONE missing; stage 91 has not stopped"; exit 3; }\n',
        '[ -s $R9/t4d1c/CONT_FROM ] || { log "ABORT: $R9/t4d1c/CONT_FROM missing; stage 96 has not started the continuation"; exit 3; }\n'
        '[ -e $R9/t4d1c/DONE ] || { log "ABORT: $R9/t4d1c/DONE missing; stage 96 has not stopped"; exit 3; }\n'
        "FROM=$(tr -dc 0-9 < $R9/t4d1c/CONT_FROM); N=$(tr -dc 0-9 < $R9/t4d1c/ckpt_gpg/latest_checkpointed_iteration.txt 2>/dev/null)\n"
        '[ -n "$N" ] && [ "$N" -gt "$FROM" ] || { log "last checkpoint is step ${N:-none}, the continuation started from step $FROM: stage 92 measured it, nothing to do"; exit 0; }\n')
wr("97_evalt4d1c2_9b.sh", s)
