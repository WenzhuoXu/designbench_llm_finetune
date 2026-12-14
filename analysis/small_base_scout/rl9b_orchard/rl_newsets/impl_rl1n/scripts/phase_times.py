"""rl1n: one update's phase times and token rates beside cap1's (the last RL stage that ran this recipe on the same four
H100, dopt_b1_9b/cap1/logs/train_gpg.log, 20 updates), read from the trainer's own console line of that step.

  python phase_times.py RUN_DIR [STEP]        STEP default 1; prints a table, exit 0 (exit 3: the step has no line yet)

cap1 reference (read from its log 12-13): update 1 / mean of 20 updates, seconds
  gen 523 / 455, update_actor 1,066 / 908, update_weights 21 / 19, save_checkpoint 15 / 15, step 1,679 / 1,421;
  update 1: 985 rows (789 trained), prompt 12,182 and response 3,353 tokens per row, 12.35 M tokens through the actor.
Rates of cap1's update 1, the yardstick for this hardware and model (four TP1 vLLM replicas; FSDP2 + SP 4 training):
  generation  985 x 3,353 response tokens / 523 s = 6,315 tokens/s (1,579 per GPU), solver waits included
  training    12.35 M tokens / 1,066 s = 11,587 tokens/s (2,897 per GPU), forward + backward with checkpointing
The new sets change the generation phase only through the solver: a T1pub call is 20.6 s wall / 28.5 CPU-s at the median
(T1PUB_FAMILY_20261213.md section 6), the v4 T1 it replaces was a few seconds.
"""
import json
import os
import re
import sys

CAP1 = {"timing_s/gen": (523.0, 455.0), "timing_s/update_actor": (1066.0, 908.0), "timing_s/update_weights": (21.0, 19.0),
        "timing_s/save_checkpoint": (15.0, 15.0), "timing_s/old_log_prob": (0.0, 0.0), "timing_s/adv": (0.0, 1.0),
        "timing_s/step": (1679.0, 1421.0)}
CAP1_U1 = {"rows": 985.0, "rows_trained": 789.0, "resp": 3352.7, "prompt": 12181.5, "tokens": 12352133.0}
GEN_RATE, TRAIN_RATE = 6315.0, 11587.0


def main():
    run = sys.argv[1]
    step = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    path = os.path.join(run, "logs", "train_gpg.log")
    line = None
    if os.path.exists(path):
        with open(path, errors="replace") as f:
            for ln in f:
                if re.search(r"\bstep:%d\b" % step, ln) and "timing_s/step:" in ln:
                    line = ln
    if line is None:
        print(f"phase_times: no step:{step} line in {path}")
        return 3
    kv = {}
    for m in re.finditer(r"([A-Za-z_][\w/|.]*):(-?[0-9][0-9.eE+-]*)", line):
        try:
            kv[m.group(1)] = float(m.group(2))
        except ValueError:
            pass
    out = [f"phase times of update {step} ({path}) against cap1 (update 1 / mean of 20)"]
    for k, (u1, mean) in CAP1.items():
        if k in kv:
            out.append(f"  {k:28s} {kv[k]:8.0f} s   cap1 {u1:6.0f} / {mean:6.0f}   x{kv[k] / u1:.2f} of cap1 update 1"
                       if u1 > 0 else f"  {k:28s} {kv[k]:8.0f} s   cap1 {u1:6.0f} / {mean:6.0f}")
    rows, resp = kv.get("dopt/rows_total"), kv.get("response_length/mean")
    tok, gen, upd = kv.get("perf/total_num_tokens"), kv.get("timing_s/gen"), kv.get("timing_s/update_actor")
    if rows and resp and gen:
        r = rows * resp / gen
        out.append(f"  generation rate   {rows:.0f} rows x {resp:.0f} response tokens / {gen:.0f} s = {r:,.0f} tokens/s "
                   f"({r / 4:,.0f} per GPU); cap1 update 1 {GEN_RATE:,.0f}; ratio {r / GEN_RATE:.2f}")
    if tok and upd:
        r = tok / upd
        out.append(f"  training rate     {tok:,.0f} tokens / {upd:.0f} s = {r:,.0f} tokens/s ({r / 4:,.0f} per GPU); "
                   f"cap1 update 1 {TRAIN_RATE:,.0f}; ratio {r / TRAIN_RATE:.2f}")
    out.append("  rows %s (trained %s; cap1 985 / 789), prompt %s (cap1 12,182), response %s (cap1 3,353)" % (
        kv.get("dopt/rows_total"), kv.get("dopt/rows_trained"), kv.get("prompt_length/mean"), resp))
    draws = {k.split("/", 2)[2]: v for k, v in kv.items() if k.startswith("dopt_pool/draws/")}
    out.append("  draws " + json.dumps(draws, sort_keys=True))
    print("\n".join(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
