# cs3 on T2pub held-out: result (drc j3517, 12-12 23:21 -> 12-13 00:30, GPU 4)

10 problems x seeds 0-2, B 40, standard held-out call (dopt9b_measure_r3.sh copy). 1,207 decisions in 69 min.
Episodes: drc /home/wxu/dopt_9b/t2pub/meas_cs3/runs/sft/episodes_T2pub/cs3_qwen35_9b/*.jsonl (30, score None until the
better witness exists); readout meas_cs3/readout_t2pub.{md,json}; Drive gdrive:dopt_backup/drc/home/dopt_9b/t2pub.
Replay verify (verify_tally.py, re-solves every call): 30/30, only error "finished episode without a score".

- Valid actions: 1,053 / 1,207 = .872 (solve 977, divergence 69 = XFOIL non-converged legal designs, revisit 7);
  refused 153 (outside the published CST bounds, mostly lower weights above 0.1, and bundles refused for that), malformed 1.
- First feasible call: call 1 in 23 episodes, 2 in 5, 3 and 4 in one each.
- Feasible designs: 19-38 of 40 per episode, mean 29.2.
- Best CD / design0 CD: .529-.729 (median .612) in the 27 episodes with a feasible design0 (T2pub_15 starts infeasible).
- Best CD / ordinary CD: .609-.966 (median .792); below the ordinary witness in 30/30 episodes.
- Thinking median per episode 465-2,450 tokens; forced close <= .03.
Per problem and seed: readout_t2pub.md on drc (table copied into the coordinator message).
