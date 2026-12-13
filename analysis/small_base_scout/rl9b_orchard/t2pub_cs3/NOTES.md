# cs3 on T2pub held-out (coordinator 12-12 late), drc GPU 4

- Harness copy drc /home/wxu/dopt_9b/t2pub/repo = repo_meas (55159df) + dopt/families/t2pub_airfoil (family-builder
  commit 00ebe37, env.py md5 e8a26fb1) + its registry entry (families_init.py, md5 ad909b5e) + one line in
  dopt/solver_check.py: "cpu_s" added to TIMING. Problems: trace t2pub_v1/heldout.jsonl, sha256 ac2825742f6f2533.
- Try 1 (j3515, 23:11-23:15): solver check stopped the family. Only differing field: diagnostics.native.cpu_s
  (XFOIL CPU seconds, 0.245 on trace vs 0.324 on drc); reading text equal, every other field bitwise. The check's rule
  excludes timing fields, but its list (solver_seconds, solve_seconds, wall_s, seconds, *_seconds) does not name
  cpu_s, which only this module records. With cpu_s added: bitwise, max_rel_diff 0. Try-1 log kept in meas_cs3.try1.
- Try 2: j3517 (23:2x), same wrapper.
- Try 2 running (vLLM ready 23:21:11, solver check exact 23:21:15, 30 episodes at once). Finished episodes failed at
  save: cli._save scores the episode and dopt.score.q_of needs the `better` witness (KeyError), so the final .jsonl is
  not written; the .partial checkpoint (every decision + footer, no score) stays. 23:55: the copy's cli._save catches
  KeyError and stores the log with score None (md5 dd7dc08d). The running client keeps the old code; when it exits
  non-zero the measurement script relaunches it (up to 3 tries), the new client resumes each finished .partial and
  writes the .jsonl. dopt.cli verify then lists "finished episode without a score" for every episode (expected, read
  past it); S_B by dopt.rescore once `better` exists.
