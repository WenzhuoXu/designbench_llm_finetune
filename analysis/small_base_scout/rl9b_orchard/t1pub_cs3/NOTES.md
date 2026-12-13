# cs3 on T1pub held-out (coordinator 12-13 03:08), drc GPU 4, j3525

- Inputs:
  - Module dopt/families/t1pub_analog: family-builder a4b05c7, env.py 994a1c73. Registry T1pub_analog, alias T1pub.
  - Problems: trace t1pub_v1/heldout.jsonl, md5 00f859e4, sha256/16 981810aa6152a616. 4 circuits: Fan_SMC, Peng_ACBC,
    Peng_IAC, Sau_CFCC. All four design0 are infeasible. `better` is present; `ordinary` is not read (being rewritten).
- Solver of record carried to drc as trace's stack (stack/, MD5SUMS_stack, 3,201 files, tarred on trace):
  - agfeas_eval.py and obj/sor.py;
  - the AnalogGym sky130 model tree (mosfet_model/sky130_pdk, tt.spice cd1dfa92);
  - the AnalogGym Amplifier benches;
  - trace's ngspice 44.2 binary (md5 28ec22e5) and its libstdc++ / libgomp / libgcc_s.
  - The binary runs on drc through up/ngspice.sh, under trace's glibc 2.28 and libm from the solver bundle's glibc directory.
- Path edits in the two python files, trace paths only: AG, WORK, NG in agfeas_eval.py; W in sor.py. The module
  finds the stack through DOPT_AGFEAS.
- Bitwise check (j3524, check_t1pub.sh): dopt.solver_check on all 4 design0 readings gives 4/4 bitwise, text-equal,
  max_rel_diff 0. One call is about 16 s wall alone: 4 decks in parallel, num_threads 1.
- Harness copy t1pub/repo = t2pub/repo (repo_meas 55159df + t2pub_airfoil + unscored save + solver_check cpu_s)
  + t1pub_analog + registry.
- Run settings: as T2pub (eval_cs3_t1pub.sh / measure_t1pub.sh = the cs3 measurement script with H, M, FAMS and the
  table step changed): CONC 12, seeds 0-2, B 40.
- Readout: readout_t1pub.py.
  - Its first call meeting all 11 limits is counted from the constraint margins and cross-checked against the feasible
    flag.
  - Best = max objective against design0 and better.
