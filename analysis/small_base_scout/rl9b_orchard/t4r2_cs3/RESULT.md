# cs3 on T4 v4.2 held-out (rev2), drc j3522, 12-13 01:01-03:02

- Harness copy t4r2/repo:
  - repo_meas + t4_thermal_r2 (env.py 7006f690);
  - registry T4 -> ThermalEnvR2;
  - unscored save while `better` is missing.
- Problems: heldout_prelim.jsonl (sha256 fdf61540c575fca4), 10 problems: 5 repair starts, 5 headroom starts.
- Settings: seeds 0-2, B 40, the cs3 adapter (sha1 072eadbc1d5d), the measurement settings of cs3.
- Solver gates and checks:
  - Gate 1: the header the client writes names rev2.
  - Gate 2: the first real episode's header names rev2. Afterwards all 30 headers do.
  - The solver check was exact.
  - Replay (dopt verify, every call re-solved): 30/30, the only finding being "finished episode without a score".
- Valid share: pooled 974/1,228 = 0.793. Refused 250, malformed 4. Refusal causes:
  - two component footprints closer than the minimum spacing: 155;
  - a footprint on the cold-plate rail: 42;
  - keep-out overlap: 13;
  - board-edge clearance: 7;
  - MOVE_SINK arity: 7;
  - the rest are sink pads (zone, overlap) and region names.
  - 159 of the 250 are whole bundles refused because the resulting design breaks one of these rules.
- First feasible call: 30/30 episodes reach one. 21/30 by call 4 (call 1: 3, call 2: 10, call 3: 4, call 4: 4); the
  others at calls 6-13, and one at call 34 (T4_board_0044 s2, 23 refusals).
- Feasible designs: 3-25 of 40, mean 15.5.
- best / design0 (the 15 headroom episodes): 0.067-0.409, median 0.138.
- best / ordinary: below 1 in 30/30; 0.001-0.437, median 0.122.
- S_B and the paired table against cs3's old-solver episodes are not computed yet: they need `better`.

Per problem and seed: meas_cs3/readout_t4r2.md on drc (t4r2, Drive copy gdrive:dopt_backup/drc/home/dopt_9b/t4r2).
