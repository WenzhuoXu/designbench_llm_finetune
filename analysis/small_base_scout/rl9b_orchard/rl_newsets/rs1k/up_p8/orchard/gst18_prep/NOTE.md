# Stage 18 (gst18): what is installed

Order: `analysis/training_path_20261215/methods_20261229/STAGE18_ORDER.md`. Orchard root `R9 = /project/community/wxu2/dopt_b1_9b`.

| piece | where |
|---|---|
| code | `R9/impl_gst18` = `impl_tlc17c` + `gst_level.py`, `t1s8_env.py`, `pool_gst18.py`, `trainer_gst18.py`, `b1_9b_gst18.yaml`, launcher (`install_impl.sh`) |
| harness, stack | `harness_t1opw`; training stack `lab27/t1ope/stack` = t1opw + the stored `late_err` (3,201 files, `STACK_t1ope.md5`) |
| T1pub pool | `R9/pool_gst18`: 9 design-0 states, 2,369 improve anchors (532 episodes), 7,161 T3 / T4 rows (`pool/build_pool.py`) |
| generated starts | `R9/gen_gst18`: 2,229, k = 1..6, 48-50 per circuit for k <= 3, 32-34 for k = 4..6; bases 64 feasible designs per circuit (`b/bank.py`) |
| T1s pool | `R9/pool_t1s8`: 3,835 starts, 8 calls stated, no result changed (`pool/build_t1s8.py`) |
| stage folder | `R9/gst18_s` without START.env; `install_stage.sh start fcr1g17|tlc17b` writes START.env and puts 98zz_xgst18_9b and 98zz_yevalgst18_9b on the chain |
| held-out kit | `R9/gst18_ek`: T1pub on the t1op file and the t1opw stack, seeds 0-20, references = stage 98zz_w2opub_9b; T4, T3, T2pub as for tlc17b |

## Row checks (`check/rows18.out`, `pool/show_t1s8.py`)
- Generated starts, 2,229: system text identical to design 0's, same number of lines, no restore mismatch, every one infeasible, valid, at call 0 of 40.
  Lines that differ in form differ only where a value is not measured (`-`, `n/a`, no objective) or in number padding.
- Improve anchors, 2,369 of 2,369 rows: no replay mismatch; 9,931 full readings, 9,931 operating-point tables; 14,022 design readings replaced, none changed
  feasibility or validity; no old device name left; a feasible design held in each.
- Level, 7,955 stored readings: 6,927 feasible or settling designs keep their level; 1,028 non-settling designs score in (0, limit_Ts / T_end], between 1.0e-5 and
  4.99e-3 on the Ts line, the other lines unchanged.
- Budget-ended replies (walk with real solves): the design's own level enters the slot mean, centred L part capped at 0.
- T1s: one operating-point row per device; the 1,337 starts with five bench copies show the netlist's instance names.

## Constants
T_end = 200 us (each edge's window); d0 = .01; late_err = max |vout / v - 1| over 151-201 us (v = .5) and 351-401 us (v = .3).
KL reference for either start: merged_fcr1g17 (adapter off). A continued tlc17b adapter: 496 tensors, names equal to the trainer's, fp32.

## Readings of the training stack against the held-out stack (12-29, `cmp_stacks/`)
The 576 bases and all 3,645 generated-start candidates (the 2,229 installed starts are among them), stored from `lab27/t1ope/stack`, solved again on `lab27/t1opw/stack` (trace job 811439):
reading text byte-equal 4,221 of 4,221, `late_err` printed in 0. In 24 designs compared field by field, only the two timing fields (`cpu_s`, `solver_seconds`) differ besides `late_err`.
Part A first ran as a step beside the replay check (`a2/early.sh`, `a2/early2.sh`); the chain's stage took over at 07:27 from the per-decision checkpoints.
