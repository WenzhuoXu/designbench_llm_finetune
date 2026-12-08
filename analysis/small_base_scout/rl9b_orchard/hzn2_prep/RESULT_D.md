# Readout D: feasibility timing and no-design calls on the 40 held-out problems (coordinator 12-08 17:05)

CPU only, stored files only. Full tables: `out/d/readout_d.md` and `out/d/start_mix.md` (json beside them). Scripts:
`readout_d.py`, `start_mix.py`, `out/d/run_d.sh` (Orchard `dopt_b1_9b/hzn_split`).

## Inputs

All four arms: seed 0, B = 40, and the same 40 held-out problems. The problem files' sha256 prefixes match every
arm's LOG: v4.1 T1 7303320373698f3f, v4 T2 4fee7ef481c01536, v4.1 T3 3a9e29ad393866d5, v4.1 T4 heldout_rev2
472217f162ac69d6.

| arm | files (40 each) |
|---|---|
| cs3 (reference) | `gdrive:dopt_backup/drc/home/dopt_9b/meas_r3/runs/sft/episodes_T*/cs3_qwen35_9b/*__s0.jsonl` |
| run2 g40 | `gdrive:dopt_backup/drc/home/dopt_9b/rl9beval/meas_rl9b_g40/runs/sft/episodes_T*/b1rl_qwen35_9b_g40/*__s0.jsonl` |
| run2k g32 | `gdrive:dopt_backup/drc/home/dopt_9b/rl9beval/meas_rl9b_rk32/runs/sft/episodes_T*/b1rl_qwen35_9b_rk32/*__s0.jsonl` |
| 27B RL g24 | `gdrive:dopt_backup/drc/storage/b27eval/meas_b27_g24/runs/b27/episodes_T*/b1rl_qwen38_27b_g24/*__s0.jsonl` (drc original `/storage/wxu/b27eval/meas_b27_g24/...`) |

- The Orchard copies are under `hzn_split/{heldout_r3, ho_g40, ho_rk32, ho_27g24}`.
- Scale: the problem files' own objective, which is the record scale (T1–T3 linear, T4 log).
- The S_B of record is reproduced: cs3 .714, g40 .719, rk32 .743 (RESULT_rk32.md). 27B g24 is .752.
- Families have n = 10 each. The first-feasible-call difference in T4 has n = 9 and is marked too small.

## 1. Feasibility, decisions and q = 1 per arm

The 27B base differs from the other arms. Per episode means.

| arm | infeasible-call share all (T4) | first feasible call, feasible eps (T4) | never feasible | refused / ep all (T4) | malformed+unfinished / ep | uncharged / ep all (T4) | share of calls at q = 1 | episodes reaching q = 1; mean first call |
|---|---|---|---|---|---|---|---|---|
| cs3 | .089 (.177) | 3.10 (3.89, n 9) | 1/40 (T4_board_0044) | 2.85 (9.50) | .25 | .35 (.50) | .079 | 5/40; 15.8 |
| run2 g40 | .058 (.057) | 2.83 (2.80) | 0 | 1.30 (4.30) | .17 | 1.00 (1.30) | .060 | 5/40; 21.8 |
| run2k g32 | .072 (.075) | 3.40 (3.50) | 0 | 2.75 (8.50) | .30 | .60 (1.90) | .038 | 4/40; 25.8 |
| 27B g24 | .050 (.025) | 2.50 (1.50) | 0 | 1.05 (3.80) | 1.23 (T3 3.60) | 10.05 (27.60; T1 8.10) | .028 | 2/40; 19.0 |

- Episodes feasible at call 0: 20 of 40 in every arm, 5 per family.
- Outside T4, the infeasible-call share is .02–.13 in every arm.
- T1's first feasible call is the latest in every arm: 4.4 to 5.8.
- **q = 1 is almost absent on held-out problems.** Every arm reaching it does so in T2, except one T1 episode each for cs3 and 27B. T3 and T4 never reach q = 1 in any arm.

## 2. S_B split: .7 × band mean-over-calls, .3 × final

cs3 by band:

| cell | 1–5 | 6–10 | 11–20 | 21–40 | final |
|---|---|---|---|---|---|
| all | .032 | .047 | .117 | .274 | .243 |
| T4 | .022 | .032 | .092 | .216 | .191 |

Paired difference from cs3:

| arm | cell | 1–5 | 6–10 | 11–20 | 21–40 | final | dS_B (W/L) |
|---|---|---|---|---|---|---|---|
| g40 | all | +.002 (.002) | +.004 (.003) | +.002 (.006) | −.003 (.010) | −.000 (.008) | +.005 (.025) 22/18 |
| g40 | T1 | −.004 | +.003 | +.006 | −.022 (.020) | −.017 (.012) | −.034 (.052) |
| g40 | T2 | +.002 | −.008 | −.017 | −.024 (.023) | −.019 (.019) | −.066 (.057) |
| g40 | T3 | +.002 | +.004 | −.006 (.002) | −.011 (.005) | −.008 (.004) | −.018 (.014) |
| g40 | T4 | +.009 (.005) | +.017 (.007) | +.025 (.010) | +.045 (.020) | +.043 (.020) | +.139 (.048) 10/0 |
| rk32 | all | −.002 (.003) | +.005 (.003) | +.007 (.006) | +.007 (.011) | +.011 (.008) | +.029 (.027) 24/16 |
| rk32 | T1 | −.010 (.007) | +.003 | +.012 (.006) | +.002 | +.012 | +.020 (.033) |
| rk32 | T2 | −.001 | −.008 (.004) | −.007 | −.015 | −.011 | −.042 (.039) |
| rk32 | T3 | −.003 | +.005 | +.002 | −.004 | −.003 | −.002 (.019) |
| rk32 | T4 | +.007 (.004) | +.018 (.010) | +.022 (.020) | +.046 (.034) | +.046 (.029) | +.140 (.087) 7/3 |
| 27B | all | +.004 (.003) | +.004 (.004) | +.009 (.007) | +.012 (.012) | +.009 (.010) | +.038 (.032) 20/20 |
| 27B | T2 | −.003 | −.012 (.005) | −.024 (.009) | −.048 (.018) | −.036 (.014) | −.123 (.042) 2/8 |
| 27B | T4 | +.020 (.008) | +.030 (.010) | +.048 (.015) | +.091 (.030) | +.077 (.026) | +.266 (.077) 9/1 |

The se of every cell is in `out/d/readout_d.md`.

## 3. dS_B vs cs3, split at Fb

Fb is the first call from which both arms are feasible, max(ffc_arm, ffc_cs3).

- (a) is calls 1..Fb−1: feasibility timing.
- (b) is calls Fb..40 plus the .3 final term.
- If either arm is never feasible, the whole difference counts as (a).

| arm | cell | dS_B | (a) before both feasible | (b) after | d refused / ep | d infeasible-call share |
|---|---|---|---|---|---|---|
| g40 | all | +.005 (.025) | +.020 (.015) | −.015 (.018) | −1.55 (.58) | −.031 (.024) |
| g40 | T1 | −.034 | −.001 (.031) | −.034 (.030) | −.40 (.27) | +.015 (.058) |
| g40 | T2 | −.066 | +.004 (.003) | −.070 (.056) | −.20 (.53) | −.010 (.009) |
| g40 | T3 | −.018 | +.003 (.004) | −.022 (.012) | −.40 (.56) | −.007 (.011) |
| g40 | T4 | +.139 | +.072 (.048) | +.067 (.025) | −5.20 (1.80) | −.120 (.070) |
| rk32 | all | +.029 (.027) | +.017 (.022) | +.012 (.014) | −.10 (.73) | −.016 (.025) |
| rk32 | T1 | +.020 | −.022 (.017) | +.042 (.020) | +.30 (.54) | +.035 (.027) |
| rk32 | T2 | −.042 | +.004 (.004) | −.045 (.039) | +.30 (.84) | −.010 (.012) |
| rk32 | T3 | −.002 | −.005 (.007) | +.002 (.014) | +.00 (.63) | +.012 (.016) |
| rk32 | T4 | +.140 | +.091 (.085) | +.049 (.027) | −1.00 (2.79) | −.102 (.093) |
| 27B | all | +.038 (.032) | +.032 (.023) | +.006 (.021) | −1.80 (.75) | −.039 (.026) |
| 27B | T1 | +.019 | +.002 (.020) | +.017 (.025) | −.50 (.31) | +.008 (.033) |
| 27B | T2 | −.123 | +.002 (.004) | −.124 (.042) | −.30 (.42) | −.005 (.011) |
| 27B | T3 | −.009 | +.001 (.007) | −.011 (.018) | −.70 (.50) | −.005 (.016) |
| 27B | T4 | +.266 | +.122 (.088) | +.144 (.034) | −5.70 (2.64) | −.152 (.093) |

**One problem carries much of (a).** T4_board_0044 is never feasible for cs3 and feasible in every RL arm. Its whole difference counts as (a):

| arm | S_B on T4_board_0044 | first feasible call | share of (a), all | share of (a), T4 |
|---|---|---|---|---|
| g40 | .496 | 12 | .012 of +.020 | .050 of +.072 |
| rk32 | .846 | 5 | .021 of +.017 | .085 of +.091 |
| 27B | .898 | 3 | .022 of +.032 | .090 of +.122 |

## 4. Bounds on cs3 by editing its stored q curves

The exact rules are in the `readout_d.py` docstring:

- **(i)** Every charged refused, malformed or unfinished call is removed. The remaining per-call q values move earlier, and the tail takes q_40.
- **(ii)** The first feasible call F moves to the teacher's train mean T for the family (6.43, 1.80, 2.78, 1.50).
  - This applies only when 0 < F and F > T. The rest of the curve shifts by the same number of calls, and the tail takes q_40.
  - A non-integer T interpolates linearly between floor(T) and ceil(T).
  - Never-feasible episodes are left unchanged.
  - The teacher means count episodes feasible at call 0 as 0.
- **Both**: (i) first, then (ii) on the edited curve.

| cell | S_B actual | (i) gain | (ii) gain | both gain | moved by (ii) | episodes with a no-design call |
|---|---|---|---|---|---|---|
| all (40) | .714 | +.013 (.005) | +.028 (.009) | +.032 (.009) | 15 | 22 |
| T1 | .747 | +.002 (.002) | +.041 (.029) | +.042 (.029) | 2 | 6 |
| T2 | .810 | +.000 | +.011 (.005) | +.011 (.005) | 5 | 2 |
| T3 | .745 | +.006 (.004) | +.017 (.008) | +.023 (.008) | 4 | 4 |
| T4 | .553 | +.042 (.014) | +.042 (.019) | +.051 (.018) | 4 | 10 |

- T1's (ii) gain comes from two episodes, with F = 15 and F = 22. They gain +.14 and +.27.
- T4_board_0044 is not moved by either bound. Its 0 stays in every bound column.

## 5. Start-phase mix and estimator-c weight in training

**Sources:**

- Each update's 128 start states are stored as `run2{,k}/rollouts_gpg/stepNNNNN/<uid>__s*.jsonl`.
- A start's phase follows the pool rule in `pool.py`: improve if the prefix holds a feasible incumbent. It is found by replaying the stored decisions 0..branch.at_decision−1 with `Episode.from_log(resolve=False)`.
- Gradient weight is the logged `dopt/adv_share/<family>|<phase>`. This is the cell's share of Σ|advantage| over the update's rows (`trainer.py`).

**Updates covered:**

- g40 is run2 updates 1–40.
- rk32 is run2 1–24, then run2k 25–32. run2k was seeded from run2 global_step_24.
- For every one of the 72 updates, the replayed repair count is the unique count consistent with that update's logged `signal_frac/repair`, `signal_frac/improve`, `groups` and `groups_with_signal`.

| cell | g40: share of starts | g40: share of Σ\|adv\| | rk32: share of starts | rk32: share of Σ\|adv\| |
|---|---|---|---|---|
| T1 repair | .115 | .134 | .122 | .138 |
| T2 repair | .071 | .112 | .068 | .106 |
| T3 repair | .077 | .136 | .083 | .148 |
| T4 repair | .104 | .234 | .111 | .258 |
| T1 improve | .135 | .096 | .128 | .075 |
| T2 improve | .179 | .109 | .182 | .105 |
| T3 improve | .173 | .062 | .167 | .060 |
| T4 improve | .146 | .117 | .139 | .110 |
| **repair, all** | **.368** | **.617** | **.383** | **.650** |

- Each family gets 32 starts per update.
- The repair share within each family is:

  | family | g40 | rk32 |
  |---|---|---|
  | T1 | .46 | .49 |
  | T2 | .29 | .27 |
  | T3 | .31 | .33 |
  | T4 | .42 | .44 |

- The per-update ranges are in `out/d/start_mix.md`. For example, T4 repair's share of Σ|adv| ranges from .11 to .39.

## Not given by the stored files

- Every quantity ordered was computable.
- In 9B training, a repair-phase continuation ends at its first feasible design (`harness_worker.py` `feasible_end`). The repair cells' weight is therefore all spent before feasibility. Item 5 does not split it further.
