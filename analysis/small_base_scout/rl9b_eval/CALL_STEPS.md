# Step size of incumbent improvements, held-out seed 0 (coordinator 12-07 13:50)

CPU only, existing episodes: drc job j3103, `call_steps.py` via `run_steps.sh`. Output is in drc
`/home/wxu/dopt_9b/rl9beval/breakdown/steps.{md,json}`.

## Definitions

- **Improvement:** a charged call that replaced an existing feasible incumbent. First feasibility is counted apart: it
  happens 17–19 times in calls 1–10 and 0–3 times later.
- **dq:** the q gain at the scale of record. q is capped at 1.
- **du:** the objective gain divided by s_P. s_P is reward.py's `objective_scale`: |design #0 objective|, or the family
  unit (pool_v1_9b/family_units.json) for the 5 T4 repair starts.
- **Pooling:** rates and sizes are pooled over charged calls. du means are dominated by a few large steps, so read the
  medians.

## 27B RL g24 vs base 27B s0, all families

| window | impr rate RL / base | dq mean RL / base | dq median RL / base | du median RL / base | refused RL / base |
|---|---|---|---|---|---|
| 1–10 | .280 / .315 | .039 / .048 | .009 / .023 | .0377 / .0579 | .040 / .045 |
| 11–20 | .395 / .328 | .024 / .022 | .010 / .010 | .0099 / .0062 | .010 / .020 |
| 21–30 | .404 / .307 | .009 / .012 | .003 / .006 | .0030 / .0070 | .018 / .020 |
| 31–40 | .472 / .345 | .005 / .012 | .002 / .005 | .0008 / .0043 | .038 / .013 |
| 1–40 | .387 / .324 | .017 / .023 | .003 / .008 | .0040 / .0104 | .026 / .024 |

**Per family, calls 1–40:**

| family | impr rate RL / base | du median RL / base |
|---|---|---|
| T1 | .340 / .268 | .0031 / .0159 |
| T2 | .500 / .445 | .0115 / .0161 |
| T3 | .340 / .255 | .0017 / .0065 |
| T4 | .368 / .328 | .0020 / .0037 |

**Same distance from the reference.** The bin is the incumbent's q before the call. All families pooled:

| q before | impr rate RL / base | dq median RL / base | du median RL / base |
|---|---|---|---|
| < .6 | .399 / .362 | .003 / .005 | .0233 / .0436 |
| .6–.8 | .428 / .328 | .006 / .018 | .0040 / .0162 |
| ≥ .8 | .408 / .353 | .002 / .005 | .0012 / .0036 |

**q of the incumbent at calls 5, 10, 20, 30 and 40:**

| | q@5 | q@10 | q@20 | q@30 | q@40 |
|---|---|---|---|---|---|
| RL | .524 | .623 | .782 | .817 | .840 |
| base | .476 | .689 | .761 | .798 | .854 |
| RL − base, paired (se) | +.048 (.043) | −.066 (.033) | +.021 (.032) | +.019 (.036) | −.014 (.026) |

**Think tokens per decision, improving vs not improving:** RL 4,589 vs 5,680; base 6,443 vs 7,391.

**Reading.** At the same incumbent q the RL policy improves more often: .40–.43 per call against .33–.36. Its steps are
smaller, with median du a quarter to a half of base's in every q bin and every family. The two effects about cancel:
- q is level with base at calls 20–30 and −.014 at call 40;
- the one clear gap is at call 10, −.066 (se .033).

So the data show "smaller steps at the same level", not "behind early and catching up late".

## 9B RL run2 g24 vs cs3 s0, all families

| window | impr rate RL / cs3 | dq mean RL / cs3 | dq median RL / cs3 | du median RL / cs3 | refused RL / cs3 |
|---|---|---|---|---|---|
| 1–10 | .250 / .200 | .042 / .057 | .017 / .023 | .0545 / .0531 | .062 / .140 |
| 11–20 | .315 / .338 | .023 / .030 | .013 / .014 | .0161 / .0264 | .035 / .037 |
| 21–30 | .320 / .290 | .015 / .015 | .009 / .008 | .0119 / .0091 | .058 / .052 |
| 31–40 | .323 / .325 | .010 / .008 | .004 / .005 | .0057 / .0053 | .035 / .055 |
| 1–40 | .302 / .288 | .021 / .025 | .009 / .008 | .0138 / .0128 | .048 / .071 |

**Same distance from the reference:**

| q before | impr rate RL / cs3 | du median RL / cs3 |
|---|---|---|
| < .6 | .355 / .290 | .0426 / .0482 |
| .6–.8 | .308 / .297 | .0123 / .0186 |
| ≥ .8 | .333 / .362 | .0057 / .0058 |

**q of the incumbent:**

| | q@5 | q@10 | q@20 | q@30 | q@40 |
|---|---|---|---|---|---|
| RL | .472 | .630 | .717 | .766 | .797 |
| cs3 | .461 | .588 | .718 | .785 | .810 |
| RL − cs3, paired (se) | +.011 (.043) | +.042 (.036) | −.000 (.038) | −.019 (.033) | −.014 (.032) |

Per family, RL − cs3 at q@40:

| family | RL − cs3 at q@40 (se) |
|---|---|
| T1 | −.077 (.097) |
| T2 | −.070 (.040) |
| T3 | −.041 (.019) |
| T4 | +.134 (.058) |

**Think tokens, improving vs not improving:** RL 2,179 vs 3,342; cs3 1,829 vs 2,947.

**Reading.** The 9B RL policy does not show the 27B pattern:
- step sizes are close to cs3's (median du .0138 vs .0128);
- the improvement rate is close (.302 vs .288);
- its gain is early, at q@10 +.042, and fades by call 30.

## Common to all four policies

Decisions that improve the incumbent think less than decisions that do not, by 900–1,100 tokens for the 27B arms and
1,100–1,200 for the 9B arms.
