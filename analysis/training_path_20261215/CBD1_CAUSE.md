# CBD1_CAUSE — cause readout of stage 12 (cbd1g19)

Written 2026-12-22. Every number comes from stored files only, read on CPU on Orchard (srun --overlap in job 192776). No model was run and no model judged anything. All checks are deterministic row checks.

**Paths**
- R9 = `/project/community/wxu2/dopt_b1_9b`.
- Scripts: `analysis/small_base_scout/rl9b_orchard/rl_newsets/rs1k/up_p8/orchard/cbd1_prep/cause/cbd1_cause.py` and `cbd1_cause2.py`.
- Outputs: `$R9/cbd1_build/cause/out1/`. The summary files are copied locally to `cbd1_prep/cause/out1/` with these md5s:
  - Q1.json ab46b674
  - Q2.json 143b26bb
  - Q3.json 4d663e15
  - F_train_form.json 5123e0a2
  - V_verbs_raise.json bfb8914f
  - P_peng.json bcd442ec
  - Q5_peng.txt 047cb137

**Sources**
- Training: `$R9/cbd1e/progress.jsonl` (19 updates) and `$R9/cbd1_s5d/data/{pairs.jsonl,plan.json}` (1,201 pairs).
- Loss code: `impl_cbd1` `trainer._cbd_coefficients` and `losses.compute_policy_loss_dopt_cbd`.
- Held-out episodes, the same problems and seeds in both arms:
  - cbd1: `$R9/cbd1e_eval/meas/runs/sft/episodes_{fam}/cbd1_qwen35_9b_g19/`.
  - fcr1g17: `$R9/fcr1_eval/meas/runs/sft/episodes_{fam}/fcr1_qwen35_9b_g17/`.
  - Counts: T1pub 12 episodes (4 problems × 3 seeds); T2pub, T3 and T4 30 episodes each (10 problems × 3 seeds).
- Held-out differences below are cbd1 − fcr1g17, averaged per problem over seeds, with se over problems.
- Consistency check: the S_B differences recomputed from the episode footers match `cbd1e_eval/tables/pair3_cbd1_vs_fcr1g17_*`:
  - T1pub −.056
  - T2pub −.138
  - T3 −.030
  - T4 −.020

**Not stored, so not measured**
- The anchor replies generated during training: `$R9/cbd1e/rollouts_cbd` is empty.
- Per-token log-probs and per-pair S, σ or margin.
- KL per family.

## 1. What the update trained

### Loss form
Taken from `_cbd_coefficients` and `compute_policy_loss_dopt_cbd`.

Each pair gets four span weights w. Here a+ is the number of masked-in y+ answer tokens.

| span | w per token |
|---|---|
| y+ think | a+/z+ |
| y+ answer | 1 |
| y− think | a+/z− |
| y− answer | a+/a− |

How the weights combine:
- Every span therefore carries a total weight of a+, and Z = Σ 2a+. Within each side, the think span and the answer span each carry half of the weight.
- S = Σ w (log π − log π_ref).
- margin = β(S+ − S−), with β = .1, and σ = sigmoid(−margin).

Per-token gradient coefficient on log π, for each loss term:

| term | tokens | coefficient |
|---|---|---|
| DPO | y+ / y− | +σβ·w/Z / −σβ·w/Z |
| LUFFY | y+ only | (w/Z)·πγ/(π+γ)², γ = .1 |
| KL (coefficient .05, low_var_kl) | anchor tokens only | pair tokens carry no KL |

### Per-update values
Source: Q1.json, which uses the logged means and each update's own batch from plan.json.

| update | σ | margin | dpo_loss | S+ | S− | π+ (mean) | kl_loss |
|---|---|---|---|---|---|---|---|
| 1 | .500 | .000 | .693 | 0 | 0 | .684 | 0 |
| 3 | .541 | −.198 | .843 | 11.9 | 13.8 | .674 | .0005 |
| 5 | .599 | −.718 | 1.319 | 31.2 | 38.4 | .672 | .0030 |
| 10 | .567 | −.962 | 1.719 | 44.5 | 54.1 | .691 | .0144 |
| 13 | .632 | −1.207 | 1.905 | 49.7 | 61.8 | .693 | .0198 |
| 16 | .586 | −.961 | 1.775 | 52.8 | 62.4 | .692 | .0224 |
| 19 | .507 | −.209 | 1.186 | 49.5 | 51.6 | .695 | .0207 |

### Side totals (coefficient summed over a side's tokens)

**DPO**
- σβ = .050–.063 on y+ (up) and the same amount on y− (down), at every update.

**LUFFY at the logged mean π**
- π/(π+.1) is .870–.874. The estimate of .87 is right, but .87 is the value of the LUFFY loss, not its gradient.
- The gradient factor πγ/(π+γ)² at the mean π is **.110–.113** per update.
- Over π in [0, 1] this factor ranges from .083 (at π = 1) to .25 (at π = .1), so it is at least .083 at any π.
- Per-token π is not stored, so the exact value over tokens is not measured.
- On y+ the LUFFY gradient is therefore about 2× the DPO gradient (.11 against .05–.06), not 15×.

**y+ against y−**
- y+ receives about .16–.17 upward in total; y− receives .05–.06 downward.

**KL**
- KL is 0 at update 1.
- An upper bound from the logged kl_loss uses mean |∂KL/∂log π| ≤ √(2·kl_loss), the small-deviation form of low_var_kl.
- That bound gives a total of at most .001 (update 2) rising to .0106 (update 16). It is spread over 214k–304k anchor tokens per update (`cbd/anchor_resp_tokens`).

### Per token (× 1e-6, mean w of each span)

| span | tokens per batch | mean w | DPO per token | LUFFY per token (mean π) |
|---|---|---|---|---|
| y+ think | 52.8k–82.0k | .13–.17 | .32–.48 | .67–1.04 |
| y+ answer | 8.2k–11.6k | 1.00 | 2.3–3.1 | 4.8–6.7 |
| y− think | 65.7k–94.9k | .11–.16 | .26–.44 | 0 |
| y− answer | 8.5k–10.5k | .96–1.15 | 2.4–3.2 | 0 |

- An answer token carries 6–9× the coefficient of a think token.
- Each span holds half of its side's weight.

### S split
- Splitting S+ and S− into think and answer spans, or by family or stream, needs per-pair or per-token log-probs.
- Only the update means are logged (`cbd/S_pos_mean`, `cbd/S_neg_mean`), so the split is **not measured**.
- The logged per-batch family counts (`cbd/pairs_{fam}`) are the only per-family training statistic.

## 2. Why S− rose with S+: overlap and lengths

Source: Q2.json, from token ids in pairs.jsonl decoded with the merged_fcr1g17 tokenizer.

### Lengths (tokens, mean over pairs)

| family / stream | n | think y+ | think y− | answer y+ | answer y− | y− think longer | masked think y+ / y− |
|---|---|---|---|---|---|---|---|
| T1pub s1 | 169 | 795 | 707 | 138 | 126 | .39 | .18 / .17 |
| T1pub s3 | 57 | 2,810 | 3,751 | 160 | 162 | .72 | .05 / .04 |
| T3 s1 | 158 | 990 | 861 | 318 | 252 | .35 | .14 / .12 |
| T3 s2 | 18 | 838 | 713 | 281 | 155 | .39 | .10 / .13 |
| T3 s3 | 163 | 2,908 | 4,428 | 219 | 271 | .71 | .08 / .07 |
| T4 s1 | 629 | 871 | 829 | 140 | 127 | .42 | .17 / .19 |
| all | 1,201 | 1,247 | 1,443 | 177 | 165 | .46 | .15 / .15 |

T1pub s2 (4 pairs) and T4 s2 (3 pairs) are in Q2.json.

### Overlap within a pair (token 4-grams)

| family / stream | share of y− think tokens covered by a y+ 4-gram | reference: y− of another pair, same family and stream | Jaccard within pair / reference | rationale before ACTION, coverage |
|---|---|---|---|---|
| T1pub s1 | .187 | .063 | .037 / .009 | .161 |
| T1pub s3 | .259 | .116 | .034 / .012 | .124 |
| T3 s1 | .266 | .136 | .049 / .013 | .159 |
| T3 s3 | .286 | .186 | .037 / .017 | .122 |
| T4 s1 | .211 | .061 | .040 / .008 | .155 |
| all | **.228** | **.092** | .040 / .010 | .150 |

- Within a pair, y− shares 2.5× more 4-gram content with y+ than with an unrelated pair of the same family. That shared content is .23 of the y− think tokens.
- No reference was computed for the answer spans.

### Form of the training thoughts
Source: F_train_form.json.

| marker | y+ | y− | s3 thoughts only |
|---|---|---|---|
| "I commit to" | .60 | .56 | 0 |
| opening "Design …" / "The current design …" | .58 | .61 | — |
| "Let me" | .18 | .20 | ≈1.0 |
| bullet lines per thought | 3.0 | 3.7 | T3: y+ 7.5, y− 14.1; T1pub: y+ 6.2, y− 9.1 |

### What this rules out and what it leaves open
- The shared tokens get up from the y+ side (DPO and LUFFY) and down from the y− side (DPO only).
- Section 1 gives a total of about .16–.17 up against .05–.06 down.
- How much of the S− rise runs through this shared content needs per-token log-probs, so it is **not measured**.

## 3. Held-out behaviour: cbd1 against fcr1g17

Sources: Q3.json and V_verbs_raise.json. Notes on the measures:
- A "raise" is a feasible solve that becomes the incumbent.
- Gain per raise is |Δobjective|/|previous incumbent objective| between consecutive feasible incumbents.
- Step size is the median of |Δ|/|old| over the numeric design entries changed against the parent.

### T2pub (10 problems; S_B −.138, se .023)

| measure | cbd1 | fcr1g17 | d (se) |
|---|---|---|---|
| step size per solve (median relative) | .177 | .428 | −.251 (.107) |
| solves with a sizing verb (SET_WEIGHT, SCALE_THICKNESS, …) | .547 | .419 | +.128 (.035) |
| solves with MOVE_CP / SET_CAMBER (geometry) | .533 | .593 | −.060 (.044) |
| edits per solve | 1.47 | 1.25 | +.23 (.09) |
| numeric entries changed per solve | 3.52 | 3.15 | +.37 (.11) |
| feasible solves | .937 | .931 | +.007 (.017) |
| raise rate | .487 | .524 | −.037 (.028) |
| raises (count over 30 episodes) | 504 | 541 | |
| gain per raise, mean / median | .0145 / .0084 | .0205 / .0113 | |
| think tokens | 2,106 | 2,354 | −248 (83) |
| answer tokens | 163 | 172 | −9 (6) |

Verb shares: SET_WEIGHT .156 vs .054; SCALE_THICKNESS .165 vs .120; MOVE_CP .539 vs .593.

### T3 (10 problems; S_B −.030, se .017)

| measure | cbd1 | fcr1g17 | d (se) |
|---|---|---|---|
| feasible solves | .449 | .343 | +.107 (.011) |
| raise rate | .438 | .312 | +.126 (.013) |
| raises (count) | 480 | 335 | |
| gain per raise, mean / median | .0096 / .0035 | .0177 / .0102 | |
| class moves (installed / material / offset vs parent) | .097 | .194 | −.097 (.031) |
| class moves after first feasible: n, feasible, raised | 82, 18, 16 | 199, 38, 25 | |
| non-class solves after first feasible: n, raised | 1,030, 479 | 908, 325 | |
| class moves before first feasible | .629 | .454 | +.174 (.079) |
| SET_MATERIAL before first feasible | .543 | .331 | +.213 (.091) |
| MOVE_JOINT share | .034 | .091 | |
| SET_MATERIAL share | .046 | .072 | |
| SET_RADIUS share | .954 | .887 | |
| edits per solve | 6.35 | 7.15 | −.79 (.57) |
| step size | .166 | .155 | +.011 (.008) |
| think tokens | 3,612 | 3,373 | +239 (204) |

In T3, cbd1 has more feasible calls and more raises, but each raise gains about a third as much at the median.

### T4 (10 problems; S_B −.020, se .021)

| measure | cbd1 | fcr1g17 | d (se) |
|---|---|---|---|
| think tokens | 4,362 | 3,348 | +1,014 (184) |
| think-budget hits | .111 | .087 | +.024 (.022) |
| solves with a geometry verb (PLACE / MOVE_SINK / ROTATE) | .315 | .222 | +.093 (.025) |
| class moves (spreader configuration vs parent) | .472 | .401 | +.071 (.076) |
| class moves: n, feasible, raised | 482, 186, 174 | 367, 155, 152 | |
| non-class solves: n, raised | 526, 206 | 587, 260 | |
| feasible solves | .452 | .505 | −.053 (.041) |
| refused replies | .144 | .190 | −.046 (.034) |
| raises (count) | 350 | 382 | |
| gain per raise, mean / median | .148 / .111 | .159 / .124 | |
| step size | .726 | .961 | −.235 (.233) |

Verb shares: REMOVE_SPREADER .424 vs .348; PLACE .216 vs .142.

### T1pub (4 problems; S_B −.056, se .100)

| measure | cbd1 | fcr1g17 | d (se) |
|---|---|---|---|
| edits per solve before first feasible | 4.52 | 2.42 | +2.10 (.71) |
| numeric entries changed before first feasible | 4.10 | 2.36 | +1.74 (.55) |
| feasible solves (all) | .247 | .231 | +.016 (.090) |
| raise rate after first feasible | .275 | .207 | +.039 (.008) |
| step size after first feasible | .263 | .343 | −.047 (.018) |
| gain per raise, mean / median | .136 / .037 | .076 / .064 | |
| think tokens | 3,303 | 3,610 | −307 (429) |
| think-budget hits | .018 | .054 | −.036 (.012) |

Verb shares: SET_W .446 vs .245; SET_BIAS .296 vs .154; SET_L .181 vs .068.

### Reply form
Pattern matches on the reasoning text, per decision.

| marker | T1pub | T2pub | T3 | T4 |
|---|---|---|---|---|
| "I commit to" (cbd1 / fcr1) | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| opening "Design …" / "The current design …" | .041 / .035 | .051 / .264 (−.213, se .045) | .466 / .416 | .122 / .247 (−.125, se .046) |
| "Let me" | .97 / .98 | .97 / .98 | .97 / .98 | .97 / .99 |
| "Wait" / "Hmm" / "Actually" | .99 / .99 | .94 / .97 | .93 / .95 | .97 / .97 |
| bullet lines per reply | 53.0 / 6.4 | 28.4 / 8.1 | 39.6 / 10.3 | 44.5 / 4.9 |
| answer opens with "Rationale" | .013 / .133 | .049 / .231 | .139 / .292 | .034 / .185 |

- The condensed voice of the training thoughts is absent from the held-out replies in every family, T2pub included. "I commit to" appears in .60 of y+ thoughts and in no reply.
- The opening "Design …" became rarer on T2pub and T4.
- The change that does appear is bullet lists: 3.5–9× more lines than fcr1g17.
  - That is also more than the training thoughts carry (3.0 for y+, 3.7 for y−).
  - Only the s3 y− thoughts come close (9.1 in T1pub, 14.1 in T3).
- The answer now rarely opens with "Rationale".
- Anchor reply length during training rose from 3,344 to 4,163 tokens per row (`cbd/anchor_resp_tokens`/64, updates 1 → 19; 4,755 at update 16). The anchor texts themselves are not stored.

## 4. T2pub: no pairs, still −.138

**What reached T2pub during training**
- T2pub entered training only as anchors: 16 of the 64 anchor rows at every update (`cbd/anchor_rows_T2pub`).
- The anchor KL is logged over all families only. Its upper-bound total (section 1) rose from 0 to .0106.
- KL on T2pub rows alone is **not measured**.
- The T2pub anchor think-budget rate was 0 at 18 of 19 updates (.0625 at update 8).

**Which behaviours carry the −.138** (section 3, T2pub)
- The step size fell to .41× (.177 against .428; d −.251, se .107).
- Sizing verbs rose (+.128, se .035); SET_WEIGHT went from .054 to .156.
- Feasibility did not change (.937 against .931).
- There were 7% fewer raises (504 against 541) and 29% less gain per raise at the mean (.0145 against .0205; median .0084 against .0113).

**Per problem** (10 problems, all with a negative d S_B)
- Step size fell on 8 of 10 problems.
- Correlation of d S_B over the 10 problems:
  - with d step size: +.31
  - with d raise rate: −.49
  - with d sizing share: −.05
  - with d think: +.14
- Ten problems are too few for these correlations to separate the behaviours; which of them causes the loss is not measured.

## 5. T1pub Peng_ACBC: calls 1–40

Sources: P_peng.json and Q5_peng.txt.

| seed | arm | first feasible call | feasible calls | edits per call | calls with Ts margin at the −1e6 sentinel | calls violating vos_abs | think tokens |
|---|---|---|---|---|---|---|---|
| 0 | cbd1 | none | 0 / 39 | 4.4 | 35 | 38 | 3,610 |
| 0 | fcr1g17 | 25 | 4 / 39 | 1.8 | 6 | 9 | 3,969 |
| 1 | cbd1 | none | 0 / 39 | 5.7 | 17 | 39 | 4,750 |
| 1 | fcr1g17 | 9 | 19 / 40 | 2.2 | 3 | 7 | 2,934 |
| 2 | cbd1 | none | 0 / 38 | 8.8 | 13 | 18 | 3,576 |
| 2 | fcr1g17 | 32 | 3 / 39 | 2.1 | 11 | 23 | 4,527 |

**cbd1**
- cbd1 edits 2–4× as many parameters per call in every seed.
- Seed 1 makes relative changes of 9 to 24 (|Δ|/|old|) at calls 4, 7, 11, 13, 15 and 18, mostly SET_M. Seed 2 reaches 14–23 edits per call at calls 3–6.
- In seed 0, 35 of 39 calls return the Ts sentinel. SET_W appears in 33 of 39 calls and SET_CC in 24.
- Other outcomes:
  - seed 0: one divergence ("no slew rate");
  - seed 1: one divergence and one revisit;
  - seed 2: a malformed reply (no PARENT line), a refused SET_BIAS of 42 (range 1–40), and a revisit.

**fcr1g17**
- fcr1g17 changes 1–4 parameters per call.
- In seed 1 it reaches feasibility at call 9 with mostly single SET_W / SET_M edits.

## Facts only

1. The update pushes y+ up with a total coefficient of about .16–.17: DPO σβ .05–.06 plus LUFFY .11 at the mean π. It pushes y− down with .05–.06.
   - The .87 is the LUFFY loss value; its gradient factor is .11 (at least .083 at any π).
   - Answer tokens carry 6–9× the per-token coefficient of think tokens.
2. Within a pair, y− shares .23 of its think tokens in 4-grams with y+, against .09 for an unrelated pair.
   - y− thoughts are longer in the s3 stream (.71–.72 of pairs) and shorter in s1.
3. The S split by span, family or stream, the per-family KL and the anchor texts are not stored: not measured.
4. The held-out replies do not carry the condensed voice in any family ("I commit to" 0 everywhere). They carry 3.5–9× more bullet lines, and their answers rarely open with "Rationale".
5. T2pub: the step size fell to .41×, sizing verbs rose by +.13, feasibility was unchanged, raises fell by 7% and gain per raise by 29%. All 10 problems lost.
6. T3: more feasible calls (+.107) and more raises (+.126), but the median gain per raise is .0035 against .0102. Class moves were halved after feasibility.
7. T4: think length rose by +1,014 tokens and geometry verbs by +.093. The S_B difference is within se.
8. T1pub Peng_ACBC: cbd1 is never feasible in 40 calls in any seed. It edits 4.4–8.8 parameters per call against 1.8–2.2.
