# Sibling contrasts in run2 rollouts, held-out behaviour frequencies, and the S_B value of larger per-call gains

Offline on existing files only (2026-12-08; no GPU, no new episodes).

## Data and definitions

- **Rollouts.** run2 updates 1–41: 20,992 branch decisions, 5,248 sibling groups of 4. Update 42 was partial (252 of 512 files) and is left out. run2k updates 25–39: 7,680 decisions. Source: Orchard `/project/community/wxu2/dopt_b1_9b/{run2,run2k}/rollouts_gpg/`.
- **Unit.** One sibling group: the 4 replies to one branch state.
- **Outcomes.**
  - r1 = call-1 reward (improve: objective gain / s_P; repair: 0.5 × violation reduction, plus 0.5 on reaching feasibility).
  - R = 2-call return as trained (γ = .95).
  - r1 matches the trainer readout exactly at step 5.
- **Phase.** Taken from the branch state: improve if an incumbent is held, otherwise repair.
- **Estimator.**
  - Within-group difference b = Σ x̃ỹ / Σ x̃², where x̃ and ỹ are deviations from the group means.
  - CR1 se clustered by start state (`from_episode @ at | problem`).
  - For continuous features: within-group Spearman, se from clusters.
  - Share of within-group variance: pooled within-group OLS on all features, R² and adjusted R².
- **Periods.** r2 = 1–41; r2a = 1–20; r2b = 21–41; rk = run2k 25–39.
- **Consistent (★).** |b / se| ≥ 2 in r2, and the same sign in r2a, r2b and rk.
- **Features (rule-based, from the action and design diff).**
  - verb; number of primitives; number of design params changed.
  - relative step: median |Δ| / scale, where scale is the param range per family (T3 lengths use the spec pitch; T4 positions use the board size from the brief).
  - same verb / same param as the previous move; reversed direction on the same param.
  - revisit; parent = incumbent or latest node; topology / material / rotate change.
  - think tokens, forced close, refused, not executed.
- **Code.** `sibfeat.py`, `sib_extract.py` and `sib_analyse.py`; full tables in `out/sib_effects.md` and `out/sib_effects.json`.

## Part 1 — within-group effects (run2, with run2k as a separate column)

### Group outcome spread and share of within-group variance explained

| family | phase | groups r2 / rk | r1 mean r2 | best-of-4 − mean r2 | r1 = 0 share | R² within, r1 (adj), r2 | R² within, r1 (adj), rk |
|---|---|---|---|---|---|---|---|
| T1 | improve | 706 / 270 | .0245 | .0232 | .73 | .010 (.000) | .063 (.036) |
| T2 | improve | 938 / 353 | .0175 | .0166 | .55 | .028 (.020) | .036 (.014) |
| T3 | improve | 912 / 318 | .0080 | .0087 | .69 | .032 (.022) | .055 (.026) |
| T4 | improve | 763 / 249 | .0230 | .0207 | .59 | .062 (.050) | .062 (.027) |
| T1 | repair | 606 / 210 | .0511 | .0523 | .75 | .048 (.035) | .061 (.021) |
| T2 | repair | 374 / 127 | .2403 | .2030 | .25 | .130 (.112) | .163 (.114) |
| T3 | repair | 400 / 162 | .1909 | .1257 | .28 | .199 (.182) | .287 (.249) |
| T4 | repair | 549 / 231 | .3043 | .2640 | .48 | .420 (.410) | .460 (.439) |

In the improve phase, the best sibling in a group gets on average about twice the group-mean call-1 reward (best − mean ≈ mean). The rule-based features explain 1–6 % of the within-group variance (adjusted 0–5 %). In the repair phase they explain 5–42 %; T4 is dominated by refusals.

### Improve phase: consistent features (★), b on r1 (se); n = groups where siblings differ

| family | feature | prevalence | n | r2 | r2a | r2b | rk | b on R, r2 |
|---|---|---|---|---|---|---|---|---|
| T1 | relative step ≥ 50 % | .205 | 324 | −.0116 (.0036) | −.0118 (.0060) | −.0115 (.0037) | −.0107 (.0074) | −.0103 (.0041) |
| T1 | SET_W | .150 | 256 | −.0086 (.0034) | −.0086 (.0057) | −.0085 (.0030) | −.0054 (.0027) | −.0116 (.0052) |
| T1 | SET_M | .073 | 129 | −.0095 (.0044) | −.0115 (.0071) | −.0078 (.0052) | −.0053 (.0029) | −.0036 (.0042) |
| T1 | Spearman log step (groups) | cont | 294 | −.201 (.038) | −.157 (.056) | −.255 (.051) | −.216 (.058) | −.142 (.029) |
| T2 | SET_LE_RADIUS | .135 | 279 | −.0089 (.0018) | −.0072 (.0024) | −.0104 (.0027) | −.0022 (.0035) | −.0068 (.0024) |
| T2 | SET_CAMBER | .136 | 199 | +.0067 (.0030) | +.0010 (.0036) | +.0119 (.0048) | +.0075 (.0089) | +.0093 (.0043) |
| T2 | 2–3 params changed | .409 | 546 | −.0040 (.0015) | −.0031 (.0021) | −.0050 (.0021) | −.0003 (.0029) | −.0006 (.0019) |
| T2 | Spearman log think | cont | 577 | −.072 (.023) | −.029 (.033) | −.116 (.032) | −.007 (.038) | −.053 (.021) |
| T2 | Spearman log step | cont | 570 | −.081 (.029) | −.112 (.040) | −.043 (.041) | −.139 (.044) | +.006 (.023) |
| T3 | SET_RADIUS | .738 | 462 | +.0050 (.0012) | +.0046 (.0012) | +.0052 (.0020) | +.0032 (.0014) | +.0078 (.0016) |
| T3 | MOVE_JOINT | .130 | 292 | −.0049 (.0011) | −.0042 (.0008) | −.0056 (.0021) | −.0012 (.0004) | −.0062 (.0012) |
| T3 | INSTALL_MEMBER | .024 | 75 | −.0027 (.0009) | −.0043 (.0025) | −.0019 (.0005) | −.0012 (.0012) | −.0062 (.0016) |
| T3 | bundle (≥ 2 primitives) | .863 | 200 | +.0064 (.0021) | +.0041 (.0018) | +.0085 (.0035) | +.0098 (.0062) | +.0055 (.0032) |
| T3 | 2–3 params changed | .262 | 423 | +.0028 (.0012) | +.0011 (.0013) | +.0040 (.0018) | +.0046 (.0036) | +.0013 (.0010) |
| T3 | 1 param changed | .118 | 148 | −.0036 (.0018) | −.0010 (.0008) | −.0056 (.0030) | −.0094 (.0097) | −.0002 (.0014) |
| T3 | > 9 params changed | .192 | 376 | −.0030 (.0015) | −.0002 (.0015) | −.0059 (.0026) | −.0022 (.0012) | −.0001 (.0017) |
| T3 | not executed | .025 | 75 | −.0118 (.0045) | −.0078 (.0038) | −.0166 (.0085) | −.0088 (.0040) | −.0164 (.0078) |
| T3 | forced close | .084 | 240 | −.0023 (.0011) | −.0016 (.0015) | −.0028 (.0016) | −.0013 (.0007) | −.0017 (.0016) |
| T3 | Spearman log step | cont | 446 | −.160 (.031) | −.124 (.044) | −.188 (.042) | −.186 (.050) | −.047 (.025) |
| T4 | refused | .087 | 180 | −.0196 (.0063) | −.0238 (.0111) | −.0148 (.0043) | −.0190 (.0078) | −.0126 (.0048) |
| T4 | not executed | .118 | 225 | −.0200 (.0051) | −.0230 (.0092) | −.0167 (.0036) | −.0227 (.0070) | −.0129 (.0042) |
| T4 | revisit | .029 | 55 | −.0157 (.0041) | −.0128 (.0064) | −.0174 (.0054) | −.0250 (.0127) | −.0085 (.0068) |
| T4 | REMOVE_SPREADER | .180 | 222 | +.0203 (.0067) | +.0177 (.0104) | +.0227 (.0077) | +.0289 (.0098) | +.0136 (.0075) |
| T4 | topology change | .246 | 236 | +.0195 (.0063) | +.0166 (.0102) | +.0221 (.0077) | +.0352 (.0109) | +.0106 (.0068) |
| T4 | bundle (≥ 2 primitives) | .549 | 409 | +.0100 (.0030) | +.0108 (.0052) | +.0092 (.0027) | +.0070 (.0043) | +.0067 (.0019) |
| T4 | PLACE | .137 | 232 | −.0100 (.0030) | −.0094 (.0029) | −.0107 (.0046) | −.0124 (.0034) | +.0008 (.0030) |
| T4 | MOVE_SINK | .084 | 175 | −.0071 (.0016) | −.0067 (.0019) | −.0075 (.0025) | −.0068 (.0040) | −.0086 (.0032) |
| T4 | forced close | .032 | 77 | −.0117 (.0044) | −.0177 (.0104) | −.0089 (.0040) | −.0107 (.0106) | +.0072 (.0101) |

Not consistent in the improve phase:

- **Think ≥ 4000 tokens in T1:** −.0068 (.0028) in r2, but +.0006 (.0020) in rk.
- **log think in T1, T3 and T4:** Spearman within ±.05.
- **Revisit:** not present in T1–T3.
- **Same or reversed direction:** not significant in any family.

### Repair phase: consistent features (★), b on r1 (se), r2

| family | features |
|---|---|
| T1 (606 groups) | SET_CC +.021 (.007); SET_L −.036 (.014); not executed −.021 (.008); 4–9 primitives −.046 (.020); Spearman log step −.204 (.039) |
| T2 (374) | step ≥ 50 % −.170 (.030); SET_CAMBER +.124 (.023); MOVE_CP −.105 (.025); step 10–25 % +.080 (.019); > 9 params changed +.098 (.028); same verb as previous +.086 (.028); log think +.037 (.016) per log unit; Spearman log step −.207 (.050); Spearman log params changed +.270 (.064) |
| T3 (400) | SET_RADIUS +.088 (.014); topology change −.146 (.029); INSTALL_MEMBER −.134 (.033); MOVE_JOINT −.114 (.030); refused −.080 (.016); bundle +.066 (.017); material change +.062 (.020); log think +.038 (.017) |
| T4 (549) | refused −.478 (.039); PLACE −.276 (.037); SET_REGION_K +.232 (.049); MOVE_SINK +.156 (.050); parent = latest node +.148 (.052); forced close −.121 (.035); think ≥ 4000 −.091 (.028); Spearman log think −.104 (.035) |

## Part 2 — held-out frequency per decision, and cs3 per-call outcome by feature

- **Arms.** 40 held-out episodes per arm: cs3 seed 0, run2 step 24, run2 step 40, run2k step 32.
- **Shares.** Share of improve-phase (or repair-phase) calls carrying the feature.
- **cs3 hit.**
  - Improve: the incumbent objective improves.
  - Repair: first feasible design.
  - Call count in parentheses.
- **Gain.** Objective gain / s_P per call, cs3.
- **Code and full table.** `heldout_feats.py`, `part2_table.py`; `out/part2.md`.

| family | feature | n calls cs3 / s24 / s40 / rk32 | share cs3 | s24 | s40 | rk32 | cs3 hit with (n) / without (n) | cs3 gain per call with / without |
|---|---|---|---|---|---|---|---|---|
| T1 impr | step ≥ 50 % | 356 / 345 / 350 / 342 | .277 | .327 | .227 | .237 | .23 (97) / .34 (253) | .0122 / .0152 |
| T1 impr | step < 2 % | " | .091 | .029 | .060 | .098 | .53 (32) / .28 (318) | .0073 / .0151 |
| T1 impr | SET_W | " | .197 | .139 | .246 | .257 | .23 (70) / .32 (286) | .0010 / .0173 |
| T1 impr | SET_M | " | .070 | .099 | .051 | .067 | .60 (25) / .28 (331) | .0035 / .0149 |
| T1 impr | think ≥ 4000 | " | .197 | .348 | .546 | .111 | .17 (70) / .33 (286) | .0025 / .0170 |
| T1 impr | forced close | " | .014 | .070 | .211 | .006 | .00 (5) / .30 (351) | 0 / .0143 |
| T2 impr | SET_LE_RADIUS | 383 / 380 / 387 / 387 | .107 | .147 | .116 | .106 | .37 (41) / .38 (342) | .0142 / .0170 |
| T2 impr | SET_CAMBER | " | .065 | .097 | .116 | .129 | .28 (25) / .39 (358) | .0451 / .0147 |
| T2 impr | 2–3 params changed | " | .460 | .386 | .344 | .322 | .34 (174) / .42 (204) | .0185 / .0156 |
| T2 impr | think ≥ 4000 | " | .167 | .163 | .413 | .093 | .23 (64) / .41 (319) | .0086 / .0183 |
| T2 impr | forced close | " | .016 | .011 | .119 | .010 | .00 (6) / .38 (377) | 0 / .0170 |
| T3 impr | SET_RADIUS | 375 / 375 / 378 / 370 | .840 | .715 | .680 | .803 | .37 (315) / .03 (60) | .0072 / .0009 |
| T3 impr | MOVE_JOINT | " | .064 | .141 | .090 | .073 | .00 (24) / .33 (351) | 0 / .0066 |
| T3 impr | INSTALL_MEMBER | " | .008 | .016 | .019 | .014 | .00 (3) / .31 (372) | 0 / .0062 |
| T3 impr | bundle | " | .856 | .853 | .770 | .886 | .27 (321) / .56 (54) | .0054 / .0109 |
| T3 impr | 2–3 primitives | " | .237 | .293 | .294 | .214 | .43 (89) / .28 (286) | .0117 / .0044 |
| T3 impr | 1 param changed | " | .113 | .142 | .216 | .091 | .73 (41) / .27 (321) | .0143 / .0054 |
| T3 impr | > 9 params changed | " | .265 | .118 | .075 | .213 | .16 (96) / .38 (266) | .0017 / .0081 |
| T3 impr | not executed | " | .035 | .008 | .019 | .024 | .00 (13) / .32 (362) | 0 / .0064 |
| T3 impr | forced close | " | .072 | .083 | .193 | .051 | .11 (27) / .33 (348) | .0021 / .0065 |
| T3 impr | step 25–50 % | " | .114 | .158 | .189 | .168 | .12 (40) / .36 (311) | .0028 / .0071 |
| T4 impr | refused | 325 / 364 / 372 / 365 | .178 | .107 | .099 | .181 | .00 (58) / .34 (267) | 0 / .0495 |
| T4 impr | PLACE | " | .188 | .192 | .175 | .145 | .07 (61) / .33 (264) | .0071 / .0484 |
| T4 impr | MOVE_SINK | " | .062 | .080 | .124 | .079 | .05 (20) / .30 (305) | .0064 / .0429 |
| T4 impr | REMOVE_SPREADER | " | .258 | .212 | .263 | .260 | .33 (84) / .27 (241) | .0482 / .0380 |
| T4 impr | bundle | " | .615 | .516 | .522 | .584 | .24 (200) / .35 (125) | .0534 / .0202 |
| T4 impr | forced close | " | .012 | .030 | .142 | .011 | .00 (4) / .29 (321) | 0 / .0412 |
| T4 repair | refused | 75 / 36 / 28 / 35 | .493 | .389 | .214 | .543 | .00 (37) / .11 (38) | – |
| T4 repair | PLACE | " | .653 | .556 | .321 | .714 | .02 (49) / .12 (26) | – |
| T4 repair | think ≥ 4000 | " | .413 | .639 | .750 | .429 | .00 (31) / .09 (44) | – |

Held-out repair-phase calls are few for cs3 (T1 44, T2 17, T3 25, T4 75). The repair rows for T1–T3 are in `out/part2.md`.

## Part 3 — S_B after scaling every improving call's gain (cs3 seed 0, 40 held-out episodes, scale of record)

| family | n | improving calls | S_B (k = 1) | dS_B k = 1.25 | dS_B k = 1.5 | dS_B k = 2.0 | problems at q_B = 1, k = 1 / 1.25 / 1.5 / 2.0 |
|---|---|---|---|---|---|---|---|
| T1 | 10 | 107 | .747 | +.077 (.027) | +.095 (.032) | +.106 (.034) | 1 / 7 / 7 / 9 |
| T2 | 10 | 145 | .810 | +.051 (.020) | +.074 (.027) | +.090 (.029) | 4 / 7 / 8 / 9 |
| T3 | 10 | 117 | .745 | +.057 (.006) | +.096 (.010) | +.135 (.015) | 0 / 4 / 7 / 7 |
| T4 | 10 | 92 | .553 | +.025 (.004) | +.048 (.009) | +.087 (.016) | 0 / 1 / 1 / 2 |
| total | 40 | 461 | .714 | **+.052 (.009)** | **+.078 (.011)** | **+.104 (.012)** | 5 / 19 / 23 / 27 |

The se is across problems within the family (n = 10), or across all 40 for the total. The one-seed measurement se of the held-out comparison is .027.

How the cases were handled:

- **Improving call.** Any call where the incumbent objective changes while an incumbent is already held. The incumbent trajectory is `dopt.score.trajectory` with the measurement's problem files.
- **T1–T3 (linear scale).** o′_j = o′_{j−1} + k (o_j − o_{j−1}), compounding along the episode. Calls with no change carry o′_{j−1}.
- **T4 (log scale of record).** o′_j = o′_{j−1} · (o_j / o_{j−1})^k, so the scaled cost cannot reach zero or go negative. If any value were ≤ 0 the code falls back to the linear rule; no T4 call needed it.
- **Not scaled.** The supplied design and the first-feasibility call keep their objective: there is no earlier incumbent to measure a gain from.
- **Caps.** q comes from `dopt.score.q_of`, which clips at the better witness, so no further cap is applied.
  - Saturation at q = 1 is what limits the larger factors in T1 and T2: 9 of 10 problems reach q_B = 1 at k = 2.
- **Never feasible.** T4_board_0044 is never feasible (S_B = 0 at every k, 0 improving calls) and stays in the n = 10.
- **Check.** k = 1 reproduces cs3's S_B per problem exactly (max |diff| = 0).
- **Code and results.** `gain_scale.py`; drc `/home/wxu/dopt_9b/rl9beval/sib/gain_scale.json`.

## Three sentences

1. **What sibling contrasts would teach.** In run2's improve-phase groups the consistently winning behaviours are:
   - T1: smaller relative steps (within-group Spearman −.20, se .04) and fewer SET_W / SET_M moves.
   - T2: SET_CAMBER over SET_LE_RADIUS, avoiding 2–3-parameter changes (each ≤ .009 per call), and shorter thinking and smaller steps (Spearman −.07 and −.08).
   - T3: SET_RADIUS bundles over MOVE_JOINT / INSTALL_MEMBER, executed replies without forced closes, and smaller steps (Spearman −.16).

   Together these features explain 1–3 % of the within-group variance in T1–T3 improve calls (adjusted 0–2 %).
2. **Whether cs3 already does them on held-out.** cs3 mostly already sits on the favoured side: SET_RADIUS .84, MOVE_JOINT .064, INSTALL_MEMBER .008, forced close .014 / .016 / .072 (T1 / T2 / T3), think ≥ 4000 .197 / .167 (T1 / T2).
   - The exceptions are T1, where 28 % of improve calls take steps ≥ 50 % and 20 % use SET_W, and T2, where SET_LE_RADIUS (.107) outnumbers SET_CAMBER (.065).
   - run2 step 40 moved think ≥ 4000 (T1 .55, T2 .41) and forced closes (T1 .21, T3 .19) the wrong way; run2k step 32 brought them back to or below cs3.
   - In cs3's own held-out calls, several contrasts reverse:
     - T3 single-parameter calls hit .73 vs .27 (gain per call .0143 vs .0054).
     - T3 bundles hit .27 vs .56 (.0054 vs .0109).
     - T1 SET_M hits .60 vs .28, though its gain per call is lower (.0035 vs .0149).
3. **The S_B ceiling.** Multiplying every improving call's incumbent gain in cs3's 40 held-out episodes by 1.25 / 1.5 / 2.0 raises S_B by +.052 (se .009) / +.078 (.011) / +.104 (.012). The one-seed measurement se is .027.
