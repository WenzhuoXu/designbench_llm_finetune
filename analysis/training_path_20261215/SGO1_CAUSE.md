# SGO1_CAUSE — why think length grew in sgo1 and sgo1L (stored files only)

Order: coordinator 12-23 ~02:30. The order allowed no generation, no new scoring and no GPU. All readouts ran on CPU via
`srun --overlap --jobid 193954` on Orchard. The 98y3 stage on the GPUs was left alone.

Inputs:
- the rollout and teacher caches of sgo1 update 5 and sgo1L update 6 (`rollout_cache/gpg_step{5,6}.pt`,
  `teacher_step{5,6}.pt`);
- `sgo_records.jsonl` of both runs;
- the episode logs `rollouts_sgo/step0000{1..6}` of both runs;
- the code in `impl_sgo1L/dopt_rl` (trainer_sgo.py, losses_sgo.py, teacher_worker.py).

Scripts and outputs are in [sgo1_cause/](sgo1_cause/):
- `cause_cache.py` covers items 1-3. It rebuilds g, g_eff, spans, Z, b_f, σ, u and the length term with the formulas of
  each run's trainer.
- `cause_text.py` covers item 4 and picks the item 5 pairs.
- `show.py` prints the tables.
- `look_tc.py` checks the close position.
- `sgo1_u5.json`, `sgo1L_u6.json`, `text.json` and `pairs/` hold the outputs.

**Δ used here.** The caches keep only the log-prob of the token the student sampled, not its p_stop at think positions.
The think Δ here is therefore Δ' = (lpT − log(1−pT)) − lpS. That is the trainer's Δ without the student's −log(1−pS)
term. At think positions the student's p_stop is ~0 (see 6a), so the term is ~0. The used coefficient is
c = g_eff·(clamped or centred Δ')/Z, exactly as in each run's code:
- sgo1: bad0 clamp only, no centring;
- sgo1L: bad0 → min(0, Δ'), else Δ' − b_f.

Rows: G = 192 target trajectories (j = 0 rows) per update. 85 (sgo1) and 98 (sgo1L) of them have g_eff > 0 and a
teacher pass.

## Main lines

1. **No term moves the stop decision away from the reference, and the files show it did not move.**
   - The OPD think term is stop-neutral by construction (A = c, B = −c), and the close token is not scored.
   - The length term and u_i act on log π of the sampled tokens. Their gradient on the stop logit is a·p_t at
     continuation tokens and a·(1−p_t) at the close.
   - In the cache the student's p_stop at its own close is .98-1.00 (median 1.00), and ~0 elsewhere. Both factors are
     therefore ~0.
   - The stop-Bernoulli KL to the reference has weight β_KL/G = 2.6e-4 per think position. That is ≈3,400 times the
     length term's per-token coefficient at λ = .5 (λσ|ℓ̃|/(G|T|) ≈ 7.6e-8 with σ = .73, |ℓ̃| = .2, |T| = 5,000).
   - At balance, the length term can shift a stop logit by only about 3×10⁻⁴ nats from the reference's.
   - Recorded mean shift of p_stop (student − reference) over think positions: 5e-7 to 3e-5 in every record of both runs.
2. **The stop follows the content, and the content changed.** These are counts on the same start states, update 1 against
   updates 5-6, for both runs and both families:
   - more calculation lines per reply (T4 sgo1L 23.5 → 35.0, T1pub 29.9 → 42.1);
   - more repeats of an already computed quantity per reply (.23 → 1.05 and .30 → 1.56);
   - more forecasts per reply (2.2 → 4.0 and 7.0 → 11.7);
   - no more distinct candidate moves per reply (2.95 → 3.01, 3.03 → 3.00), and fewer per 1,000 tokens (.75 → .55,
     .75 → .61).

   In all six pairs read in full, the longer reply reaches an action of the same kind. The extra tokens go to restating
   given state, re-deriving quantities from scratch, repeated "reconsider" cycles over the same options, and forecasts.
3. **Where the OPD push goes (sgo1L).**
   - After the family centring, the largest positive sums of the used coefficient sit on calculation tokens: digits,
     ".", "=", " (", "-", "²", "+".
   - Among paragraph openers, "Let" (n 732) and "So" (n 265) get the largest positive sums.
   - The largest negative sums sit on deliberation tokens: "...", "Hmm", " could", " maybe", " Actually", "Alternatively",
     "Better", "Option(s)", "If", "What". Conclusion words "OK" and "Call" are also pushed down.
   - In sgo1, with no centring, Δ' is negative on nearly every token (mean −.25 to −.30). The push is down on everything,
     most on the most frequent tokens.
   - The teacher model's own replies on these episodes are longer than the student's: 5,610 think tokens for T4 and
     4,666 for T1pub, with 30% and 24% at budget, against the 9B's 3,959 and 4,040 at update 1.
4. **The longest replies get no distillation.** g_eff = 0 on every budget row, so those rows get no teacher pass. The
   longest quarter of rows (mean 7,976 think tokens in sgo1L u6; all 8,001 in sgo1 u5) has OPD sum 0. The only signals
   on those rows are u, the length term and the KL terms.
5. **The length term pays closed against budget, not short against long.** e is 1 on budget rows and 0 below 4,000
   tokens, and it is centred per group. Mean row length coefficient by think length, sgo1L u6:

   | rows | 0-2k | 2-4k | 4-6k | 6-8k |
   |---|---|---|---|---|
   | closed | +7e-4 | +5e-4 | +4e-4 | −1e-4 |
   | budget | −2e-4 | −7e-4 | −4e-4 | −1e-4 |

   The term therefore reinforces the content of closed replies up to ~6,000 tokens. Through log π it acts on content,
   not on the stop (line 1).
6. **Anchors have no term with leverage on the stop.**
   - The stop KL is applied only to target rows; anchors get only veRL's token KL to the reference.
   - That KL has the same p_t leverage on the stop as line 1.
   - Applied per token, an anchor token weighs 227× (T2pub) and 107× (T3) a target token in the KL: β_anc/Z_f =
     1.07e-5 and 5.0e-6 against β_KL/Z_tgt = 4.69e-8.
   - Recorded token KL at update 5: anchors .0054/.0048, targets .0058/.0061. The anchors drifted as much as the targets.

---

## Item 1 — teacher advantage by distance to the student's `</think>` (closed rows with a teacher pass)

Mean raw Δ' and mean used Δ per think token:

| run | family | rows | last 50 | 51-200 | 201-500 | rest |
|---|---|---|---|---|---|---|
| sgo1 u5 | T4 | 66 | −.327 / −.332 | −.258 / −.261 | −.255 / −.261 | −.246 / −.257 |
| sgo1 u5 | T1pub | 19 | −.319 / −.321 | −.300 / −.305 | −.266 / −.271 | −.281 / −.287 |
| sgo1L u6 | T4 | 65 | −.264 / −.113 | −.240 / −.092 | −.259 / −.111 | −.228 / −.077 |
| sgo1L u6 | T1pub | 33 | −.258 / +.041 | −.286 / +.012 | −.315 / −.017 | −.298 / +.000 |

Token counts per bin are in the JSONs (sgo1L T4: 2,487 / 7,852 / 15,569 / 246,107).

**The files show:**
- In sgo1 the 50 tokens before the close carry a more negative Δ than the rest (−.33 against −.25).
- In sgo1L, near-close and rest are about equal raw. After centring, T1pub near-close tokens get a small positive used
  Δ (+.04).
- Both act on log π^cont, which is stop-neutral (line 1).

**p_stop at the close:**
- Student, at the token where it closed, = exp(rollout log-prob): mean .983 (sgo1 T4), 1.000 (sgo1 T1pub), .990
  (sgo1L T4), 1.000 (sgo1L T1pub). Median 1.000 in all four.
- Teacher, mean over the last 200 positions before the close: .0000 (sgo1, both), .0001 (sgo1L T4), .0000 (sgo1L T1pub).

**The files cannot show:**
- The teacher's p_stop *at* the student's close token. `teacher_worker.py` stores neither lp nor pstop at positions
  whose token id is ≥ VOCAB_SHARED, and `</think>` is one of them. These are the 197 NaN entries of the step-6 cache.
- The precise teacher p_stop before the close. pstop is recorded as 0 when `</think>` is not among the teacher's top 5
  (amendment 6). The ~0 means only that the teacher never had `</think>` in its top 5 in those 200 positions.
- The student's p_stop over the last 200 tokens. Only the sampled token's log-prob is cached. The records give only the
  mean shift against the reference (line 1).

## Item 2 — which tokens carry the push (sum of the used think coefficient, ×1e6)

Full lists (40 + 40, with counts, mean used Δ and mean position) are in `sgo1_u5.json` / `sgo1L_u6.json` under
`item2_all` and `item2_para`.

**sgo1L u6, all think tokens:**
- Largest positive: "." 6,095 (n 35,159, Δ +.11), "0" 4,431, "1" 3,919, " " 3,000, "2" 2,595, "5" 2,476, "3" 2,251,
  "4" 1,943 … "=" 917 (n 4,540, Δ +.15), " (" 603, "\n\n" 593, "-" 580, " is" 514, " me" 513, … " So" 142, "²" 102.
- Largest negative: "..." −634 (n 471, Δ −.75), " could" −340, " sink" −338, "Hmm" −333 (Δ −.87), " at" −328, " xm" −324,
  " board" −304, " with" −286, " components" −280, " Hmm" −269, " center" −268, " near" −257, " must" −251, " maybe" −224,
  " since" −222, " fine" −212, " Actually" −195, " better" −183.

**sgo1L u6, first token after a paragraph break:**
- Positive: "Let" +39.5 (n 732, Δ +.08), "So" +14.3 (n 265), "Board", "Constraints", "F", "Need", "Maybe", "Step" (n 1),
  "Oh", "Gain".
- Negative: "Hmm" −332.9 (n 209, Δ −.87), "Alternatively" −164.6, "I" −120.0, "Also" −94.7, "Better" −72.2,
  "What" −71.8, "OK" −67.5 (Δ −.99), "At", "If", "Alternative", "Cost", "That", "Call" −53.5 (n 10, Δ −2.62),
  "The", "Key", "This", "For", "Components", "Now", "Or", "Options".

**sgo1 u5:**
- All tokens: the negative list is the most frequent tokens, by volume: "." −4,904, "," −2,188, " " −2,088, digits,
  " U", "\n\n", " at", " x", " k". Positive sums are ≤ 10 and sit on rare words.
- Paragraph openers: all strongly pushed down, the largest being "Hmm" −283, "Actually" −167, "The", "Let", "Alternatively",
  "I", "Also", "What", "Alternative", "Cost", "Better", "OK" (Δ −1.25), "Check" (Δ −1.15).

**Conclusion against further step (from reading the lists):**
- Words that open a conclusion are not uniformly pushed down. In sgo1L, "OK" and "Call" are pushed down while "So" is
  pushed up. In sgo1, every opener is pushed down.
- Words that open a further step or calculation are pushed up in sgo1L: "Let", digits, "=", " (" and "Need".
- Words that open an alternative or a hesitation are pushed down in both runs: "Hmm", "Alternatively", "Alternative",
  "Or", "Options", "What", "If", "Could", "...".

## Item 3 — per-row sums against think length

Per-row sum of the used OPD think coefficient, closed rows with a teacher pass (n per bin):

| run | 0-2k | 2-4k | 4-6k | 6-8k | corr(length, sum) |
|---|---|---|---|---|---|
| sgo1 u5 | −4e-4 (16) | −1.3e-3 (31) | −1.8e-3 (21) | −4.2e-3 (17) | −.69 T4, −.66 T1pub |
| sgo1L u6 | −1e-4 (12) | −4e-4 (34) | −9e-4 (25) | −4e-4 (27) | −.09 T4, −.04 T1pub |

Budget rows: 0 in both runs (g_eff = 0). In sgo1 the OPD put more negative total on longer closed replies, because the
coefficient is per token over Z with no per-row normaliser and Δ' < 0. The sgo1L centring removed that.

Term sums for the shortest and longest quarter of rows (all families; per row; KL is given as its weight β·L_i/Z_tgt,
because reference log-probs are not cached):

| run | quarter | think tokens | OPD think | OPD answer | u | length | token-KL weight | stop-KL weight | g_eff |
|---|---|---|---|---|---|---|---|---|---|
| sgo1 u5 | shortest | 1,921 | −6e-4 | 0 | 0 | — | 1e-4 | .50 | .34 |
| sgo1 u5 | longest | 8,001 | 0 | 0 | −1e-4 | — | 4e-4 | 2.08 | 0 |
| sgo1L u6 | shortest | 2,315 | −2e-4 | −1e-4 | +1e-4 | +4e-4 | 1e-4 | .60 | .56 |
| sgo1L u6 | longest | 7,976 | 0 | 0 | −1e-4 | −2e-4 | 4e-4 | 2.08 | .04 |

Per-family quarters are in the JSON (`item3_quarters`).

Recorded |coefficient| shares, sgo1L records for updates 2-5:
- length term .045, .088, .223, .159;
- OPD .82, .72, .59, .61.

The length term was a fifth of the log π mass from update 4, while its leverage on the stop stayed ~0 (line 1).

## Item 4 — what the added text is (learner j = 0 replies, episode logs)

Definitions:
- think tokens: the 9B tokenizer on the reasoning text;
- calculation line: a line containing "=" (not "==");
- candidate move: a distinct domain action call VERB(args) written in the reasoning;
- repeat: a "=" line whose left-hand side already appeared in the same reply;
- forecasts: `sgo_forecast.forecast_spans`.

The coordinator's count (16.7 → 22.2 per 1,000) counted "=" characters, so its scale differs from the line count here.

All replies of each update (128 T4, 64 T1pub per update); per reply, with per 1,000 tokens in brackets:

| run | family | update | think tokens | budget | "=" lines | moves | repeats | forecasts |
|---|---|---|---|---|---|---|---|---|
| sgo1 | T4 | 1 | 3,735 | 9 | 22.1 (5.91) | 2.49 (.67) | .34 (.09) | 2.15 (.58) |
| sgo1 | T4 | 5 | 5,022 | 34 | 32.4 (6.45) | 2.22 (.44) | 1.43 (.28) | 3.52 (.70) |
| sgo1 | T1pub | 1 | 3,949 | 4 | 27.4 (6.94) | 3.16 (.80) | .22 (.06) | 6.48 (1.64) |
| sgo1 | T1pub | 5 | 5,986 | 24 | 47.1 (7.87) | 4.03 (.67) | 1.44 (.24) | 9.48 (1.58) |
| sgo1L | T4 | 1 | 3,959 | 12 | 23.5 (5.94) | 2.95 (.75) | .23 (.06) | 2.24 (.57) |
| sgo1L | T4 | 6 | 5,466 | 32 | 35.0 (6.40) | 3.01 (.55) | 1.05 (.19) | 3.97 (.73) |
| sgo1L | T1pub | 1 | 4,040 | 4 | 29.9 (7.39) | 3.03 (.75) | .30 (.07) | 6.98 (1.73) |
| sgo1L | T1pub | 6 | 4,915 | 11 | 42.1 (8.56) | 3.00 (.61) | 1.56 (.32) | 11.73 (2.39) |
| 27B prefix (same episodes) | T4 | — | 5,610 | 216/724 | 25.9 (4.61) | 2.86 (.51) | .49 (.09) | 5.48 (.98) |
| 27B prefix (same episodes) | T1pub | — | 4,666 | 284/1,196 | 26.2 (5.61) | 3.10 (.66) | .23 (.05) | 9.06 (1.94) |

Same start states (header branch from_episode@at_decision present at both updates; 2-5 states and 8-20 replies per cell):

| run | family | comparison | states | think tokens | "=" lines | moves | repeats | forecasts |
|---|---|---|---|---|---|---|---|---|
| sgo1 | T4 | u1 → u5 | 3 | 4,867 → 5,089 | 23.0 → 31.2 | .75 → 1.75 | 0 → .25 | 2.1 → 3.3 |
| sgo1 | T1pub | u1 → u5 | 4 | 4,432 → 6,657 | 30.6 → 48.4 | 4.06 → 4.75 | .19 → 1.12 | 4.8 → 9.6 |
| sgo1L | T4 | u1 → u5 | 2 | 3,183 → 4,637 | 11.6 → 24.6 | 2.12 → 2.88 | 0 → .38 | 1.6 → 2.6 |
| sgo1L | T4 | u1 → u6 | 5 | 5,963 → 6,693 | 32.7 → 45.9 | 4.90 → 3.70 | 0 → 1.00 | 1.2 → 2.3 |
| sgo1L | T1pub | u1 → u5 | 4 | 5,209 → 6,549 | 38.9 → 48.2 | 3.94 → 5.06 | .12 → .50 | 8.3 → 8.4 |
| sgo1L | T1pub | u1 → u6 | 4 | 3,840 → 5,446 | 27.3 → 46.3 | 2.69 → 2.88 | .06 → 1.50 | 7.7 → 13.6 |

**The files show:**
- The added text is mostly calculation lines and repeated quantities. Repeats per reply rise 3-6×.
- Forecasts rise in proportion to length or a little faster.
- Distinct candidate moves per reply stay level, and per 1,000 tokens they fall.
- The pattern is the same in sgo1 and sgo1L.

**The files cannot show:** whether the OPD content push (item 2) caused these changes. That needs a counterfactual that
the stored files do not contain. Matched-state cells are small (2-5 states).

## Item 5 — six pairs read in full (sgo1L, same start state, update 1 against update 5/6)

Pairs were chosen as the middle three of the length gains among same-state pairs where both replies closed and the later
one was longer (3 candidates in T4, 6 in T1pub). Texts are in `sgo1_cause/pairs/`.

- **T4_1** (T4_board_0073@12, 1,466 → 3,489 tokens, u5). Both replies end on the same probe: lower fill region A2. The u5
  reply spends its extra tokens re-deriving the three regions' costs, computing the resistance of a design with no
  copper (which the record already shows failed), and re-deriving the pad/component geometry three times before
  returning to that probe.
- **T4_2** (T4_board_0000@5, 1,293 → 4,408, u6). The u1 reply finds the overlap behind the refusal and fixes the vertical
  gaps. The u6 reply writes out all footprint bounds, then a full mass and cost table for four materials that its chosen
  action (a placement-only probe with no material) does not use. It also gets U3's span wrong (39.9-42.1 for a 4.1 mm
  part at 41.0), which leaves a 0.95 mm gap to U4, under the 1 mm rule.
- **T4_3** (T4_board_0105@7, 2,554 → 6,796, u5). The u1 reply moves U1 toward the pads as a single probe. The u5 reply
  re-derives costs, re-explains the failed column-D removal, maps every component to its region and plans a three-part
  relocation. It finds a U2/U5 overlap and a fix, but its final bundle leaves U5 in place, so that overlap remains.
- **T1pub_1** (HoiLee_AFFC@33, 2,403 → 6,257, u5). The u1 reply reasons from the PM/cap data to reduce both compensation
  caps in one bundle. The u5 reply restates all eleven spec margins twice, traces the netlist device by device, computes
  the slewing current, and cycles through output multipliers 16/24/32 before choosing the most aggressive one (32).
- **T1pub_2** (Leung_DFCFC1@33, 2,955 → 6,971, u5). The u1 reply proposes one probe (mirror 24 at bias 20). The u5 reply
  goes over the same three designs (#30-#32) four times, retraces the design lineage and writes "I've been going in
  circles". It ends with a three-knob bundle that includes mirror 32, which its own notes say collapsed gain before, and
  it gives #31's mirror as both 8 and 16.
- **T1pub_3** (Leung_DFCFC1@33, another episode, 1,490 → 6,999, u6). The u1 reply picks a three-knob bundle (bias 12,
  mirror 22, caps 30/7). The u6 reply re-reads the netlist (first with the wrong pin order, then corrected), works
  through square-law current, the mirror topology and settling estimates, and weighs bias 10/20/30 against mirror 16-32
  before choosing one change (bias 20). It states SR/Ts forecasts along the way: 32 forecast sentences against 3.

## Item 6 — the code

Read in `impl_sgo1L/dopt_rl/trainer_sgo.py` (`_compute_advantage`, lines ~555-731 of the local copy) and `losses_sgo.py`.

**a. Sign and scope of the length term.**
- The sign is as intended: ℓ̃ = −(e − group mean e), so long and budget rows get a negative coefficient.
- Scope: T_i is the j = 0 row's think positions plus `</think>`. For unclosed rows it is the whole response.
- The term is applied through the full log π(y_t) with per-token coefficient λσℓ̃/(G|T_i|).
- Its gradient on the stop logit: a·(1−p_tc) at the close and −a·p_t at each continuation token. With the student's
  p_stop at the close .98-1.00 and ~0 before it, both are ~0.
- The term's mass therefore lands on content tokens: REINFORCE on the whole reply. It does not land on the stop.
- The 1/|T_i| normaliser makes the row total independent of length, so a long row's tokens each get a smaller push.

**b. The stop-Bernoulli KL.**
- S_t = β_KL/G = 2.6e-4 on every think position and the close of target rows, toward the reference (the adapter-off
  pass, merged_fcr1g17).
- Its stop-logit gradient is S·p(1−p)(logit p − logit q).
- Against the length term's a·p, balance is reached at |logit p − logit q| ≈ a/S ≈ 3×10⁻⁴ nats.
- The stop hazard is thus pinned to the reference's hazard given the content. The records agree: p_stop shift ≤ 3.3e-5.
- The OPD term is stop-neutral by construction, and the close token is not OPD-scored. The teacher therefore has no
  say on the stop either.

**c. Normaliser of the anchor KL and anchor against target weight as applied.**
- Per token: W = β_anc/Z_f on anchors (1.07e-5 T2pub, 5.0e-6 T3 at sgo1L u6) against β_KL/Z_tgt = 4.69e-8 on targets.
- As applied, an anchor token weighs 227× (T2pub) and 107× (T3) a target token.
- Per family total: .5 per anchor family against .05 for all targets.
- Anchors get no stop KL, no OPD, no u and no length term. Their only restoring force is the token KL, whose leverage
  on the stop is the same p_t factor.
- **The files show:** anchor token KL grew in step with the targets' (.0054/.0048 against .0058/.0061 at update 5).
- **The files cannot show:** the anchors' own stop shift (it is not recorded for anchors).

**d. g_eff = 0 on budget rows.** The longest replies are never scored by the teacher. Half of the T4 trajectories at
sgo1L u6 had a budget reply (63 rows with budget_any; 27 in T1pub).

**e. OPD per-token normalisation.**
- c is per token over Z, with no per-row normaliser.
- In sgo1, where Δ' < 0, this put more negative total on longer closed rows (corr −.69).
- In sgo1L the b_f centring removed the correlation (−.09).
- The two runs grew at the same pace with and without that length-correlated content push.

**Answer to item 6.** Nothing in the code pushes the stop later in any family. What the code does fix is that:
- the stop hazard is held at the reference's, conditional on content (b);
- every term that could have paid a shorter reply acts only on content (a);
- the longest replies get no teacher signal (d).

Content that adds calculation lines, repeats and forecasts before a decision then lengthens the reply at an unchanged
per-position stop hazard. The files are consistent with this but cannot prove it (item 4).

## Not measured / not stored

- The teacher's p_stop at the student's close token: not stored (VOCAB_SHARED filter).
- The teacher's p_stop below its top 5: not stored.
- The student's p_stop at think positions: not stored. The records give only the mean shift against the reference.
- Reference token log-probs per row: not cached, so item 3 gives the KL weight rather than the KL term's coefficient.
- The anchors' stop shift: not recorded.
- Causal attribution of the content change to any single term: cannot be shown from stored files.
