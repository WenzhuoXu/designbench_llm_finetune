# gpk1 build (path stage 14, 12-23): readings of STAGE14_GEMINI.md against the code

Spec: `analysis/training_path_20261215/STAGE14_GEMINI.md`. The coordinator's gate (amendments 1-10) wins over the text above it.
Orchard paths: `R9=/project/community/wxu2/dopt_b1_9b`.

## Chain stages (sorted order)

| stage | body | what it does |
|---|---|---|
| `98y4a_gpk1coll_27b` | `gpk1_coll/run_gpk1c_orch.sh` | Filler: the 27B Stream 2 collection (98wf form). It holds the GPUs until `gpk1_coll/STOP` (written by `install_gpk1b.sh`) or a 10 h ceiling. |
| `98y4b_gpk1bridge_9b` | `gpk1_bcode/run_gpk1b_orch.sh` | Bridge generation with merged_fcr1g17. A: render on CPU; B: 4 vLLM shards, one per GPU; C: filters and pools. Output: `gpk1_build/bridge`. |
| `98z1_gpk1_9b` | `gpk1_s/run_98z_gpk1.sh` | Training with `impl_gpk1`; run dir `gpk1`. |
| `98z2_evalgpk1_9b` | `gpk1_s/eval_gpk1.sh` | Held-out evaluation in the 98q form. Reference: fcr1g17, stored. Own target: T4 finished S_40, paired. |

## Data

- **Turns** (`extract_gpk1.py`): `build_sgo_pools.main` (sgo1's admission rule, unchanged; this copy is identical to `sgo1_build`'s) runs over every finished Stream 1 / Stream 2 root:
  - Orchard: `cbd1_s1/s1/roots`, `cbd1_s2/s2/roots`, `sgo1_coll/s13/roots`;
  - drc: `cbd1/s1/roots` (36 roots with stage files) and `sgo1c/s13/roots` (137 DONE roots), copied to `gpk1_build/drc_s1`, `drc_s13`.

  Each admitted state gets the 27B's winning first move a_k*, read from the stored stage json: `a_star = "ACTION: ...\nPARENT: #p"`, plus its verb, parameter count and the T1pub|improve gate flag.
- **Quartiles** (`quartiles_gpk1.py`): fcr1g17's own j = 0 unguided replies on the train split, from sgo1 / sgo1L rollouts step 1. Per family: token length, repeats, bullets, forecast share, distinct moves. Output: `gpk1_build/quartiles_fcr1g17.json`.
  - Native log-likelihood q25 is taken from the bridge stage's own unguided reply z_u on the same states. Reason: the stored rollout log-probs carry presence 1.5.
- **Bridges** (`bridge_gen.py`, `bridge_select.py`):
  - Per state, 4 guided traces at T .8 / top-p .95 / presence 0, max tokens = family median + 1. The prompt is the unmodified render plus a training-only suffix that states the decided call.
  - One unguided z_u per state, with the RL sampler: T 1 / top-p .95 / top-k 20 / presence 1.5.
  - Filters (amendment 4):
    - text inside fcr1g17's range: length in [q25, median]; repeats, bullets and forecast share ≤ q75; distinct moves ≥ q25;
    - native log-likelihood ≥ q25;
    - leakage regex;
    - lift = act(z) − act(z_u) > 0;
    - the greedy answer after z on the unmodified prompt names PARENT = a_k*'s parent and the same verb.
  - Keep the top ≤ 2 by J = ½ native + ½ act.
- **Held aside:** 20 % of the admitted states, chosen by `md5(prefix_id) % 5 == 0` and never used as bridges. They form `fixed_27b.jsonl`.

## Readings (spec text that does not fit the code as written)

1. **Answer format.** The harness parser (format v2, `dopt/parse.py parse_answer`) requires a non-empty rationale, then `ACTION:`, then `PARENT: #id`. A bare `PARENT/ACTION` answer is rejected as malformed.
   - The guided answer y_g's answer part is therefore fcr1g17's own greedy rationale (generated after z on the unmodified prompt) followed by a_k*'s ACTION and PARENT, built with `dopt.parse.canonical_answer`.
   - y_g = z + CLOSE + that answer + `<|im_end|>`, every token trained.
2. **bypass_mode.** The spec says `bypass_mode: true`. The sampler's log-probs are penalised (presence 1.5), so old log-probs are recomputed at T = 1 without penalty (bypass false). This is sgo1's reading (its amendment 3) and is unchanged.
3. **LUFFY term.** The update takes exactly one optimizer step on the full batch (ppo_mini_batch_size 68 × n 8 = 544 rows ≥ the kept rows, ppo_epochs 1). At that step the actor equals the old pass, so the gradient of ρ_g m_fc 4π/(π+γ) A_g / Z_PG equals the coefficient ρ_g m_fc A_g 4γπ_old/(π_old+γ)² / Z_PG on log π.
   - That coefficient is written into the advantages tensor of the existing `dopt_sgo` loss, with sgo_b = sgo_stopw = 0.
4. **Valuer.** `sgo_value.window_value` (beam_collect.oracle, as sgo1b; amendment 8) values every target window.
   - pool_pkb1 fixed states have no stored start value sv. For T4 they get `beam_collect.start_value`'s own value: `_t4_value` over the episode's start tree `ep.nodes[:n0]`, computed in the harness at op_end.
   - The T1pub|improve gate (SET_M or ≥ 2 distinct parameters at j = 0) is applied in the trainer from the j = 0 action. It zeroes G and leaves D.
5. **Guided sessions (amendment 1).** The guided first reply is executed in the simulator by the harness like any reply. The current policy continues for the cell's remaining calls, valued by the same window value.
   - With one admitted trace, sessions 6 and 7 both carry it. Their returns are averaged and only session 6's row trains.
6. **Baselines (amendment 2).**
   - Unguided: `adv._ret_terms(G, D, K_cell)` over the valued unguided siblings. The cell's σ is an EMA .2 of RMS(A_ret) over contrasting groups, saved per step in `gpk_sigma.json`, so a repeated step reads the state of the step before it.
   - x = β/max(σ, β) A_ret, re-centred to zero sum. u is group-centred: ramp 6,400 → 8,000 to −.010, and −.010 on a model failure.
   - Guided: A_g = (G_g + D_g − mean unguided (G + D)) × the same multiplier. Trained only if A_g > 0.
   - Retirement: n_match ≥ 2. Improve cells: valid and G + D ≥ the mean of the valued guided sessions. Repair cells: valid and G > 0.
7. **ρ_g (amendment 3)** = mean response length of the group's unguided j = 0 rows / |y_g|, no clip.
8. **Sampler (amendment 7).** RL rollouts use `agent_loops_9b_pkb1.yaml` (T 1, top-p .95, top-k 20, presence 1.5, two-request decisions), as pkb1's rollouts. Presence penalty found:
   - pkb1: 1.5 (`impl_pkb1/configs/agent_loops_9b_pkb1.yaml`);
   - fcr1: 1.5 (`impl_mfr1/configs/b1_9b_fcr1.yaml:406` points to the same loop config);
   - sgo1: 1.5 (`impl_sgo1L/configs/b1_9b_sgo1.yaml:173`, same loop config).
   - The bridges' own sampler (T .8, presence 0) is the spec's 3.2 B text.
9. **Overlap (amendment 8).** sgo1L2's early passes run without the teacher: the rollout cache, balance, old-logp and reference passes on the kept rows run while the deferred value files arrive. The kept rows do not depend on the values: all j = 0 rows, guided rows included (coefficient 0 when A_g ≤ 0).
10. **Batch.** 96 slots per update:
    - T4|imp 12 fixed + 12 bridge, T4|rep 8 + 8, T1|rep 8 + 8, T1|imp 4 + 4;
    - 16 T2pub anchors, and 16 T3 anchors (12 improve + 4 repair, as sgo1);
    - n = 8.
    - Fixed slots alternate between pool_pkb1 and `fixed_27b`. A bridge cell with no unretired state gives its slot to the fixed half (amendment 5).
11. **Progress.** `progress.jsonl` mode `gpg_gpk1`. It holds pkb1's stratum-balanced v_hat = (n/K²) s_i + D_i over the fixed starts' unguided siblings (strata with ≥ 4 values), and one pooled think-budget rate over target turns and anchor replies (amendment 6). The rule is W 6, first decision at 18.

## Run record 12-23

- **Extraction:** 03:15-07:12, 24 workers. The time went into re-valuing the 84 T1pub|improve windows of the drc trees, which had no cached L_20 values.
  - 1,203 windows gave 737 admitted turns: T4|imp 422 (87 problems), T4|rep 112 (38), T1|imp 137 (9), T1|rep 66 (9).
  - enrich_missing is empty. The T1|imp gate is true on 64 of 137.
  - Reports: `orchard_copies/turns_report.json`, `pool_report.json`.
- **Stage 98y4b (07:21):** aborted in phase A, because `source $SOLV/env.sh` sets `B` to the solver dir. 98z1 and 98z2 then aborted on the missing DONE markers.
  - Reinstalled under new names, new files only (`orchard_copies/install_gpk1r.sh`):
    - `gpk1_bcode2` with `run_gpk1b2_orch.sh`, which resets B after env.sh;
    - `gpk1_s2` with ME 98z4;
    - stages 98z3_gpk1b_9b, 98z4_gpk1_9b and 98z5_evalgpk1_9b.
- **98z3 (07:27-07:46):** rendered 737 of 737 turns and generated on 594 states (1 skipped: prompt too long), giving 29 bridge states.
  - Reading the admitted texts: 9 of 32 named the guidance, as "the suggested action", "The proposed action is ...", "the planned call", "The given next call is" or "pre-decided". The phase-B leak regex lacked these phrasings.
  - 98z4 had started training on that pool at 07:46. It was stopped at step 0 by `gpk1/STOP_REQUEST` (no checkpoint), with `gpk1_eval/STOP` written first so that 98z5 did nothing.
- **bridge2:** `bridge_select2.py` re-ran phase C on the stored generations, with a wider leak rule (LEAK2) on the thinking and on the greedy rationale. Output in `gpk1_build/bridge2`.
  - Bridge states: T4|imp 12 (14 texts, 11 problems), T4|rep 7, T1|imp 0, T1|rep 2.
  - Report: `orchard_copies/bridge_report.json`.
  - T1|imp has no bridges. The coordinator was asked how training should start.
- **Filler again:** 98z6_gpk1coll2_27b from 07:56; its stop file is `gpk1_coll2/STOP`. It writes into the same `sgo1_coll/s13`; 517 of 3,594 starts were done before it began.
- **Point open with the coordinator:** the greedy check is PARENT + verb only. One admitted text (bridge2 line 1) argues for k = 180 while a_k* sets 109.05.

## Final form, bridge4 (stage 98zb, 12-23 08:40-09:12) -> HOLD

Render: 737 turns, 0 errors; fold tertile edges T1pub [1.008, 1.333, 2.0, 12.0], T4 [1.0008, 1.5, 5.317, 18.23].
Unguided reference (594 states): think median T1i 2757 / T1r 3723 / T4i 3236 / T4r 4035; native q25 -.873 / -.952 / -.956 / -.906.
Coverage (states with a reply / non-held): T1pub|improve 53/113 = .469, T1pub|repair 44/58 = .759, T4|improve 243/336 = .723,
T4|repair 56/87 = .644 -> release false; 98zc_gpk1c_9b and 98zd_evalgpk1c_9b aborted HOLD at 09:12 (both .done; a release needs
new stage names). Pass rates (each over the previous filter), all: T1i .160 (closed .563, leak .709, native .814, gate .507),
T1r .241, T4i .271, T4r .273. 1,176 replies; verb set = 27B: .621 / .313 / .620 / .368. Texts: gpk1_build/bridge4_examples/.

Release (coordinator, 12-23 after the hold): bridge4 as it is, no filter loosened. gpk1_s5 = gpk1_s4 without the release check,
run dir gpk1c2, eval gpk1c2_eval; stages 98ze_gpk1c2_9b (START 09:15:48; pool_gpk1c frozen: 396 bridge states + 143 fixed 27B)
and 98zf_evalgpk1c2_9b (reference fcr1g17).

## gpk1c2 update 1 and the gpk1d switch (12-23)

Update 1 (98ze, 09:15-10:58): step 5,642 s, gen 4,476 s (28x its floor; GPUs at 0 % from about 10:03 while T1pub op1p runs
finished); early old 236 s, ref 136 s, balance head 434 s, update_actor 681 s. Cause: harness_worker is one sequential process
per handle; op end of an sgo1 window waited for its op1p runs (_sgo_t1_prerun) and ran T4 class finishes inline, so every
session on that worker waited. Searches: 49 op1p runs (47 O(d_end), 2 O(d_0)), 36,500 solver s; T4 188 finishes, 755 s.
Guided rows executed / admitted: T1i 7/0, T1r 11/1, T4i 20/3, T4r 12/0; r_t mean .9992, clipped .0151; think budget .0625.
impl_gpk1d (sgo_defer.py; harness_worker op end returns "sgo_pending" + op sgo_value; agent_loop awaits after release;
DOPT_GPK_SGO_DEFER=1): same window_value, same caches. Switch: STOP_REQUEST "gpk1d switch" after checkpoint 1; stage
98ze2_gpk1d_9b (gpk1_s6) moved DONE / STOP_REQUEST aside and resumed gpk1c2 from step 1 at 11:00. Update 2: GPUs 100 %.

## gpk1c2 update 2 and impl_gpk1e (12-23)

Update 2 (impl_gpk1d): step 2,875 s; gen 1,692 s (3,514 tok/s, 0.56 of cap1); balance head 581 s = rollout cache save 111 s
(CPU, GPUs idle) + old 171 s + ref 138 s + value wait 161 s; update_actor 552 s. impl_gpk1e (trainer_gpk1.py only): the
rollout cache is copied and written in a thread during the early GPU passes (same file, same contents), joined before the
advantages. Body gpk1_s7, stage entry 98ze1_gpk1e_9b installed at the job boundary 193954 -> 194452
(orchard_copies/v4/install_gpk1e.sh UPLOAD_DIR entries). readouts/guided_table.py: per cell over updates S1..S2, guided rows
executed / admitted / tied / below the best unguided G+, and the 27B's stored R_T against it.

## update-2 tail and impl_gpk1f (12-23)

The last 17 prompts of update 2 (all T1pub, 136 sessions, 11:21:49-11:34:47) spent gen 39 %, simulator 10 % (21.6 s per
call), waiting between turns 51 %, plus 66 s per session from open to the first request; the first 56 prompts gen 96 %.
Cause: veRL's contiguous 6-prompt chunks per agent-loop worker with pool_gpk1's cell-ordered slots put the 24 T1pub starts on
workers 6-10 (about 15 of 48 sequential harness processes); T1pub calls 17-18 s before the op1p runs, 23-30 s during them.
impl_gpk1f = impl_gpk1d + trainer_gpk1.py (gpk1e cache thread) + pool_gpk1.py (cells interleaved over the 16 blocks, T1pub
first, each cell's slot order unchanged) + sgo_defer.py (value runs at nice 10). Body gpk1_s8, entry 98ze1_gpk1f_9b at the job
boundary (install_gpk1f.sh UPLOAD_DIR entries); impl_gpk1e / gpk1_s7 unused. Readouts: readouts/tail_split2.py, simtrend.py.
