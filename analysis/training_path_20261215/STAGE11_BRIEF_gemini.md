# Brief for Gemini: stage 11 method (12-21)

Scope: method and data only. Do not propose tests, guards, controls, ablations or diagnostic runs.

**How to work**
- No shell commands. Use file tools only; shell is denied in this mode and ends your turn.
- Read only inside `C:/Users/xuwen/designbench_llm_finetune/analysis/training_path_20261215/`. A denied read ends your turn.
- Write your answer to `C:/Users/xuwen/designbench_llm_finetune/analysis/training_path_20261215/STAGE11_GEMINI.md` first, then refine it.

## Question

Which training stage follows stage 10 (cbr1) in the 9B design-optimisation lineage, so that the lineage moves toward the owner's three completion criteria?

Stage 10 has been measured on held-out data (98s, 12-21). It also has a cause readout from stored files: `CBR1_CAUSE.md`. Read that file in full. Its three sections are the evidence this stage must answer:
- T3 (b) did not move;
- T2pub fell with no T2pub draws;
- the think-budget rate rose against the trained advantage.

The four H100s are free now, so the build starts as soon as the method is settled.

Deliver ONE stage-11 method, covering:
- training data;
- reward/credit;
- the draw over families;
- the start checkpoint;
- the stopping rule;
- its own held-out target (family, (a) or (b), reading, reference arm).

In the answer:
1. First say how the method agrees with each owner goal sentence below.
2. For each of the three sections of `CBR1_CAUSE.md` and each finding inside them, say how the method addresses it, or why it does not need to.
3. Cite primary sources (arXiv id + the section you read) for the method's basis.
4. State exactly which existing parts it reuses and which parts are new code or new data.
5. Every threshold must follow from one of these, and none may be set by eye:
   - the owner's decision form ("difference larger than its standard error");
   - the score definition;
   - a stated rule on stored records.

Bold new methods are welcome.

## Stage 10's held-out reading (98s, read at source)

d = cbr1g7 − reference. Brackets give (se over problems; se over seeds).

| family | vs fcr1g17 d | (a) | (b) | vs pkb1g18 d | vs cs3 d | (a) | (b) |
|---|---|---|---|---|---|---|---|
| T3 (stage 10's own target: (b)) | +.011 (.011; .005) | +.004 | +.007 (.011; .003) | +.010 (.014; .022) | +.034 (.030; .019) | +.030 | +.004 |
| T1pub | +.028 (.043; .048) | +.038 | −.010 | −.052 (.060; .064) | +.033 (.068; .037) | +.018 | +.016 |
| T4 | −.029 (.021; .024) | −.017 | −.012 | −.018 (.021; .033) | +.053 (.014; .009) | +.020 | +.033 |
| T2pub (not in stage 10's draw) | −.055 (.025; .019) | −.001 | −.055 (.025; .020) | −.024 (.017; .027) | +.003 (.025; .014) | +.000 | +.003 |

- **Mean S_40 per arm:**

  | family | cbr1g7 | fcr1g17 | pkb1g18 | cs3 |
  |---|---|---|---|---|
  | T3 | .667 | .656 | .657 | .633 |
  | T1pub | .405 | .377 | .457 | .371 |
  | T4 | .649 | .678 | .667 | .597 |
  | T2pub | .697 | .752 | .721 | .694 |

- **Held-out think-budget rate,** fcr1g17 → cbr1g7:

  | T1pub | T3 | T4 | T2pub |
  |---|---|---|---|
  | .054 → .141 | .074 → .121 | .084 → .115 | .005 → .022 |

- **Criterion 1** (RL beyond cs3 on all four families):
  - cbr1g7 holds on T4 and T3 (T3 only just: +.034 against se .030), not on T2pub or T1pub.
  - fcr1g17 held on T4 and T2pub.
  - No checkpoint yet holds on all four.
- **Stage 10's training run:**
  - It stopped by the think-budget rule after 8 batches. Batch rates were .094, .091, .070, .121, .122, .141, .155, .161.
  - The evaluated checkpoint is step 7.
- **PATH start rule** (PATH.md): a stage whose own-target reading is negative, or whose held-out think-budget rate is above .15 in any family, is not the next start.
  - cbr1g7's own-target reading is +.007 and its rates are all at most .141, so both cbr1g7 and fcr1g17 are allowed starts under that rule.
  - Choosing between them is part of the method; give the reason from the records.

Stage 10's setup is in `PATH_STAGE10_CBR1.md` (as built, including the first-update block) and `STAGE10_GEMINI.md` (as specified, with the coordinator gate at its end). In short:
- **Start:** merged_fcr1g17 + fresh LoRA r64/a128, lr 1e-5, KL .05.
- **T3 valuation:** both sides valued on m_cont (the unrounded fin_t3f end point).
- **T3|improve rollouts:** H = 4 with early stop and all-turn training (w_row = 1/L); a 7-regime archive warm-seeded from stored rollouts; K_T3|improve = 4.
- **T1pub|repair:** K = 1 RLOO, j = 0 only, Paprika-UCB, hard-start replay.
- **Per-cell advantage scale:** S = p95–p5 of A_ret, clipped at S_ref.
- **Draw:** 24/20/7/8/5 over T3|improve, T1pub|repair, T3|repair, T4|improve, T4|repair; T2pub 0.

## Owner's goal sentences (verbatim)

- 12-10: the model reaches a feasible point in the global optimum's convex cone (the right basin/region), then hands off to a local numerical finisher; terminal tuning is the finisher's job, not the LLM's.
- 12-16: "记得平衡模型的拓扑改进以及我们现在的停止要求 同时也要鼓励大胆的新方法 因为现在现在循规蹈矩的付酬方式不work 你要对最终方法的质量把关"
  - In English: balance large / topology-level improvement with the stop requirement; bold new methods are welcome because conventional reward payment has not worked; the coordinator gates quality.
- 12-14: one training lineage, each stage with a role (RL where RL fits, SFT where SFT fits); GPUs never idle.
- 11-25: real physical reasoning that generalises across problem types.
- 12-18: "如果不满足结果标准就想办法继续训 如果满足了就进入result collection和ablation 这是接下来的长程任务目标。"
- 12-18, the completion criteria. All are on held-out data, and each is decided by a difference larger than its standard error:
  1. RL beyond the SFT start (cs3) on all four families;
  2. end to end after the hand-off, against reference lines under the same contract and the same count of simulator calls;
  3. transfer to an unseen problem type (EngiBench Beams2D + HeatConduction2D).

## Owner's standing conditions (information)

- Each method gets one training run and one held-out measurement, compared against stored numbers.
- No paid teacher or cold-start collection without the owner.
- The model is never trained to forecast solver outputs and is never told which element matters.
- No new reply action, such as an early hand-off (owner 12-16).
- SFT after RL overwrites RL.
- Thresholds and windows follow from the score definition or a stated rule on records, never by eye.
- Training-time simulator calls (provers, local searches) on training problems are allowed for credit.
- RL has no fixed length; a flat-progress rule ends it. A think-budget rate above .15 for two updates also ends it.
- Held-out problems and the EngiBench tasks are never trained on.

## Evidence

All files are under `C:/Users/xuwen/designbench_llm_finetune/analysis/training_path_20261215/`.

- `CBR1_CAUSE.md`: stage 10 cause readout.
  - The revaluation worked, but what it paid was small moves (median G+ .015 s_P; gains of .05 or more in 4.4% of sessions).
  - Saturation of the per-cell scale makes a 2% gain and a 27% gain equal.
  - The run's own archive starts produced a third of the large gains, but were drawn late.
  - Budget-ended trajectories were dropped from the return term.
  - T2pub: longer thinking, more global shape moves, smaller improvements.
  - The think-budget rise is a policy change, against the trained advantage, in T1pub|repair, T3|improve and T4|repair.
- `PATH_STAGE10_CBR1.md`, `STAGE10_GEMINI.md`: stage 10 as built and as specified.
- `FCR1_CAUSE.md`, `PATH_STAGE9_FCR1.md`, `STAGE9_GEMINI.md`: stage 9 cause readout, as built and as specified.
- `EXR1_CAUSE.md`, `T1PUB_REPAIR_CAUSE.md`: earlier cause readouts (stages 8 and 7).
- `PATH.md`: the lineage, with each stage's recipe and its reading by its own target.
- `STAGE8_GEMINI.md`, `STAGE8_VARIANT_GEMINI.md`, `STAGE7_GEMINI.md`, `STAGE6_GEMINI.md`: earlier stage methods.
- `EVIDENCE5.md`: completion criteria, reference lines, parts that exist (section 5), not measured.
- `EVIDENCE4.md` (section 7, parts that exist), `EVIDENCE3.md`, `DONE_GEMINI.md`, `MOVES_T1pub.md`, `EVIDENCE.md`, `EVIDENCE2.md`.
