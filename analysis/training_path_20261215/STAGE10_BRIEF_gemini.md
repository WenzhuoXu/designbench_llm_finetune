# Brief for Gemini: stage 10 method (12-21)

Scope: method and data only. Do not propose tests, guards, controls, ablations or diagnostic runs.

**How to work**
- No shell commands. Use file tools only; shell is denied in this mode and ends your turn.
- Read only inside `C:/Users/xuwen/designbench_llm_finetune/analysis/training_path_20261215/`. A denied read ends your turn.
- Write your answer to `C:/Users/xuwen/designbench_llm_finetune/analysis/training_path_20261215/STAGE10_GEMINI.md` first, then refine it.

## Question

Which training stage follows stage 9 (fcr1) in the 9B design-optimisation lineage, so that the lineage moves toward the owner's three completion criteria? Stage 9 has been measured on held-out data (98q, 12-21) and has a cause readout from stored files: `FCR1_CAUSE.md`. Read it in full; its four findings are the evidence this stage must answer.

The four H100s are free now, so the build starts as soon as the method is settled.

Deliver ONE stage-10 method, covering:
- training data;
- reward/credit;
- the draw over families;
- the start checkpoint;
- the stopping rule;
- its own held-out target (family, (a) or (b), reading, reference arm).

In the answer:
1. First say how the method agrees with each owner goal sentence below.
2. Say, for each of the four findings of `FCR1_CAUSE.md`, how the method addresses it, or why it does not need to.
3. Cite primary sources (arXiv id + the section you read) for the method's basis.
4. State exactly which existing parts it reuses and which parts are new code or new data.
5. Every threshold must follow from the owner's decision form ("difference larger than its standard error"), from the score definition, or from a stated rule on stored records. None may be set by eye.

Bold new methods are welcome.

## Stage 9's held-out reading (98q, read at source; d = fcr1g17 − reference, se over problems; se over seeds)

| family | vs pkb1g18 d | (a) | (b) | vs cs3 d | (a) | (b) |
|---|---|---|---|---|---|---|
| T3 (stage 9's own target: (b)) | −.001 (.018; .022) | −.002 | +.001 (.017; .022) | +.024 (.032; .014) | +.025 | −.002 |
| T1pub | −.080 (.037; .082) | −.073 (.042; .077) | −.007 | +.006 (.067; .074) | −.022 | +.027 |
| T4 | +.011 (.020; .011) | +.018 | −.007 | +.081 (.023; .031) | +.038 | +.043 |
| T2pub (not in stage 9's draw) | +.031 (.015; .014) | +.000 | +.031 | +.058 (.027; .007) | +.001 | +.057 |

Criterion 1 (RL beyond cs3 on all four families) therefore holds on T4 and T2pub, not on T3 or T1pub.

Stage 9 setup is in `PATH_STAGE9_FCR1.md` (as built) and `STAGE9_GEMINI.md` (as specified). In short: start merged_pkb1g18 + fresh LoRA r64/a128, lr 1e-5, KL .05; draw T3|improve 24, T1pub|repair 20, T3|repair 7, T4|improve 8, T4|repair 5; T3|improve class-basin return via fin_t3f with gate C(root) ≠ C_0; repair cells paid w(c_feas)·q_join; ExGRPO + LUFFY replay; DAPO zero-contrast drop; flat-progress rule stopped it after 18 batches.

## Owner's goal sentences (verbatim)

- 12-10: the model reaches a feasible point in the global optimum's convex cone (the right basin/region), then hands off to a local numerical finisher; terminal tuning is the finisher's job, not the LLM's.
- 12-16: "记得平衡模型的拓扑改进以及我们现在的停止要求 同时也要鼓励大胆的新方法 因为现在现在循规蹈矩的付酬方式不work 你要对最终方法的质量把关"
  (balance large / topology-level improvement with the stop requirement; bold new methods are welcome because conventional reward payment has not worked; the coordinator gates quality).
- 12-14: one training lineage, each stage with a role (RL where RL fits, SFT where SFT fits); GPUs never idle.
- 11-25: real physical reasoning that generalises across problem types.
- 12-18: "如果不满足结果标准就想办法继续训 如果满足了就进入result collection和ablation 这是接下来的长程任务目标。"
- 12-18, the completion criteria, all on held-out data, each decided by a difference larger than its standard error:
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
- RL has no fixed length; a flat-progress rule ends it.
- Held-out problems and the EngiBench tasks are never trained on.

## Evidence (all files under `C:/Users/xuwen/designbench_llm_finetune/analysis/training_path_20261215/`)

- `FCR1_CAUSE.md`: stage 9 cause readout (T3 class valuation on mixed footings; signal per cell; held-out T3 region gap to the best-known designs; T1pub repair unchanged by training, held-out deficit seed-level).
- `PATH_STAGE9_FCR1.md`, `STAGE9_GEMINI.md`: stage 9 as built and as specified.
- `EXR1_CAUSE.md`, `T1PUB_REPAIR_CAUSE.md`: earlier cause readouts (stages 8 and 7).
- `PATH.md`: the lineage, each stage's recipe and reading by its own target.
- `STAGE8_GEMINI.md`, `STAGE8_VARIANT_GEMINI.md`, `STAGE7_GEMINI.md`, `STAGE6_GEMINI.md`: earlier stage methods.
- `EVIDENCE5.md`: completion criteria, reference lines, parts that exist (section 5), not measured.
- `EVIDENCE4.md` (section 7, parts that exist), `EVIDENCE3.md`, `DONE_GEMINI.md`, `MOVES_T1pub.md`, `EVIDENCE.md`, `EVIDENCE2.md`.
