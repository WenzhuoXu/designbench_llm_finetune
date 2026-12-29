# T1pub operating-point table: cost in context (readout, 2026-12-28)

Read-only; no solver run, nothing installed. Paths on Orchard under `R9 = /project/community/wxu2/dopt_b1_9b`;
`CTX` = `R9/harness_rs1/dopt/context.py`. Companion of `T1PUB_OP_AREA_READOUT.md`.

## 1. What the prompt keeps

Earlier readings are not all kept. Every turn stays in the conversation, but only some readings are printed in full:

- design 0, always, in the first user turn (`CTX:132-148`);
- the last 3 replies' readings and the incumbent's (`CTX:42` `k_recent` 3; `CTX:228-230`);
- every other call becomes one line: edit, parent, feasible, objective, all constraint values, worst margin
  (`CTX:203-206`);
- each earlier reply stays as rationale + ACTION + PARENT, without its thinking (`CTX:184-190`, 236);
- the last user turn adds the current design (and the incumbent), with a reading only if it is not printed above
  (`CTX:238-246`, 251-255).

So a prompt holds 1 full reading at call 1 and 4 or 5 later on. `fit_messages` (`CTX:276-290`) lowers k below 3 only
if prompt + think budget + answer cap exceeds the context. k was 3 in all 3,868 stored decisions of the two arms below.

## 2. Lengths

| | context | think budget | answer cap | where |
|---|---|---|---|---|
| measurement, server | 131,072 | | | `R9/tlc17b_ek/eval_tlc17b.sh:82` |
| measurement, client | 131,072 | 8,000 | 1,024 | `R9/tlc17b_ek/measure_orch_tlc17b.sh:207` |
| stage-17 sampler | 131,072 | 8,000 | 1,024 | `impl_tlc17c/configs/b1_9b_tlc17.yaml:142`, `agent_loops_tlc17.yaml:10`, `dopt_rl/agent_loop_tlc17.py:49` |

The think budget is the problem file's `think_budget_tokens` in training. The trainer fits the prompt with the same
function and length (`dopt_rl/harness_worker.py:235-252`). About 122,000 tokens are left for the prompt.

## 3 and 4b. Prompt tokens at calls 1, 20, 40 (median / max)

Stored held-out prompts, counted again with the chat template (equal to the stored `prompt_len` in every case).
"Repaired" = a table in every reading the prompt prints in full, which is what the present harness would show.
"Latest only" = a table in the newest full reading only. "Every design" = a table for every evaluated design, also those
now shown as one line. The tables put in are real ones of the same circuit, not those of the designs in the episode, and
the replies are the stored ones.

tlc17b (step 112), 84 episodes, 21 per circuit:

| circuit | call | now | latest only | repaired | every design |
|---|---|---|---|---|---|
| all | 1 | 4,746 / 5,450 | 7,576 / 9,245 | 7,576 / 9,245 | 7,576 / 9,245 |
| all | 20 | 13,419 / 16,277 | 16,478 / 19,269 | 25,500 / 33,381 | 69,794 / 89,547 |
| all | 40 | 20,952 / 27,819 | 24,068 / 30,811 | 33,698 / 40,960 | 134,722 / 172,252 |
| Fan_SMC | 40 | 20,193 / 22,121 | 22,852 / 24,780 | 30,951 / 35,352 | 124,579 / 127,803 |
| Peng_ACBC | 40 | 21,388 / 27,819 | 24,380 / 30,811 | 34,789 / 39,782 | 140,132 / 144,258 |
| Peng_IAC | 40 | 20,366 / 22,260 | 24,161 / 26,055 | 36,272 / 40,960 | 167,289 / 172,252 |
| Sau_CFCC | 40 | 22,471 / 25,217 | 25,140 / 27,886 | 33,119 / 35,865 | 127,651 / 131,251 |

fcr1g17, 12 episodes, all circuits:

| call | now | latest only | repaired | every design |
|---|---|---|---|---|
| 1 | 4,746 / 5,450 | 7,576 / 9,245 | 7,576 / 9,245 | 7,576 / 9,245 |
| 20 | 13,928 / 14,567 | 16,920 / 18,176 | 25,891 / 33,211 | 69,116 / 89,377 |
| 40 | 22,506 / 24,087 | 25,356 / 26,756 | 34,533 / 41,341 | 134,556 / 172,503 |

"Every design" does not fit: the median prompt at call 40 is over the ~122,000 available on all four circuits. By linear
interpolation between calls 20 and 40 it runs out near call 29 on Peng_IAC, 35 on Peng_ACBC, 38 on Sau_CFCC and 39 on
Fan_SMC.

Training circuits, stage-17 chains (messages rebuilt from the logs, equal to the stored length in all 150 prompts);
chains end at the first feasible design, so few reach call 40:

| circuit | chains at call 40 | now | latest only | repaired | every design |
|---|---|---|---|---|---|
| Alfio_RAFFC | 2 | 20,600 / 21,795 | 23,274 / 24,469 | 31,284 / 32,478 | 127,284 / 128,479 |
| HoiLee_AFFC | 1 | 24,892 | 28,223 | 38,171 | 157,624 |
| Leung_DFCFC1 | 4 | 22,042 / 23,103 | 24,928 / 25,989 | 33,580 / 34,641 | 136,364 / 137,425 |
| Leung_NMCF | 1 | 25,938 | 28,597 | 36,508 | 131,210 |
| Leung_NMCNR | 4 | 22,028 / 22,363 | 24,698 / 25,033 | 32,666 / 33,001 | 128,348 / 128,683 |
| Qu2017_AZC | 8 (at most 8 read) | 23,682 / 26,299 | 26,474 / 29,092 | 34,844 / 37,462 | 135,182 / 137,799 |
| Yan_AZ | 8 (at most 8 read) | 24,568 / 27,025 | 26,896 / 29,353 | 33,869 / 36,326 | 117,342 / 119,799 |
| Leung_DFCFC2, Ramos_PFC | 0 | no stored chain got there | | | |

## 4a. Tokens per table

Title line + rows, two-space indent as `render()` prints them, Qwen3.5-9B tokenizer. Design 0 = the stored table of the
default sizing; the range is over 20 stored tables per circuit, spread over the design-attempt logs on trace.

| circuit | split | rows | characters | tokens, design 0 | range |
|---|---|---|---|---|---|
| Fan_SMC | held out | 24 | 3,838 | 2,672 | 2,640-2,672 |
| Peng_ACBC | held out | 27 | 4,309 | 2,993 | 2,970-2,996 |
| Peng_IAC | held out | 34 | 5,413 | 3,720 | 3,720-3,795 |
| Sau_CFCC | held out | 24 | 3,836 | 2,656 | 2,642-2,669 |
| Alfio_RAFFC | training | 24 | 3,846 | 2,661 | 2,655-2,674 |
| HoiLee_AFFC | training | 30 | 4,788 | 3,331 | 3,303-3,331 |
| Leung_DFCFC1 | training | 26 | 4,152 | 2,887 | 2,845-2,887 |
| Leung_DFCFC2 | training | 26 | 4,153 | 2,894 | 2,851-2,894 |
| Leung_NMCF | training | 24 | 3,838 | 2,668 | 2,625-2,668 |
| Leung_NMCNR | training | 24 | 3,830 | 2,628 | 2,628-2,670 |
| Qu2017_AZC | training | 25 | 3,981 | 2,737 | 2,737-2,793 |
| Ramos_PFC | training | 24 | 3,829 | 2,661 | 2,660-2,669 |
| Yan_AZ | training | 21 | 3,349 | 2,282 | 2,282-2,328 |

About 110 tokens per transistor row. Per reading the 13 circuits of the family span 3,349 to 5,413 characters; the 5,900
in the earlier note is Song_DACFC, which is in the logs but not in the family.

## 5. Columns of `a_call.op_table` (trace, `a_call.py:12-31`)

device, role, m, id, gm, gds, gm/id, vgs, vds, vth, vdsat, region.

- Printed by the simulator (`agfeas_eval.py:108-118`): id, gm, gds, vgs, vds, vth, vdsat. id is rescaled to uA, gm and
  gds to uS.
- Copied from the netlist text, not from the simulator's output: device (`xm12`), role (`BIASCM_NMOS`, without the group
  number), m (the expression, e.g. `MOSFET_17_7_M_BIASCM_NMOS*4`, not its value).
- Computed by our code: **gm/id** = gm / |id| (`a_call.py:29`) and **region**, `sat` if |vds| > |vdsat|, else `TRIODE`
  (`a_call.py:25,30`). The region word has no third value: a device with vgs below vth is also printed as `sat`.

Scripts: `op_tables_extract.py` (trace: stored tables), `read_ctx.py` (Orchard login node: counts), output
`read_ctx.out`. The last two and the extracted tables (`op_tables.json`) are also in `R9/tlc17_prep/ctx/`.
