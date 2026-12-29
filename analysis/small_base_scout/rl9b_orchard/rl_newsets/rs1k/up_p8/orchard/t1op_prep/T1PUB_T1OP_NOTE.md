# T1pub interface copies t1op: operating-point table and separate MOSFET groups (2026-12-28)

New copies only; no stage reads them. `harness_rs1` (71 files), the t1c stack and `rs1_prep/heldout/*` still match their md5 lists.
Paths are on Orchard under `R9 = /project/community/wxu2/dopt_b1_9b`.

## 1. Files

| what | path | md5 / sha256 |
|---|---|---|
| harness | `harness_t1op/dopt` (= harness_rs1 except one file) | list `t1op_prep/HARNESS_T1OP.md5` |
| its changed file | `harness_t1op/dopt/families/t1pub_analog/env.py` | md5 a6b2058efe7da885955869d762fb9e0d |
| solver stack | `lab27/t1op/stack` (full copy) | list `t1op_prep/T1PUB_STACK_t1op.md5`, paths relative to `lab27/t1op` |
| its changed files | `agfeas/agfeas_eval.py` | md5 7334f1b360b6dcb63e4218c0c84cda1b |
| | `agfeas/obj/sor.py` (path only) | md5 43184df2d74e66849381eab91ed0ee6a |
| | `ngspice_trace/ngspice.sh` (path only) | md5 c7ec01916ddfb0e9f9a3c7863b740836 |
| held-out problems (4) | `t1op_prep/heldout/T1pub_t1op.jsonl` | sha256 a7b71f3586498937ff9e6db4970a4ef75789fe5717380ae8c58462070a619c12, md5 b4e9f7a8d870f567b9a0975d362cf897 |
| training problems (9) | `lab27/t1op/data/train_t1op.jsonl` | sha256 c8127e9f95d27e42de5f5a0e9eb5735bd3c54a72c85a1f42a6eacb2bcd51d06e |

Drive: `gdrive:dopt_backup/orchard/project/dopt_b1_9b/t1op/t1op_20261228.tgz` (md5 checked; changed files, harness, problem files,
scripts; the unchanged simulator and model files are those of the t1c stack). Problem files are not in git (private reference designs).

## 2. What changed

- **Table.** `op_table` in `env.py` turns `op_text` into one row per transistor: device, role, m, id, gm, gds, vgs, vds, vth, vdsat.
  Region and gm/id are left out. Title: "OPERATING POINT (unity-gain buffer copy, 27 C)". The role is the device name the verbs take;
  m is the netlist's expression. A value ngspice does not print as a number shows `n/a` (none in the 13 readings).
  `context.py` is unchanged, so the table appears in every reading printed in full and not in the one-line form.
- **NaN lines.** Filtered in `agfeas_eval.py`, not in `env.py`: the evaluator keeps at most 12 error lines, so they have to go before that cap.
- **Groups.** `agfeas_eval.py` keys the area sum on `MOSFET_<a>_<b>`. In `env.py` a role held by several groups becomes one device per
  group, e.g. `MOSFET_17_7_BIASCM_NMOS`; a role with one group keeps its present name. Names therefore change in Peng_ACBC, Peng_IAC,
  HoiLee_AFFC and Leung_DFCFC1 only. There the plain name `BIASCM_NMOS` no longer exists and an action that uses it is refused.
- **Solver label.** The recorded solver settings name the full area sum, so cached or archived results of the old area are not reused.
- **Problem files.** Changed fields: `reading0`, `solve_seconds_design0`, `solver`, a new field `interface`, and `brief_text` in the four renamed
  circuits (its device list). Design 0, its key, `spec`, limits and reference designs are the old records'.

## 3. Row checks on the 13 design-0 readings

Solved on Orchard (chain job 197327, 4 at a time, 138 s). Output: `check_t1op.out`; script: `check_t1op.py`.

| circuit | split | table rows / netlist devices | groups / DESIGN lines | area, new (old) | reading tokens, new (old) | call-1 prompt, new (old) |
|---|---|---|---|---|---|---|
| Fan_SMC | held out | 24 / 24 | 7 / 7 | 74.223 (74.223) | 3,057 (606) | 6,934 (4,483) |
| Peng_ACBC | held out | 27 / 27 | 10 / 10 | 118.933 (118.916) | 3,431 (623) | 7,861 (4,884) |
| Peng_IAC | held out | 34 / 34 | 9 / 9 | 77.878 (77.867) | 4,135 (621) | 9,252 (5,450) |
| Sau_CFCC | held out | 24 / 24 | 9 / 9 | 36.107 (36.107) | 3,063 (628) | 7,042 (4,607) |
| Alfio_RAFFC | training | 24 / 24 | 8 / 8 | 114.153 (114.153) | 3,010 (573) | 6,954 (4,517) |
| HoiLee_AFFC | training | 30 / 30 | 10 / 10 | 151.079 (151.066) | 3,755 (624) | 8,435 (5,135) |
| Leung_DFCFC1 | training | 26 / 26 | 9 / 9 | 152.325 (152.312) | 3,330 (619) | 7,646 (4,766) |
| Leung_DFCFC2 | training | 26 / 26 | 8 / 8 | 192.401 (192.401) | 3,270 (615) | 7,399 (4,744) |
| Leung_NMCF | training | 24 / 24 | 7 / 7 | 93.317 (93.317) | 3,064 (617) | 6,979 (4,532) |
| Leung_NMCNR | training | 24 / 24 | 6 / 6 | 93.563 (93.563) | 3,016 (606) | 6,968 (4,558) |
| Qu2017_AZC | training | 25 / 25 | 10 / 10 | 74.800 (74.800) | 3,137 (627) | 7,618 (5,108) |
| Ramos_PFC | training | 24 / 24 | 7 / 7 | 309.763 (309.763) | 3,062 (619) | 6,972 (4,529) |
| Yan_AZ | training | 21 / 21 | 10 / 10 | 70.898 (70.898) | 2,728 (636) | 6,764 (4,672) |

- The area equals the sum over all groups read from the netlist text, in all 13.
- Every other metric is identical to the old reading's, and so is every other line of the text.
- Verbs on the formerly dropped groups: `SET_W(<device>, 2.5)` changes exactly one `.param` line, the group's own W (1.0 -> 2.5):
  17_7 in Peng_ACBC, Peng_IAC, HoiLee_AFFC and Leung_DFCFC1, and 68_1 in Peng_IAC.
- `errors` is empty in 12 readings. Alfio_RAFFC keeps 3 messages: its design 0 has no 0 dB crossing, so the bench's own measures fail.
- The full area changes the feasibility of none of the stored reference designs.

## 4. What a trainer stage would point at

| setting (where it is now) | now | for t1op |
|---|---|---|
| harness: `HARN` in `run_98zx_tlc17b.sh:20` (exported as `DOPT_B1_9B_HARNESS`) | `harness_rs1` | `harness_t1op` |
| its md5 list, same script | `rs1_prep/HARNESS_RS1.md5` | `t1op_prep/HARNESS_T1OP.md5` |
| stack: `T1C` (`:27`, `:114`, exported as `DOPT_B1_9B_T1PUB_STACK`) | `lab27/t1c/stack` | `lab27/t1op/stack` |
| its md5 list (`:54`) | `rs1_prep/T1PUB_STACK.md5` | `t1op_prep/T1PUB_STACK_t1op.md5` |
| T1pub start rows: `POOL` / `T3A` = `pool_pkb1/pool.jsonl`, sha1 in `SPEC.env` | 9 "initial" logs, each with the old problem record | a new pool directory whose 9 logs carry `train_t1op.jsonl` records; new `T3A_SHA1` |
| T1pub anchors, same pool | 2,369 "improve" rows in 532 stored episodes | see below |

The T3 value kit keeps its own link to `harness_rs1`; it does not touch T1pub. T1s has its own readings (`t1s_env.py`) and needs nothing.
`max_prompt_length` is 121,856, above the 41k estimated for call 40 in `T1PUB_OP_CONTEXT_READOUT.md`.

**Stored T1pub rows that embed old readings.** A prefix is restored from its log without solving, so it shows the stored text: no table.
- Improve anchors (used by tlc17): their prompts print 4,047 distinct evaluated designs in full. Each needs its operating point from the
  simulator; the other lines are stored and the area follows from the stored parameters.
- 140 of them (HoiLee_AFFC 16, Leung_DFCFC1 124) contain an action on `BIASCM_NMOS`. The old name meant group 18_7 in both circuits, so these
  actions must read `MOSFET_18_7_BIASCM_NMOS` or the restore refuses them.
- T1pub repair rows in the same pool, not drawn by tlc17: 1,219 rows, 1,169 designs, 134 rows with the old name.
- Cold-start rows: drc `/storage/wxu/recov_20261214/rows_s5/rows_s5.jsonl`, 1,301 of 8,024 rows hold a T1pub reading. Only a new SFT would read them.
- Counts of pool rows: `pool_rows.py`.

## 5. What a measurement stage would point at

| setting (where it is now) | now | for t1op |
|---|---|---|
| harness: `H` in `measure_orch_tlc17b.sh:44`, `readouts_tlc17b.sh:11` | `harness_rs1` | `harness_t1op` (md5 list as above) |
| stack: `DOPT_AGFEAS` in `measure_orch_tlc17b.sh:65`, `readouts_tlc17b.sh:57` | `lab27/t1c/stack/agfeas` | `lab27/t1op/stack/agfeas` |
| held-out file: `PF_T1pub` in `eval_tlc17b.sh:102`; `pfile` in `readouts_tlc17b.sh:20` | `rs1_prep/heldout/T1pub.jsonl` | `t1op_prep/heldout/T1pub_t1op.jsonl` |
| its md5 check: `eval_tlc17b.sh:39` | `rs1_prep/HELDOUT.md5` | T1pub line from `t1op_prep/HELDOUT_t1op.md5` |
| sha256 of the scale: `T1SHA` in `readouts_tlc17b.sh:23` | 1c4d2be3 | a7b71f35 |
| reference episodes: `START_REF_T1pub`, `CS3_REF_T1pub` in `REFS_tlc17b.env` | `tlc17b_refs/T1pub/{fcr1g17,cs3}` | the same files, which were run on the old interface |

The reference designs and objectives that set the score scale are the same in both held-out files.
