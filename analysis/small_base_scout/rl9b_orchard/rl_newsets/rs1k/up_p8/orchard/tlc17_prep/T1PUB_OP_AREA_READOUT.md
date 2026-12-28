# T1pub: empty operating-point table and uncounted MOSFET groups (cause readout, 2026-12-28)

Read-only. Nothing installed or changed; no solver run. Paths on Orchard under `R9 = /project/community/wxu2/dopt_b1_9b`:

- `EV` = `R9/lab27/t1c/stack/agfeas/agfeas_eval.py` (md5 8d925ae2), solver of record `obj/sor.py` beside it
- `ENV` = `R9/harness_rs1/dopt/families/t1pub_analog/env.py` (md5 994a1c73)

## 1. Why the table is empty

- The evaluator never returns `op_xop5`. `EV:223-224` runs the op deck, `EV:299-300` returns its print lines as the
  string `op_text`; `sor.solve` passes the record on. `ENV:226` reads `r.get("op_xop5") or []`, a key that does not
  exist in that record, so it is always `[]` and `render()` (`ENV:240-242`) skips the block.
- `op_xop5` is the name used in the design-attempt logs on trace: `a_call.py:60,68` and `obj/o_call.py:54` turn
  `op_text` into rows with `a_call.op_table` and store them under that key. `a_call.py` is not in the Orchard stack.
- The NaN prints are not the cause. They reach `errors` because the line filter at `EV:237` matches the word "error"
  in `<<NAN, error = 7>>`; nothing in the op path reads them. In trace's design-attempt logs, written with the same
  evaluator code (Orchard's copy differs in three path constants), 3,611 of 3,611 calls carry the NaN prints and a
  full table, one row per transistor (302 in `logs/`, 3,309 in `obj/logs/`).
  Which ngspice print produces the NaN lines: not read (no op-deck log is stored).
- Since when: from the family's first commit (a4b05c7, 12-13). Never filled in what is stored and was read:
  7,449 readings in 180 held-out episode files (`R9/*_eval`), 992 in 24 reference files (`tlc17b_refs`), the
  4 held-out design-0 readings and the 9 training design-0 readings all have `op: []`; no table text in any of them.
- The op deck already runs on every call (`ENV:214`, `op=True`), so its solver time is already spent.

## 2. Smallest repair

Code, one file, `ENV`:

1. add `op_table` (`a_call.py:12-31`, about 20 lines) and set `native["op"] = op_table(self.A, r.get("op_text", ""))`;
2. title line 241 says "25 C"; the op deck sets no temperature, and ngspice's default is 27 C (stored log of the same
   bench: "TEMP = 27"). Print 27 C, or set 25 C in the deck (that would also touch `EV`).

Data: design 0 is not re-solved in an episode. `episode.py:134-140` shows the stored `reading0.text`, so `reading0` has
to be written again for the 4 held-out problems (`R9/rs1_prep/heldout/T1pub.jsonl`, the scale file whose sha256 the
measurement checks) and the 9 training problems (`R9/lab27/t1c/data/train.jsonl` and the pools built from it): one
solve per circuit. Stored T1pub anchor prompts keep readings without the table unless they are rebuilt.

Place: a new harness copy. The running stage reads `harness_rs1`.

Size: 3,300 to 5,900 characters per reading in the stored tables (median about 3,800); a design-0 reading is now about
1,100. Rows carry the role name (`BIASCM_NMOS`) and the multiplier expression (`MOSFET_17_7_M_...*4`), so two groups
of one role differ only in the second.

## 3. Where the area drops groups

- `EV:63-65` (`load_amp`): `owner[p]` is role + type and leaves out the group number `MOSFET_<a>_<b>`.
- `EV:193-198` (`area_upstream`) collects L, W, M per `owner`, so a later group of the same role overwrites the earlier
  one. AnalogGym's own `perf_extraction_amp.py` lists every `_L_`, `_W_`, `_M_` line and sums them all.
- `ENV:101-108` builds the device list with the same key. The overwritten group is therefore also missing from the
  DESIGN text and from the verbs: its W, L, m stay at the released values and no action reaches them.

| circuit | groups | names | not counted, not settable |
|---|---|---|---|
| Peng_ACBC (held out) | 10 | 9 | 17_7 |
| Peng_IAC (held out) | 9 | 7 | 17_7, 68_1 |
| HoiLee_AFFC (training) | 10 | 9 | 17_7 |
| Leung_DFCFC1 (training) | 9 | 8 | 17_7 |

All are `BIASCM_NMOS`. The other 9 of the family's 13 circuits lose none.

Design-0 area, counted / all groups: Peng_ACBC 118.916 / 118.933, Peng_IAC 77.867 / 77.878 (limit 500). At the box
maximum a group adds 10 x 1 x 100 = 1000 to area^2 (250,000 at the limit).

Area alone: key the sum on the parameter's `MOSFET_<a>_<b>` in `area_upstream`, one line in `EV`. `EV` is in the md5
list that stage 98zx checks at each start (`T1PUB_STACK.md5`), so this also needs a new stack copy. The settable
devices are a separate change, in `ENV:101-108`.

Scripts: `read_op.py` (group count, stored readings), `read_area.py` (design-0 areas).
