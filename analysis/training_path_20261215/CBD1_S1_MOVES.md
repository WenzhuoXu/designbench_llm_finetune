# CBD1_S1_MOVES: what kind of moves the finished cbd1 Stream 1 winners make (12-22)

Readout order of the coordinator, 12-22. Stored files only, with no new runs. Nothing a running stage reads was touched;
the readout writes only to its own directories.

## Answer first

**T3 member-set share of the winners: .059** (13 of 221 new-class designs on the winning paths, classified against
the stage's start incumbent as MFR1_CAUSE §1 did). That is the same level as mfr1's .05.

The rest of the T3 winner mix differs from mfr1:

| move | 27B winners | mfr1 positive weight |
|---|---|---|
| offset | .21 | .56 |
| material | .32 | .28 |
| material + offset | .41 | .12 |
| member-set | .059 | .05 |

So 73% of the 27B's new-class winning designs change material, against 40% of mfr1's positive weight.

End designs of the 29 T3 roots:
- Member count unchanged: ratio .997 (se .003). Only 4 of 29 end designs have a different installed set.
- Non-aluminium share rises from .014 to .232 (se .040). All of it is Ti6Al4V, apart from a few S355 members.

Against FCR1_CAUSE §3's region (0-28% fewer members, 10-73% Ti), the 27B's T3 targets reach the material part and not
the member-count part.

The 27B does propose member-set moves, and they lose:
- Losing branches: member-set is .123 of new-class designs (56 of 457); .204 of the raw-feasible ones (22 of 108).
- Winning paths: .059, and .105 of the raw-feasible ones (8 of 76).
- 16 of 29 roots have member-set proposals among the losers; 5 of 29 have one on the winning path.

## Sources and method

- **Snapshot.** 12-22 01:11, both clusters:
  - drc j3786 `/storage/wxu/cbd1/s1/roots`: 16 finished roots. They include T3_bridge_0035 and 0071, both stopped at
    stage 2. The 129 `assigned_orchard` markers are left out.
  - Orchard stage 98v2 `dopt_b1_9b/cbd1_s1/s1/roots`: 80 finished roots.
  - Total 96 roots: T3 29, T4 48, T1pub 19. Roots still running are not read.
- **Readers.** `cbd1_prep/s1_moves.py` (md5 1f783012) reads each finished root's `stage_<r>.json`, `s<r>_b<k>.jsonl`
  and `DONE.json`.
  - Orchard: `run_s1_moves_orch.sh` (srun --overlap in chain job 191888) → `cbd1_s1_moves/out/moves_orch.json` (a8f73341).
  - drc: `run_s1_moves_drc.sh` → `/storage/wxu/cbd1/moves/moves_drc.json` (cd105f9c).
  - Aggregate: `cbd1_prep/s1_moves_agg.py` (503a697d) on drc over both → `/storage/wxu/cbd1/moves/agg.json` (f35f6024).
- **Designs read.** Every design a branch created, i.e. the nodes after the branch's `n0`.
  - Winning path = nodes of each stage's winning branch.
  - Losing = nodes of the other two branches at every stage, plus all three at the no-gain stop stage.
- **Classes.** By t3val.class_key's parts:
  - I = installed set changed;
  - M = material changed on a member installed in both;
  - O = joint offset changed;
  - same class = sizing only.

  Categories: member-set = any I; material = M only; offset = O only; material + offset = M and O.
- **Two references.**
  - (a) The stage's start incumbent, or design #0 when the state holds no feasible design. This is MFR1_CAUSE §1's sig
    against d_inc0.
  - (b) The root's start, design #0. Against (b) the classes accumulate down the path.
- **Not like for like with mfr1.** MFR1_CAUSE's .56/.28/.12/.05 are shares of positive advantage weight over
  new-class designs. Here they are counts of new-class designs on winning paths. Both leave sizing-only designs out.
- **Oracle values** are as beam_collect logged them:
  - T3 basin value = min(raw mass, m_cont);
  - T4 = finished class cost;
  - crossing value X = w(c_feas)·q_join.
- **Reference level for T3 and T1pub.** The frozen record level `better` of `configs/q_table_fcr1.json`, i.e. the
  pool's record levels. witnesses_private is not read, so this is not FCR1_CAUSE §3's best-known level.

## 1. Root outcomes by family

| family | roots | start state | outcome | stop | stages, mean (se) |
|---|---|---|---|---|---|
| T3 | 29 | 21 infeasible, 8 feasible | 21 of 21 reached feasibility (11 then improved, 10 no basin gain); of 8 feasible starts, 6 improved, 2 no gain | 29 no_gain | 3.31 (.36); 13 of 29 stopped by stage 2 |
| T4 | 48 | 22 repair, 26 improve | 22 of 22 repair boards reached feasibility (17 then improved); 26 of 26 improve boards improved | 44 no_gain, 3 budget, 1 episode_ended | 4.33 (.31) |
| T1pub | 19 | 19 infeasible | 18 reached feasibility (16 then improved); 1 never feasible (Yan_AZ r0) | 7 no_gain, 12 budget | 6.58 (.18) |

**T3 start value against the final one.** The value is min(raw mass, m_cont), lower is better.
- On the 8 feasible starts: 1649.6 → 1425.1 (bridge_0035), 838.6 → 621.4, 1126.7 → 835.2, 2518.1 → 1752.1,
  1298.8 → 1261.0, 1622.9 → 1604.1, and two unchanged.
- End value against the record level `better`:
  - m_cont-based value: mean .877 (se .031); 25 of 29 below 1.
  - Raw incumbent mass: median 1.07; 9 of 27 below 1 (the 2 roots with no winner keep their start).

**T4 improve boards.** End over start oracle value: median .008 (quartiles .001 / .028). Each start value is that
board's own design #0 finished value.

**T1pub.** End O against `better` (higher is better), on the 14 roots that have both a level and an end value:
median .83; 3 above 1 (HoiLee 1.55, Yan_AZ r1 1.83, Yan_AZ r2 1.10).

## 2. T3: moves on the winning paths

New-class designs on the 29 winning paths (235 designs):

| reference | designs | offset | material | material + offset | member-set | sizing only (share of all) |
|---|---|---|---|---|---|---|
| (a) stage start, all | 235 | 46 (.208) | 71 (.321) | 91 (.412) | **13 (.059)** | 14 (.060) |
| (a) stage start, raw-feasible | 82 | 19 (.250) | 23 (.303) | 26 (.342) | 8 (.105) | 6 (.073) |
| (b) root start, all | 235 | 14 (.060) | 45 (.191) | 155 (.660) | 21 (.089) | 0 |
| (b) root start, raw-feasible | 82 | 5 (.061) | 14 (.171) | 52 (.634) | 11 (.134) | 0 |
| mfr1 positive weight (MFR1_CAUSE §1) | | .56 | .28 | .12 | .05 | |

By stage mode, winners against (a):
- **Crossing stages:** offset 5, material 31, material + offset 49, member-set 4. Material moves are how T3 frames
  cross.
- **Basin stages:** offset 41, material 40, material + offset 42, member-set 9, sizing only 14.

Member-set moves on the winning paths:
- 13 moves on 5 roots: bridge_0017 (5), bridge_0146 (3), bridge_0257 (3), bridge_0308 (1), cantilever_0076 (1).
- Ends with a different installed set: bridge_0017 93 → 88 members, bridge_0146 45 → 47, bridge_0257 45 → 43,
  bridge_0308 45 → 44.

## 3. T3: winning end designs against the start

| | start (design #0) | winning end | ratio / change |
|---|---|---|---|
| members, mean (se) | 77.8 (6.8) | 77.6 (6.8) | .997 (.003) |
| non-aluminium share, mean (se) | .014 (.005) | .232 (.040) | +.218 |
| end against root (b) | | material + offset 15, material 6, member-set 4, offset 2, sizing only 2 | |

Per root. Columns:
- src: drc or Orchard;
- gains: + or . per stage;
- c_f: call of the first raw-feasible design;
- members: start → end;
- nonAl: non-aluminium share at the end;
- W: the winner's new-class designs against (a);
- L I: member-set designs among all losing designs.

| root | src | phase | stages | gains | c_f | end value | ref better | members | nonAl | end vs root | W (a) | L I / L |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bridge_0017 | d | repair | 10 | .++++++++. | 5 | 1508.1 | 1765.9 | 93 → 88 | .10 | IMO | offset 12, mat+off 13, mat 1, member-set 5, sizing 4 | 16/77 |
| **bridge_0035** | d | improve | 2 | +. | 2 | 1649.6 → 1425.1 | 1795.4 | 93 → 93 | .04 | --O | offset 1 | 0/7 |
| **bridge_0071** | d | repair | 2 | +. | 3 | 1470.1 | 1708.7 | 93 → 93 | .09 | -MO | mat+off 3 | 0/8 |
| bridge_0089 | d | repair | 4 | +++. | 4 | 1325.0 | 1640.5 | 93 → 93 | .18 | -MO | mat 7, mat+off 4 | 0/25 |
| bridge_0131 | d | repair | 2 | +. | 4 | 459.5 | 526.0 | 45 → 45 | .11 | -MO | mat+off 3 | 0/19 |
| bridge_0134 | d | repair | 2 | +. | 2 | 651.3 | 593.8 | 45 → 45 | .04 | -MO | mat+off 2 | 0/15 |
| bridge_0146 | d | repair | 4 | .++. | 8 | 636.0 | 810.7 | 45 → 47 | .64 | IMO | mat 5, mat+off 4, member-set 3 | 1/30 |
| bridge_0254 | o | repair | 2 | +. | 2 | 508.3 | 490.8 | 45 → 45 | .00 | --O | offset 3, mat+off 1 | 1/20 |
| bridge_0257 | o | repair | 4 | +++. | 3 | 806.4 | 861.1 | 45 → 43 | .37 | IMO | mat 5, mat+off 3, member-set 3 | 4/30 |
| bridge_0305 | o | repair | 2 | +. | 4 | 1557.9 | 1883.3 | 93 → 93 | .12 | -MO | mat+off 2 | 0/15 |
| bridge_0308 | o | improve | 5 | ++++. | 1 | 838.6 → 621.4 | 812.6 | 45 → 44 | .50 | IMO | offset 4, mat 4, mat+off 4, member-set 1, sizing 3 | 1/40 |
| bridge_0359 | o | improve | 5 | ++++. | 4 | 1126.7 → 835.2 | 1219.7 | 93 → 93 | .32 | -MO | mat+off 8, offset 5, mat 2, sizing 1 | 1/37 |
| cantilever_0034 | o | repair | 5 | ...+. | 14 | 2221.4 | 1814.6 | 136 → 136 | .14 | -M- | mat 8 | 3/22 |
| cantilever_0037 | o | repair | 7 | ++++++. | 2 | 607.8 | 668.7 | 34 → 34 | .32 | -MO | mat 13, mat+off 4, offset 3, sizing 4 | 0/58 |
| cantilever_0058 | o | repair | 2 | +. | 4 | 1125.9 | 1205.5 | 51 → 51 | .33 | -MO | mat+off 4 | 2/18 |
| cantilever_0070 | o | improve | 3 | ++. | 1 | 2518.1 → 1752.1 | 3087.9 | 136 → 136 | .32 | -MO | mat+off 5, offset 1 | 1/20 |
| cantilever_0076 | o | repair | 3 | ++. | 3 | 958.6 | 1034.2 | 51 → 51 | .08 | -MO | offset 4, mat 1, member-set 1 | 8/28 |
| cantilever_0109 | o | improve | 1 | . | | 814.3 (no gain) | 1100.4 | 34 → 34 | .12 | --- | | 0/12 |
| cantilever_0121 | o | repair | 2 | +. | 2 | 1845.3 | 1976.1 | 102 → 102 | .09 | -MO | mat+off 3, mat 1 | 3/17 |
| cantilever_0157 | o | repair | 4 | .++. | 7 | 1678.0 | 2175.6 | 102 → 102 | .08 | -MO | mat+off 7, offset 2, mat 1, sizing 1 | 0/30 |
| cantilever_0178 | o | repair | 6 | .++++. | 6 | 1429.4 | 2012.1 | 136 → 136 | .20 | -MO | mat+off 15, offset 4 | 7/42 |
| cantilever_0199 | o | repair | 3 | ++. | 3 | 651.4 | 709.0 | 34 → 34 | .24 | -M- | mat 6, mat+off 1, sizing 1 | 1/26 |
| cantilever_0235 | o | repair | 3 | ++. | 2 | 1358.6 | 949.7 | 34 → 34 | .47 | -MO | mat+off 4, offset 4 | 0/26 |
| cantilever_0238 | o | improve | 1 | . | | 823.2 (no gain) | 921.4 | 51 → 51 | .04 | --- | | 0/10 |
| cantilever_0250 | o | repair | 2 | +. | 3 | 1469.8 | 1655.0 | 136 → 136 | .21 | -M- | mat 4 | 0/8 |
| cantilever_0256 | o | repair | 2 | +. | 1 | 719.1 | 793.5 | 51 → 51 | 1.00 | -M- | mat 2 | 0/5 |
| cantilever_0283 | o | improve | 3 | ++. | 4 | 1298.8 → 1261.0 | 1799.0 | 102 → 102 | .22 | -MO | offset 3, mat 3, mat+off 1 | 1/19 |
| cantilever_0301 | o | repair | 3 | ++. | 2 | 1055.9 | 1159.9 | 102 → 102 | .14 | -M- | mat 5 | 3/15 |
| tower_0015 | o | improve | 2 | +. | 4 | 1622.9 → 1604.1 | 2110.3 | 136 → 136 | .23 | -M- | mat 3 | 3/12 |

**The two drc roots the order named:**
- **bridge_0035** (improve): one offset move at call 2 cut the value 1649.6 → 1425.1 (.79 of `better`). Stage 2 had no
  gain on 7 losing designs, none of them member-set.
- **bridge_0071** (repair): crossed at call 3 on material + offset moves (end 1470.1, .86 of `better`, Ti share .09).
  Stage 2 had no gain on 8 losing designs, none of them member-set.

## 4. T3: losing branches

| reference | designs | offset | material | material + offset | member-set | sizing only (share of all) |
|---|---|---|---|---|---|---|
| (a) stage start, all | 691 | 129 (.282) | 125 (.274) | 147 (.322) | **56 (.123)** | 234 (.339) |
| (a) stage start, raw-feasible | 193 | 36 (.333) | 27 (.250) | 23 (.213) | **22 (.204)** | 85 (.440) |
| (b) root start, all | 691 | 58 (.085) | 97 (.143) | 413 (.607) | 112 (.165) | 11 (.016) |

- **Basin stages:** losers against (a) are offset 109, material 101, material + offset 72, member-set 43, sizing only
  234.
- **Member-set moves are proposed, not missing.** Among new-class designs, the member-set share is about twice as
  high on losing branches as on winning paths: .123 against .059, and .204 against .105 for raw-feasible designs.
- **Where they come from.** 16 of 29 roots have member-set proposals among the losers. Most are concentrated on
  bridge_0017 (16), cantilever_0076 (8) and cantilever_0178 (7).
- **Sizing-only moves** are a third of the losing designs (.339). They are mostly basin-stage proposals that brought
  no gain.

## 5. T4 repair boards

| | winning branches | losing branches |
|---|---|---|
| reached feasibility | 22 of 22 boards | |
| first raw-feasible design, absolute call | mean 2.32 (se .18); calls 1, 1, 1, 2 ×11, 3 ×6, 4 ×2 | |
| refused, crossing stages | 15 of 88 decisions (.170) | 54 of 176 (.307) |
| refused, all stages of the repair boards | 22 of 290 (.076) | 96 of 833 (.115) |

T4 moves against (a), t4val.class_key:

| | winning | losing |
|---|---|---|
| designs | 605 | 1,605 |
| class change | 540 (.89) | 1,170 (.73) |
| sheet configuration change | 265 (.44) | 522 (.33) |
| sheet count change | 190 (.31) | 353 (.22) |

All 48 T4 end designs differ in class from the start; 40 differ in sheet configuration and 30 in sheet count.

On the 26 improve boards, decisions on winning branches were 353 solve, 124 revisit, 16 refused, 5 malformed. On
losing branches they were 920 solve, 82 refused, 49 revisit, 26 malformed.

## 6. Bearing on cbd1's T3 part

- **Member-set: the same limit as mfr1.** The 27B's T3 winning paths carry member-set moves at .059 of new-class
  designs (mfr1 .05). The winning end designs keep their member count (.997). In this snapshot, Stream 1's T3 targets
  do not bring member-set moves from outside the 9B's support.
- **Material: a different mix from mfr1.** Material moves (material, material + offset) are .73 of the 27B's T3 winning
  designs, against .40 of mfr1's positive weight. End Ti share is .23 (from .01), inside the 10-73% Ti band of the
  region gap. The T3 targets therefore carry the material half of the region gap and not the member half.
- **Why member-set moves are rare among winners.** They are proposed at about twice the winners' rate on losing
  branches, so they occur in the 27B's samples. They lose the W = 3 beam on the oracle at the stage where they are
  proposed.
