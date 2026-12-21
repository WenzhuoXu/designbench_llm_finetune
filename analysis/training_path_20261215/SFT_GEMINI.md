# Stage 12 Supervised Method: `cbd1` — Finisher-Oracle Beam Search & Contrastive-Anchored Basin Distillation (with Follow-Up RL Stage `mfr2`)

**Scope:** method and data only. No tests, guards, controls, ablations, or diagnostic runs are proposed.

---

## 1. Agreement with Each Owner Goal Sentence

1. **12-10 (*"the model reaches a feasible point in the global optimum's convex cone (the right basin/region), then hands off to a local numerical finisher. Terminal tuning is the finisher's job, not the LLM's."*):**
   - Every target trajectory in `cbd1` is built by **Finisher-Oracle Beam Search** (free local `base Qwen3.8-27B` guided by each family's converged training-time continuous finisher: `fin_t4d1` `hw` on `T4`, `fin_t3f` unrounded `m_cont` on `T3`, deterministic full-dimension continuous sweep `L_full` holding integer multipliers `M` fixed plus `fin_fd` on `T1pub`, and pure verifiable crossing `w(c_feas)·q_join` on repair).
   - **DAG-Ancestor Causal Turn Filtering** (Gate 3) emits positive rows **strictly** for turns on the ancestor chain to the best-finishing basin node $d^*$ (or first-feasible node $d_{\text{feas}}$) that advance repair, cross feasibility, change structural/discrete class (or execute a multi-parameter `BUNDLE` basin leap), backtrack onto the winning lineage via `PARENT:`, or stabilize an infeasible `#post` stepping stone. Terminal in-basin continuous polishing turns (pure `SET_RADIUS` on `T3`, in-class continuous tweaks on `T4`, non-`L_full`-improving 1-param tweaks on `T1pub`) are **never** trained as positive targets.
   - On `T2pub` (where `fcr1g17` already holds `+.058 (.027; .007)` over `cs3` and `cs3`'s finished `q_40 = .938 (.012)` already sits within `< 1 SE` of the teacher's `.947 (.012)`), `cbd1` applies zero drag-tuning supervision and holds `M_RL`'s policy directly via zero-simulator on-policy reverse-KL anchoring (`T2pub|anchor`). No new reply action (`HANDOFF()`) is added.

2. **12-16 (*"记得平衡模型的拓扑改进以及我们现在的停止要求 同时也要鼓励大胆的新方法 因为现在循规蹈矩的付酬方式不work 你要对最终方法的质量把关"*):**
   - **Why on-policy RL stalled across Stages 7–10 (and if Stage 11 `mfr1` also reads null):** On-policy RL sharpens trajectories already inside the 9B policy's support and fails to synthesize solutions outside support (`Yue et al., arXiv:2504.13837` §§3–4). In stored held-out records, the 9B lineage stays at `1.56×` best-known mass on `T3` (keeping `d_0`'s member count and median `.06` non-aluminium vs best-known `0–28%` fewer members and `10–73%` Ti6Al4V, `FCR1_CAUSE.md` §3; `CBR1_CAUSE.md` §1.5), sits `~.10` below free local `base Qwen3.8-27B` on `T4` (raw `S_40` `~.678` vs `.782`; `pkb1g18` finished `q_40 = .773` vs `base 27B` `.876`, `BASELINES_C2.md`; `EVIDENCE4.md` §1), and misses feasibility on `Sau_CFCC` / hard seeds on `T1pub` where `base 27B` reaches `11/12` feasible (`S_40 = .471`).
   - **The bold supervised replacement (`cbd1`):** Replaces both naive cross-entropy SFT (`lab27`) and self-filtering (`scr1`/`scr2`) with three coordinated mechanisms:
     1. **Training-Time Finisher-Oracle Beam Search (`ExIt`, `arXiv:1705.08439`) + On-Learner-State `DAgger` (`arXiv:1011.0686`)** using free local `base Qwen3.8-27B` (on `drc` GPU 4 / Orchard 4×H100, `$0.00` API cost) as proposal policy and converged training-time finishers as value oracle — synthesizing multi-step topology/material/offset leaps on `T3`, board-level discrete layouts on `T4`, and `11/12`-grade feasibility crossings on `T1pub` outside 9B's current support.
     2. **Bayesian-Verified On-Policy Self-Rationalization (`STaR`, `arXiv:2203.14465` §3.1)** — distilling `base 27B`'s verified physical decisions into concise **`M_RL`-native `<think>` traces** (never raw `base 27B` `~6.5–7k`-token traces) verified on the unmodified `harness_rs1` prompt by counterfactual action entailment and `M_RL`'s span-balanced joint likelihood.
     3. **Span-Balanced Reference-Anchored Contrastive Supervision (`DPO` + bounded `LUFFY` support injection + all-4-family on-policy reverse-KL anchor)** — lifting bold structural leaps while suppressing $M_{\text{RL}}$'s in-basin stalls and budget-ended runaways, keeping the stop/length requirement (`L_think <= min(6,400, L_q75)`, live `.15` monitor) strictly enforced with no new reply action.

3. **12-14 (*"one training lineage, where each stage has a role (RL where RL fits, SFT where SFT fits); GPUs never idle"*):**
   - Strictly preserves the **single lineage** (`cs3 -> ... -> M_RL -> cbd1 -> mfr2`), never restarting from `cs3`.
   - Each stage plays the exact role it fits: **supervised `cbd1`** expands reachable support by injecting multi-step basin leaps that on-policy RL could not sample on its own (`Yue et al., arXiv:2504.13837`) while preserving RL's `T2pub` and `T4` gains; **follow-up RL `mfr2`** then optimizes on-policy `S_40` arrival speed, reliability, and multi-axis conversion over that expanded support.
   - Free `drc` GPU 4 starts Stream-1 `base 27B` Finisher-Oracle Beam Search **immediately** while Orchard finishes Stage 11 (`mfr1`), and Orchard's 4×H100 (running 4 independent BF16 replicas of `base 27B`, ~54 GB each on 80 GB cards) completes any remaining collection and runs `cbd1` training with zero idle GPU time and zero paid API wait.

4. **11-25 (*"real physical reasoning that generalises across problem types"*):**
   - Trains one shared LoRA adapter across all four physical domains (contrastive basin leaps on 3-D trusses `T3`, 2-D thermal boards `T4`, and sky130 analog circuits `T1pub`; on-policy reverse-KL anchoring on 2-D aerodynamics `T2pub` plus `T4`/`T3`/`T1pub`), using **real physical causal reasoning** (`M_RL`-native forward-entailing `<think>` traces stripped of any numerical solver-output forecasting, zero element hints, zero witness reads, and domain-native `harness_rs1` actions). Teaching concise multi-step basin jumping, failure diagnosis, and ancestor backtracking directly transfers to unseen continuum FEM tasks (`EngiBench` `Beams2D` + `HeatConduction2D`).

5. **12-02 (*"a stronger model's verified reasoning may be the supervised cold start. The claim rests on the RL after it."*):**
   - Uses a strictly stronger open model (`base Qwen3.8-27B`) whose physical decisions are **verified end-to-end by real simulators and converged finishers**, distilled into concise `M_RL`-native causally verified reasoning via entropy-preserving `LUFFY` + `DPO` supervision — explicitly preserving exploration entropy so the **follow-up RL stage (`mfr2`, §4)** builds directly on the expanded support and carries the project's final RL claim.

6. **12-18 (Completion Criteria 1–3, each decided by paired difference `> SE_prob` and `> SE_seed` on held-out data):**
   - **Criterion 1 (RL beyond `cs3` on all 4 families):** Protects `fcr1g17`'s existing `> 2 SE` leads on `T4` (`+.081 (.023; .031)`) and `T2pub` (`+.058 (.027; .007)`), injects step-size multi-axis `T3` basin leaps and `11/12`-grade `T1pub` repair/escape trajectories into active support, and sets up `mfr2` to push all 4 families decisively past `cs3`.
   - **Criterion 2 (end-to-end after hand-off `q_fin` vs reference lines):** Directly targets the project's largest Criterion-2 deficit — `T4` finished `q_40` (`pkb1g18 .773` vs `base 27B .876` and `teacher .875`, a `−.103` gap) — while closing `T3` (`cs3 .928` vs `27B .950` / `teacher .973`) and `T1pub` (`cs3 .558` vs `teacher .566`, `27B` `11/12` feas) by training strictly on converged-finisher-verified basins.
   - **Criterion 3 (transfer to unseen `EngiBench` `Beams2D` + `HeatConduction2D`):** Held-out problems and EngiBench tasks are never touched; preserving concise native `<think>` reasoning (and suppressing think-budget runaways and in-basin overfitting) directly protects and improves zero-shot FEM transfer.

---

## 2. Why Earlier Supervised Steps Gave Small or Negative Results, and How `cbd1` Avoids Each Cause

| Earlier supervised step (project record) | Recorded result | Root causes of small / negative result | How `cbd1` eliminates every cause |
|---|---|---|---|
| **`cs3`** (Flash-teacher episodes, all families, from base 9B) | Large gain over base 9B (`T1pub .371`, `T2pub .694`, `T3 .633`, `T4 .597`), then plateau | Imitating raw 1-shot teacher episodes copies the teacher's dead ends, terminal tuning, and suboptimal basins (`T3` `.633`, `T4` `.597`, `T1pub` 9/12 feas); collected before current sets/finishers existed. | Uses **Finisher-Oracle Beam Search (`W = 3`)** with `base 27B` + converged finishers + **DAG-Ancestor Causal Filtering** (Gate 3), surpassing 1-shot teachers and excising all dead ends and terminal polishing. |
| **`lab27 step 8`** (`11,416` cumulative teacher rows incl. `574` Flash T1pub ×4, 714 steps @ `lr 1e-4`, from `cs3`) | `T1pub (a) −.005 (se .065)`, `T3 +.029`, `T4 (b) +.026` (steps 6–7: `+.027`, `−.006`) | (1) **Myopic 1-step isolated replies** screened only by 6-call raw continuation of an older model (`lab27 step 4`), never full multi-step basin leaps verified by converged finishers; (2) **Unweighted CE over foreign `27B`/`Flash` `<think>` traces** (~97% of gradient on verbose foreign prose vs ~3% on verified `ACTION`); (3) **Cumulative stale dilution & `×4` row duplication** (`1,301` obsolete old-T1 rows, missing 40 new T4 headroom boards); (4) **No negative contrast** against learner failures; (5) **714 steps at `lr 1e-4` with zero KL anchor** (overwrites RL). | (1) Multi-step **Finisher-Oracle Beam Search** (`H = 4..6` chained to basin convergence) verified by converged `fin_t4d1` / `fin_t3f m_cont` / `L_full` / pure crossing; (2) **`M_RL`-native concise `<think>`** + **50/50 span balance**; (3) Fresh current-split train data (`88` T4 boards, `50` T3 archive frames, `9` T1pub circuits), **0 stale T1 rows**, **0 row duplication** (1 exact epoch); (4) State-matched **contrastive pairs $(y^+, y^-)$**; (5) **1 epoch at `lr 1e-5`** with `DPO` + `LUFFY` + `KL = 0.05` on-policy anchor. |
| **`scr1 / scr2`** (supervised rounds on model's own simulator-screened replies) | No gain | **Support ceiling (`Yue et al., arXiv:2504.13837`):** filtering 9B's own replies cannot inject strategies 9B never generates (`T3` member deletion + Ti6Al4V/S355, `T4` `.782/.876` layouts, `Sau_CFCC`-class repairs); unanchored CE reinforced local tweaks and verbose CoT. | Primary positive targets come from **beyond-9B support** (free `base 27B` amplified by `W = 3` Finisher-Oracle Beam Search on training problems); 9B's own breakthroughs (Stream 3) enter only as a minor complement contrastively paired against sibling failures. |
| **`pref1`** (DPO on own replies) | **`+.025 (se .007)`** (*only* post-`cs3` offline step `> 3 SE`) | Worked *because* reference-anchored contrastive loss (`DPO`) respected the KL manifold and suppressed bad moves. Stayed small because (1) winners were capped at 9B's own replies; (2) pure DPO suffers **likelihood displacement** (`Pang et al., arXiv:2404.19733` §2.2), failing to raise $\pi_\theta(y^+)$ on out-of-mode moves; (3) unweighted sequence log-ratios let long `<think>` dominate `ACTION`. | Scales `pref1`'s working contrastive mechanism to **beyond-9B Finisher-Oracle Beam Search winners $y^+$**, pairs `DPO` with **bounded `LUFFY` positive support injection** (preventing likelihood displacement without $1/\pi_\theta$ explosion), applies **50/50 span-balanced token weights**, and adds **all-4-family on-policy reverse-KL anchoring**. |
| **`Rationale SFT probe`** (matched rationale, action-only, shuffled arms on older dataset) | **Rationale SFT hurt** | (1) Unweighted CE put `~97%` of gradient on long unverified rationale prose vs `~3%` on verified `ACTION`; (2) Foreign/off-policy rationales (and `base 27B`'s `~6.5–7k` tokens) drag 9B off its native manifold and inflate think lengths; (3) Rationales were never verified to causally entail `ACTION` and contained unverified mental solver guesses. | Never trains on raw foreign `base 27B` `<think>`. Uses **`M_RL`-native concise self-rationalization** (`L_think <= min(6,400, L_q75(M_RL, f))`) selected by **Gate 4's Bayesian span-balanced joint likelihood** subject to forward causal action-entailment ($\Delta_{\text{lift}} > 0$ + greedy `PARENT` & full verb-set match on unmodified $x_t$, zero solver-output forecasts) plus **50/50 span balance** so verified actions always carry 50% of gradient while preserving `11-25` physical reasoning. |
| **GPT teacher full-working elicitation** | Closed by provider safeguards | Proprietary API safeguard block; paid API dependency. | **Zero** GPT or external paid API calls. Uses strictly open local weights (`base Qwen3.8-27B` + our own `Qwen3.5-9B` $M_{\text{RL}}$) and local physical simulators (`$0.00` USD). |

---

## 3. Complete Specification of the Supervised Stage (`cbd1`)

### 3.1 Start Checkpoint ($M_{\text{RL}}$)

Fixed deterministically from Stage 11 (`mfr1`)'s held-out evaluation `98u_evalmfr1_9b` under the standing `PATH.md:20–23` acceptance rule plus Criterion-1 preservation (`STAGE8_GEMINI.md` §3, `STAGE11_GEMINI.md` §3.1):

- Let `d_T3b` be Stage 11's own target (`T3 (b)` raw `S_40` vs `fcr1g17`), `think[f]` be Stage 11's held-out think-budget rate on family $f$, and $\operatorname{sep}_{\text{C1}}(f) \equiv (d_{f\text{ vs cs3}} > \text{se\_prob}) \land (d_{f\text{ vs cs3}} > \text{se\_seed})$.
- **If** `mfr1` ended cleanly, `d_T3b >= 0`, `max_f think[f] <= 0.15`, **and** $\operatorname{sep}_{\text{C1}}(\text{T4}) \land \operatorname{sep}_{\text{C1}}(\text{T2pub})$ both hold on `mfr1g<N>`:
  **$M_{\text{RL}} = \texttt{merged\_mfr1g<N>}$** (`mfr1g<N>` merged onto `merged_fcr1g17`).
- **Otherwise** (Stage 11 regressed `T3 (b) < 0`, exceeded `.15` think-budget rate, or lost Criterion 1 on `T4` or `T2pub`):
  **$M_{\text{RL}} = \texttt{merged\_fcr1g17}$** (already built and SHA1-verified on Orchard `$R9/merged_fcr1g17`, holding Criterion 1 decisively on `T4 +.081 (.023; .031)` and `T2pub +.058 (.027; .007)` with wide think-budget headroom `.054 / .074 / .084 / .005`).
- **Adapter & reference setup (`ProRL §2.3.1`):** Mount a fresh LoRA (`r = 64, alpha = 128`, matching the lineage's installed LoRA geometry) on merged $M_{\text{RL}}$ and freeze $\pi_{\text{ref}} \equiv M_{\text{RL}}$.

---

### 3.2 Where the Targets Come From (Four Data Streams, `$0.00` Paid API Cost)

All training data comes strictly from **`split == "train"`** problems under the unchanged format-v2 `harness_rs1` prompt (`think_budget = 8,000`, `k_recent = 3`). Held-out problems, `EngiBench` tasks, `BASELINES_C2.md` held-out reference episodes, and `witnesses_private` are **never read**.

**Why `base Qwen3.8-27B` is the primary target generator on `T4`, `T3`, and `T1pub` — and explicitly excluded on `T2pub` (`BASELINES_C2.md`):**
- On **`T4`**, free local `base 27B` scores raw `S_40 = .782` and `q_40 = .868 -> .876` (`30/30` feas) — roughly `+.10` above the 9B RL lineage (`pkb1g18` raw `.667` / `q_40 .773`; `fcr1g17` `+.011` above `pkb1g18`) and tying/beating the paid teacher (`.875`).
- On **`T1pub`**, `base 27B` scores raw `S_40 = .471` with **`11/12` (`92%`) feasible** — beating both `fcr1g17` (`+.006` over `cs3 .371`) and the paid teacher (`9/12`).
- On **`T3`**, `base 27B` reaches finished `q_40 = .950` (`29/30` feas; `.983` conditional on feasible; median finished mass **`785.9 kg`**, lower than the paid teacher's `803.5 kg`), showing it already discovers deep off-`d_0` structural classes (`REMOVE_MEMBER` + `Ti6Al4V/S355` + `MOVE_JOINT`) — while its single-shot raw `S_40` (`.647`) lags only because 1-shot rollouts wander through dead ends before landing. Amplifying `base 27B` with **width-3 Finisher-Oracle Beam Search** prunes dead ends and compounds multi-axis leaps in the opening calls.
- On **`T2pub`**, `base 27B` scores `.671` — **below** both `cs3` (`.694`) and `fcr1g17` (`.752`, `+.058` over `cs3`). Therefore **`base 27B` is never used on `T2pub`**; `T2pub` is strictly protected via Stream 4 on-policy reverse-KL anchoring to $M_{\text{RL}}$.

#### Stream 1 — Finisher-Oracle Beam Search (`ExIt`, `arXiv:1705.08439`) with Free `base Qwen3.8-27B` From `design0`
Runs `base 27B` (BF16 `~54 GB`, starting immediately on free `drc` GPU 4 while Stage 11 finishes, then across 4 independent BF16 replicas on Orchard's 4×H100 80 GB) as an exact forward-pruning beam search with **beam width $W = 3$** (exact standing multi-seed count `S = 3`) and **recorded stage horizons $H_f$** (`H = 4` calls on `T4` and `T3`, `T4D1_ITEMS:23–26`; `H = 6` calls on `T1pub`, `EVIDENCE.md:20`):
- At each stage $r = 1, 2, \dots$ from the active episode state $s_{r-1}$ (starting at `design0`), expand $W = 3$ independent `base 27B` continuations of length $H_f$ counted calls (capped at episode budget `B = 40`).
- Evaluate every branch with the family's training-time oracle (Gate 2: `fin_t4d1` `hw` on `T4`, `fin_t3f` unrounded `m_cont` on `T3`, pure crossing `w(c_feas)·q_join` until feasible then `L_full` holding `M` fixed on `T1pub`) and advance **strictly** from the single winning branch $b_r^*$ (breaking ties by highest raw `S_40` partial score).
- **Natural basin-arrival termination (`12-10`, zero arbitrary stage count):** stop expanding a problem as soon as `calls == 40` **or** a full stage yields zero basin-oracle improvement across all 3 branches (so trajectories terminate cleanly upon entering the optimal basin, never accumulating terminal polishing turns).
- **Exact training splits covered (stored splits verbatim, zero counts by eye):**
  - **`T4`:** all **88** training boards in `pool_pkb1` (`47` headroom + `41` repair).
  - **`T3`:** all **50** training frames active in `cbr1`/`mfr1`'s 7-regime archive (`PATH_STAGE10_CBR1.md`).
  - **`T1pub`:** all **9** training circuits in `pool_pkb1` × **3** independent beam roots (`S = 3` seeds = `27` beam searches).
- Because pruning happens strictly forward between $H_f$-call stages, every winning beam path is a **100% authentic, unbroken `harness_rs1` episode** with zero deleted node IDs or broken prompt references.

#### Stream 2 — On-Learner-State Multi-Step `DAgger` Beam Windows (`arXiv:1011.0686`) at $M_{\text{RL}}$'s Bottleneck States
Eliminates covariate shift by launching single-stage width-$W = 3$, horizon-$H_f$ `base 27B` continuations **directly from training states actually visited and struggled on by $M_{\text{RL}}$** (harvested directly from stored `cbr1` / `mfr1` `rollouts_gpg` where $M_{\text{RL}}$'s own 8 on-policy siblings already exist on disk), using an exact **one-start-per-cell / per-board** deterministic selection rule (zero counts picked by eye):
- **`T3|improve` (`H = 4`):** **one** most-recent zero-contrast (`max_i G+_i == 0`) start per distinct populated `(pid, σ)` cell from `$R9/{cbr1,mfr1}/rollouts_gpg` (`#feas` and `#post`), teaching 9B how to chain `REMOVE_MEMBER` + `SET_MATERIAL` + `MOVE_JOINT` and stabilize off-`d_0` classes from the exact states where 9B loops `SET_RADIUS`.
- **`T1pub|repair` (`H = 6`, early-stop at first feasibility):** **one** most-recent failed (`0/8` or `< 4/8` crossing) start per distinct populated `vs|pid|names` cell from `$R9/{cbr1,mfr1}/rollouts_gpg`, teaching 9B to break no-settling `Ts` + `vos_abs` + `PM_max` locks where 9B stalls in `BUNDLE` loops.
- **`T1pub|improve` (`H = 6`):** **one** earliest-call feasible start (and **one** `#post` start where present) per distinct `(pid, M_tuple)` cell in `pool_pkb1` across all 9 training circuits where $M_{\text{RL}}$'s `H = 6` rollout fails to raise `L_full`.
- **`T4|improve` (`H = 4`):** **one** most-recent zero-contrast `#sheets` start and **one** zero-contrast `#post` start per board across the **88** training boards from `$R9/{cbr1,mfr1}/rollouts_gpg` where $M_{\text{RL}}$ stayed below Stream 1's board finished quality.

#### Stream 3 — Self-Breakthrough Harvesting (CPU-Only from Stored Lineage Train Rollouts)
Scans stored `split == "train"` actor logs on Orchard (`$R9/{pkb1,exr1,fcr1,cbr1,mfr1}/rollouts_gpg`, Baldwinian — operator designs never enter prefixes) to harvest rare verified 9B-native breakthroughs already discovered during RL:
- `T3|improve` off-`d_0` structural crossings with `G+ > 0, D == 0` (including `cbr1`'s 23 `G+ >= .05` frontier entries and `mfr1`'s breakthroughs);
- `T1pub|repair` clean crossings (`L_think < 6,400`) on hard `< 4/8` starts;
- `T4|improve` `G+ > 0, D == 0` discrete class jumps.
Each harvested winner is paired directly with a `G+ = 0` sibling from the **exact same rollout group** at zero extra GPU cost.

#### Stream 4 — All-4-Family On-Policy Reverse-KL Anchor Pool (Zero Simulator Calls)
Fixed `split == "train"` prompts drawn equally across all four families (`1/4` each, matching `dopt/score.py`'s equal all-family weighting):
- **`T2pub`:** `pool_t2pub` (`1,658` prefixes across all 50 training airfoils, already on Orchard);
- **`T4`, `T3`, `T1pub`:** `pool_pkb1` (`10,758` prefixes, already on Orchard).

---

### 3.3 How Targets Are Checked Against the Simulator Before Becoming Rows (Five Deterministic Gates)

Every candidate trajectory $\tau^+$ must pass **all five gates** before a single training row is written:

1. **Gate 1 — Replay & Simulator Integrity (`env.solve`):**
   Every action in $\tau^+$ executes cleanly in the family's exact simulator (`scikit-fem`, `frame3d2`, `ngspice`) on a `split == "train"` problem with zero parse errors, zero harness refusals, zero solver divergences on target nodes, and zero access to `witnesses_private`.
2. **Gate 2 — Converged Training-Time Basin Verification (Finisher-Oracle Gate, aligned to `12-10`):**
   On Stream 1 (which stops at $c_{\text{stop}} \le 40$ upon basin convergence), finished `S_40` is evaluated by holding the final basin value constant from $c_{\text{stop}}$ through call `40` (matching `S_40`'s exact definition with no further improvement):
   - **`T4|improve`:** Value every feasible class by **`fin_t4d1.finish` (`hw` mode)** with A9 residual (`t4val.py`). Admit $\tau^+$ iff $C^* \ne C_0$ improves finished utility above A9 residual, $D(\tau^+) = 0$, and $\tau^+$ strictly beats $M_{\text{RL}}$'s paired rollout on that board/state (both terminal finished utility and, on Stream 1, best-class finished `S_40`).
   - **`T3|improve`:** Value both $C_0$ and every new raw-feasible class symmetrically by **`fin_t3f` unrounded continuous `m_cont`** (`pkval.cbr1_t3_value`, `end` present, finite, no `end_failure`, `2e-4` stopping criticality). Admit $\tau^+$ iff $C^* \ne C_0$ improves $B(C^*) > B(C_0) + 2\times 10^{-4}$, $D(\tau^+) = 0$, and $\tau^+$ strictly beats $M_{\text{RL}}$'s paired rollout on `m_cont` (and, on Stream 1, best-class continuous-finished `S_40`).
   - **`T1pub|improve`:** Value $d_0$ and raw-improving terminal incumbent $d_{\text{end}}$ ($F(d_{\text{end}}) > F(d_0)$) by Stage 7's deterministic full-dimension continuous sweep **`L_full`** holding integer multipliers `M` fixed (plus `fin_fd` on Stream-1 final incumbents on `trace` CPUs). Admit $\tau^+$ iff $B(d_{\text{end}}) > B(d_0)$ (rejecting in-basin continuous tweaks) and $\tau^+$ beats $M_{\text{RL}}$'s paired rollout.
   - **Repair (`T1pub|repair`, `T3|repair`, `T4|repair`):** Pure verifiable crossing (`fcr1x`, `DeepSeek-R1 §2.2`): admit $\tau^+$ iff it reaches raw feasibility and strictly beats $M_{\text{RL}}$'s paired rollout on `w(c_feas)·q_join` (`configs/q_table_fcr1.json`, `0` if infeasible). Partial-`ΔV` trajectories that stay infeasible are **never** admitted.
3. **Gate 3 — DAG-Ancestor Causal Turn Filtering (Excises Dead Ends & Terminal Polishing):**
   In each admitted trajectory $\tau^+$, trace the exact design-DAG ancestor chain to the best-finishing node $d^*$ and first-feasible node $d_{\text{feas}}$: $\mathcal{A}(\tau^+) = \operatorname{Ancestors}(d^*) \cup \operatorname{Ancestors}(d_{\text{feas}})$.
   - Emit rows **only** for turns $t \in \mathcal{A}(\tau^+)$ that advance repair toward $d_{\text{feas}}$, cross feasibility, enter a new discrete/structural class (or multi-parameter `BUNDLE` leap on `T1pub`), backtrack via `PARENT:` onto the winning lineage, or stabilize an infeasible `#post` stepping stone along $\mathcal{A}(\tau^+)$.
   - **Drop** all off-chain dead-end turns ($t \notin \mathcal{A}(\tau^+)$) and all post-arrival in-basin continuous polishing turns (same class after $C(d^*)$ is feasible on `T3`/`T4`, or single-param continuous tweaks not raising `L_full` on `T1pub`). Dropped turns remain in the prompt history of later turns so every kept prompt $x_t$ stays 100% authentic.
4. **Gate 4 — Bayesian-Verified On-Policy Self-Rationalization Bridge & Causal Action-Entailment Filter (Kills `Rationale SFT` Toxicity & `base 27B`'s 6.5k-Token Bloat):**
   Let $L_{\text{cap}}(f) = \min\bigl(6{,}400,\; L_{q75}(M_{\text{RL}}, f)\bigr)$, where `6,400 = L_max - L_max/5` is DAPO's exact zero-penalty ceiling (`arXiv:2503.14476 §3.4 Eq. 13`) and $L_{q75}(M_{\text{RL}}, f)$ is $M_{\text{RL}}$'s own stored 75th-percentile valid think length on family $f$.
   - For **Stream 3** ($M_{\text{RL}}$'s own breakthroughs), $z_t^+$ is already $M_{\text{RL}}$-native; require `L_think(z_t^+) <= L_cap(f)`.
   - For **Streams 1 & 2** (`base 27B` causal turns `(x_t, z_t^{27B}, a_t^+)`): **never** train on raw bloated `base 27B` `<think>` traces (`~6.5–7k` foreign tokens). Instead, run offline `M_RL` self-rationalization (`STaR`, `arXiv:2203.14465 §3.1`, zero simulator calls, `$0` API cost) sampling $m = 4$ concise $M_{\text{RL}}$-native candidates $z_t^{(1..4)}$ capped at $L_{\text{cap}}(f)$ (`2` conditioned on `(x_t, target_action = a_t^+)`; `2` also given a forecast-stripped physical-mechanism digest of $z_t^{\text{27B}}$ produced locally by `base 27B` with all numerical solver predictions removed). If $z_t^{\text{27B}}$ itself satisfies `L_think <= L_cap(f)` and contains zero solver forecasts, include it in the same candidate set.
   - **Forward Causal Action-Entailment & Bayesian Span-Balanced Joint Likelihood Selection (hint stripped; exact unmodified `harness_rs1` prompt $x_t$):** Score every candidate $z$ under frozen $M_{\text{RL}}$ against $M_{\text{RL}}$'s paired losing trace $z_t^-$ (Gate 5) via:
     $$\Delta_{\text{lift}}(z) = \frac{1}{|a_t^+|}\log M_{\text{RL}}\!\left(a_t^+ \;\middle|\; x_t, z\right) - \frac{1}{|a_t^+|}\log M_{\text{RL}}\!\left(a_t^+ \;\middle|\; x_t, z_t^-\right),$$
     $$J_{M_{\text{RL}}}(z, a_t^+ \mid x_t) = \frac{1}{2|z|}\log M_{\text{RL}}(z \mid x_t) + \frac{1}{2|a_t^+|}\log M_{\text{RL}}(a_t^+ \mid x_t, z).$$
     Keep candidate $z$ **iff**: (a) $\Delta_{\text{lift}}(z) > 0$; (b) greedy post-`</think>` decoding from $M_{\text{RL}}(\cdot \mid x_t, z)$ matches $a_t^+$'s exact `PARENT:` node ID and full action verb set (preventing disconnected hindsight filler); and (c) deterministic filter confirms zero hint leakage and zero numerical solver-output forecasting. Among passing candidates, select **`argmax J_{M_RL}(z, a_t^+ | x_t)`** — simultaneously rewarding genuine $M_{\text{RL}}$-native physical reasoning (penalizing unnatural post-hoc hint-copying and minimizing initial KL shift, `RL's Razor`) and strong full-argument entailment of $a_t^+$, in exact 50/50 symmetry with the training loss. If no candidate passes, **drop the turn**.
5. **Gate 5 — State-Matched On-Policy Negative Matching:**
   - Every kept turn `(x_t, y_t^+)` is paired with $M_{\text{RL}}$'s **own on-policy reply $y_t^- = (z_t^-, a_t^-)$ at the exact same prompt $x_t$**: directly from stored `cbr1`/`mfr1` sibling logs on Streams 2–3, or from a single on-policy `M_RL` reply checked against the simulator on Stream 1.
   - If $y_t^-$ already matches $a_t^+$'s verified basin quality (or crosses feasibility at equal/better `w(c_feas)·q_join`), **drop the turn** (already mastered by $M_{\text{RL}}$ — zero wasted KL shift). Budget-ended ($L_{\text{think}} \ge 8{,}000$), in-basin stalled, or infeasible replies of $M_{\text{RL}}$ are retained explicitly as $y_t^-$ so contrastive training simultaneously suppresses stalls and think-budget runaways.

---

### 3.4 Row Format: What the Model Sees and What It Is Trained to Write

- **What the model sees (input prompt $x_t$):** The **exact, unmodified format-v2 `harness_rs1` prompt** (system instructions, problem spec, design table, `k_recent = 3` recent designs and simulator readings, current node state). Zero new actions, zero element hints, zero solver-forecast prompts, zero witness fields.
- **What the model is trained to write (reply $y = (z, a)$):** The **exact, unmodified `harness_rs1` assistant format**, explicitly partitioned at the `</think>` boundary into two spans:
  - **Reasoning span $z$:** `<think>\n{concise M_RL-native, forward-entailing physical reasoning}\n</think>` (`L_think <= min(6,400, L_q75(M_RL, f))`);
  - **Decision span $a$:** `PARENT: #{parent_id}\nACTION: {verified domain-native VERB(...) or BUNDLE[...]}`.
- **Two record formats in each training step:**
  1. **Contrastive basin-leap row:** `(x_t, y_t^+ = (z_t^+, a_t^+), y_t^- = (z_t^-, a_t^-))` across `T4`, `T3`, and `T1pub` (passing Gates 1–5);
  2. **On-policy reverse-KL anchor row:** `(x_a, y_a ~ π_θ(· | x_a))` across all four families (`T2pub`, `T4`, `T3`, `T1pub`; single-turn vLLM generation refreshed on-policy each step, `0` simulator calls).

---

### 3.5 Loss Function and Schedule

For any contrastive pair $i = (x_i, y_i^+, y_i^-)$ with frozen reference $\pi_{\text{ref}} \equiv M_{\text{RL}}$ and target decision span length $|a_i^+|$, define the **50/50 span-balanced per-token weights $w_t$** (scaling each `<think>` span to carry the exact same total weight $|a_i^+|$ as the verified `decision` span — eliminating the ~97:3 prose-domination bias of unweighted CE while preserving canonical `DPO` sequence-sum saturation at $\beta_{\text{DPO}} = 0.1$):
$$w_t = \begin{cases} 1 & t \in a_i^+, \\ |a_i^+| / |z_i^+| & t \in z_i^+, \end{cases} \qquad w_t = \begin{cases} |a_i^+| / |a_i^-| & t \in a_i^-, \\ |a_i^+| / |z_i^-| & t \in z_i^-, \end{cases}$$
so $\sum_{t \in y_i^+} w_t = \sum_{t \in y_i^-} w_t = 2|a_i^+|$ identically (exact 50/50 parity between reasoning and decision, zero length bias between $y^+$ and $y^-$). Define the span-balanced log-ratio sum:
$$S_\theta(y_i \mid x_i) \;=\; \sum_{t \in y_i} w_t \log \frac{\pi_\theta(y_{i,t} \mid x_i, y_{i,<t})}{\pi_{\text{ref}}(y_{i,t} \mid x_i, y_{i,<t})}.$$

Each optimizer step minimizes the three-term **Contrastive-Anchored Basin Distillation (`CBD`) loss**, expressed strictly in the **exact per-effective-token (`token-mean`) units** of `losses.dopt_gpg_fcr1` so all three terms share exact dimensional parity:
$$\mathcal{L}_{\text{CBD}}(\theta) \;=\; \frac{\sum_{i \in \mathcal{B}_{\text{pair}}}\Bigl(\ell_i^{\text{DPO}}(\theta) \;+\; \ell_i^{\text{LUFFY}}(\theta)\Bigr)}{\sum_{i \in \mathcal{B}_{\text{pair}}} 2|a_i^+|} \;+\; \beta_{\text{KL}}\,\frac{\sum_{j \in \mathcal{B}_{\text{anc}}}\sum_{t=1}^{|y_j|} D_{\text{KL}}^{\text{low\_var}}\!\bigl(\pi_\theta(\cdot \mid x_j, y_{j,<t}) \,\|\, M_{\text{RL}}(\cdot \mid x_j, y_{j,<t})\bigr)}{\sum_{j \in \mathcal{B}_{\text{anc}}} |y_j|},$$
where:

1. **Span-Balanced Reference-Anchored Contrastive Term (`DPO`, `arXiv:2305.18290` §4 Eq. 7):**
   $$\ell_i^{\text{DPO}}(\theta) \;=\; -\log \sigma\!\Bigl(\beta_{\text{DPO}}\bigl[S_\theta(y_i^+ \mid x_i) - S_\theta(y_i^- \mid x_i)\bigr]\Bigr),$$
   with $\beta_{\text{DPO}}$ set to `pref1`'s stored DPO $\beta$ (fallback `0.1`, canonical `DPO §5` / `RPO §2.2`). Because $S_\theta$ has effective mass $2|a_i^+| \approx 100$ tokens, canonical $\beta_{\text{DPO}} = 0.1$ saturates cleanly once per-token log-odds separate $y^+$ from $y^-$ while contributing bounded per-effective-token gradient $\le 0.5\beta_{\text{DPO}} = 0.05$ at init.

2. **Span-Balanced Bounded Positive Support-Injection Term (`Iterative RPO`, `arXiv:2404.19733` §2.2 Eq. 2 + `LUFFY`, `arXiv:2504.14945` §3.2):**
   $$\ell_i^{\text{LUFFY}}(\theta) \;=\; -\sum_{t \in y_i^+} w_t\,\frac{\pi_\theta(y_{i,t}^+ \mid x_i, y_{i,<t}^+)}{\pi_\theta(y_{i,t}^+ \mid x_i, y_{i,<t}^+) + \gamma}, \qquad \gamma = 0.1.$$
   *Why `LUFFY` replaces raw NLL inside `RPO`:* Pure DPO can fail to lift out-of-mode winners (`likelihood displacement`), whereas raw NLL (`-log π_θ`) carries an unbounded $1/\pi_\theta$ gradient pole that explodes $D_{\text{KL}}(\pi_\theta \| M_{\text{RL}})$ on off-policy tokens and collapses entropy ($\pi_\theta \to 1$). `LUFFY`'s shaping $\pi_\theta/(\pi_\theta + 0.1)$ (already installed in `losses.dopt_gpg_luffy`) bounds its per-effective-token $\nabla \log \pi_\theta$ weight strictly by `0.25` (peaking at pivotal uncertain decision tokens $\pi_\theta = 0.10$, vanishing as $\pi_\theta \to 0$ on outlier tokens, and tapering to `0.086` at $\pi_\theta = 0.95$ to preserve exploration entropy for follow-up RL), while Term 1's clean constant-scale DPO gradient lifts ultra-rare verified action tokens (such as `REMOVE_MEMBER` or `S355`) into `LUFFY`'s active peak zone.

3. **All-4-Family On-Policy Reverse-KL Anchor (`GKD`, `arXiv:2306.13649` §2; `RL's Razor`, `arXiv:2509.04259` §§4–5):**
   Exact standing **`\beta_{\text{KL}} = 0.05`** (`low_var_kl` to $M_{\text{RL}}$) computed over `64` single-turn anchor replies (`16` each from `T2pub`, `T4`, `T3`, `T1pub`) sampled **on-policy from current $\pi_\theta$ at every step** (reusing `impl_mfr1`'s `T2pub|anchor` single-turn vLLM dispatch, `0` simulator calls). Because both terms are normalized per effective token, `0.05 · ∇D_KL` sits in exact `1:1` dimensional parity with Term 1 (`~0.05`) and Term 2 (`~0.10–0.25`), matching the proven `KL = 0.05` balance of Stages 2–11.

#### Schedule & Stopping Rule (Zero Constants Set by Eye)
- **Epochs:** **1 exact epoch** over all unique Gate-1–5-verified contrastive pairs (`0` duplicated rows) — matching both this project's installed supervised schedule (`lab27` step 7: `9,120 / 16 = 570` steps = 1 epoch; step 8: `11,416 / 16 = 714` steps = 1 epoch, `EVIDENCE.md:21–22`) and `DPO` (`arXiv:2305.18290` Appendix B: 1 epoch to avoid overfitting preferences).
- **Batch size:** **`64` family-stratified contrastive pairs + `64` on-policy anchor prompts (`16 × 4` families)** per optimizer step (matching the lineage's installed `64`-start batch size of Stages 6–11 and `dopt/score.py`'s equal `1/4` all-family weighting).
- **Optimizer & LR schedule:** Fresh LoRA (`r = 64, alpha = 128`) on $M_{\text{RL}}$, fresh AdamW at the exact RL learning rate **`lr = 1e-5`** (betas `[0.9, 0.95]`, grad-clip `1.0`, **cosine decay to `0`** over the 1 epoch — avoiding `lab27`'s destructive `10×`-higher `lr = 1e-4` over `714` steps).
- **Standing think-budget stop rule (`PATH.md:24`):** Evaluated live at every step on the `64` on-policy anchor replies across all 4 families; if `think_end == "budget"` exceeds **`0.15`** for two consecutive steps, write `STOP_REQUEST` and stop early.

#### Exact Basis of Every Threshold and Constant in `cbd1`

| Threshold / Constant | Value | Exact Basis (never set by eye) |
|---|---|---|
| Beam width $W$ | `3` | Standing project seed count `S = 3` (`BASELINES_C2.md`, `PATH.md`) |
| Beam horizons $H_f$ | `4` (`T4`, `T3`), `6` (`T1pub`) | Recorded post-jump recovery horizon (`T4D1_ITEMS:23–26`) and T1pub horizon (`EVIDENCE.md:20`) |
| Episode call cap $B$ | `40` | Score definition `S_40` |
| Stream-2 start selection | `1` start per distinct cell (`(pid,σ)`, `vs\|pid\|names`, `(pid,M)`) / per board (`88`) | Exact partition of stored archives and train boards (zero hand-picked cap) |
| Basin tolerances | `2e-4` (`T3`), A9 residual (`T4`), `B > B_0` & `F > F_0` (`T1pub`) | `fin_t3f` stopping criticality (`FINISHER_T3:176–192`), `t4val.py` A9, `PATH.md:346` |
| Rationalization draw $m$ | `4` (`2` hint-only + `2` stripped-digest) | Installed `rs1k`/`t4d1` sibling count (`4`, `PATH.md:124`), equal 50/50 split |
| Positive `<think>` ceiling | `min(6,400, L_q75(M_RL, f))` | DAPO exact `L_max - L_max/5 = 6,400` (`arXiv:2503.14476 §3.4 Eq. 13`) $\cap$ stored $M_{\text{RL}}$ per-family q75 |
| Causal entailment rule | $\Delta_{\text{lift}} > 0$ + greedy `PARENT` & full verb-set match + $\arg\max J_{M_{\text{RL}}}$ | Strictly positive counterfactual lift + exact syntax entailment + MAP span-balanced joint likelihood |
| Span weight parity (`z` / `a`) | Equal `|a_i^+|` mass each (`2|a_i^+|` total) | Exact structural 50/50 parity between the two spans of a reply, matching `DPO` scale |
| $\beta_{\text{DPO}}$ / $\gamma$ / $\alpha$ / $\beta_{\text{KL}}$ | `pref1` $\beta$ (fallback `0.1`) / `0.1` / `1.0` / `0.05` | Stored `pref1` (`DPO §5`), installed `losses.dopt_gpg_luffy` (`LUFFY §3.2`), unweighted `RPO §2.2`, standing `KL = 0.05` (`PATH.md`) |
| Batch & anchor split | `64` pairs + `64` anchors (`16 × 4` families) | Installed `64`-prompt batch (Stages 6–11) + equal `1/4` all-family weighting (`dopt/score.py`) |
| Epochs / LR / LoRA / Think line | `1` epoch / `lr 1e-5` cosine / `r64, a128` / `.15` (2 steps) | Installed `lab27` (`1` epoch, `EVIDENCE.md:21–22`) & `DPO` App. B; lineage RL LR & LoRA; `PATH.md:24` |

---

### 3.6 How the Gains RL Already Made Survive the Stage ("SFT After RL Overwrites RL")

Standard SFT overwrites RL (`PATH.md:31`, `Shenfeld et al., arXiv:2509.04259` §§4–5) because it applies high-LR unanchored forward-KL cross-entropy (`lr = 1e-4`, `714` steps) with an unbounded $1/\pi_\theta$ gradient pole over thousands of foreign prose tokens, driving $D_{\text{KL}}(\pi_\theta \| M_{\text{RL}})$ far off the RL policy manifold. `cbd1` prevents RL overwrite through **five explicit, complementary mechanisms**:

1. **Reference-anchored contrastive parameterization (`DPO`, `pref1` record):** Term 1 updates strictly through $\log(\pi_\theta / M_{\text{RL}})$ anchored to frozen $M_{\text{RL}}$ — the exact family of objective that already produced the project's only positive post-`cs3` offline gain (`pref1`: `+.025`, se `.007`).
2. **Elimination of SFT's $1/\pi_\theta$ KL explosion (`LUFFY §3.2`, `RL's Razor §§4–5`):** Term 2 replaces raw `-log π_θ` with bounded $\pi_\theta/(\pi_\theta + 0.1)$ (gradient weight $\le 0.25$ in $\nabla \log \pi_\theta$, vanishing on outlier tokens), preventing out-of-distribution tokens from tearing apart RL's weights.
3. **Explicit all-4-family on-policy reverse-KL anchor in `1:1` per-token parity (`GKD §2`, `RL's Razor §§4–5`):** At every optimizer step, `64` fresh on-policy replies (`16` each from `T2pub`, `T4`, `T3`, `T1pub`) carry exact `KL = 0.05` (`low_var_kl`) back to $M_{\text{RL}}$ on the exact same per-effective-token scale as Terms 1–2. Crucially, **`T2pub` receives zero `base 27B` pairs**, so `T2pub` experiences **pure mode-seeking reverse-KL retention** locking in `fcr1g17`'s `+.058` lead (`MOVE_CP` verb mix and `2,354`-token conciseness).
4. **`M_RL`-native concise reasoning & mastery filtering (Gates 4–5):** Every positive `<think>` $z_t^+$ is selected under $M_{\text{RL}}$'s own joint likelihood (`L_think <= min(6,400, L_q75)`), starting near zero KL shift on `<think>`, and Gate 5 drops every state where $M_{\text{RL}}$ already equals the target so updates touch only genuine RL failure/stall states.
5. **RL-scale optimization budget (`1` epoch at `lr = 1e-5` cosine, fresh LoRA):** Matches the lineage's RL learning rate and step scale rather than `lab27`'s `10×` LR × `714`-step SFT overwrite, gated by the live `.15` on-policy think-budget stop rule.

---

### 3.7 Held-Out Target of `cbd1` (`98w_evalcbd1_9b`, Reusing `98q`/`98s`/`98u` Evaluation Form)

One single 4-family GPU evaluation pass of `cbd1`'s stop checkpoint (merged onto $M_{\text{RL}}$ as `merged_cbd1`) in unchanged `harness_rs1` (`40` counted calls, `3` seeds, no `HANDOFF()`):

- **Single primary held-out target:**
  - **Family:** **`T4`** (`10` held-out v4.2 boards × `3` seeds = `30` episodes)
  - **Part:** **`(b)`** (calls after both paired episodes are feasible plus the final term)
  - **Reading:** paired **best-class finished `S_40` `(b)`** via `t4d1_score.py` (mean with SE over boards and SE over seeds — exact installed stage target of Stages 3 and 6, directly measuring Criterion 2's largest deficit where `base 27B` leads the 9B lineage by `~.10` against `SE ≈ .012`)
  - **Reference arm:** **`M_RL`** (`fcr1g17` stored `98q` episodes, or `mfr1g<N>` stored `98u` episodes per §3.1)
- **Printed beside the primary target in the exact same single 4-family evaluation (zero extra GPU runs):**
  - **Full Criterion-1 table (`cbd1 − cs3`)** across all four families (`T4` stage & raw, `T2pub`, `T3`, `T1pub`), each with `(a)/(b)`, SE over problems and SE over seeds;
  - **`T2pub` retention check (`cbd1 − M_RL` and `cbd1 − cs3`)** verifying RL's `+.058` lead survived;
  - **`T1pub` `(a)`, `(b)`, total `S_40`, and feasible-episode count (`/12`)** per circuit (`Fan_SMC`, `Peng_ACBC`, `Peng_IAC`, `Sau_CFCC`) vs `M_RL` and `cs3`;
  - **`T3` raw `S_40` `(a)/(b)`**, post-feasibility structural class-change / member-removal counts, and finished `q_40` (`fin_t3f` unrounded via `score_c2.py` on CPU) vs `M_RL` and `cs3`;
  - **Held-out think-budget-reached rates** across all four families (standing `.15` acceptance line).

---

## 4. The RL Stage After It (`mfr2`)

If `cbd1` passes acceptance (`T4 (b) >= 0` vs $M_{\text{RL}}$, `max_f think[f] <= .15`, and `T2pub` retains Criterion 1 vs `cs3`), Stage 13 (`mfr2`) mounts a fresh LoRA (`r = 64, alpha = 128`) and fresh AdamW (`lr = 1e-5`, `KL = 0.05` `low_var_kl`) on **`merged_cbd1`** and runs **`impl_mfr1` verbatim (zero new RL trainer code)** — unclipped `RMS` advantage standardization, full `H = 4` causal-masked `T3|improve` on symmetric unrounded `fin_t3f` `m_cont` with frontier-first UCB 7-regime archive (warm-seeded on CPU from `cbd1`'s Stream 1–2 training trajectories plus `cbr1`/`mfr1`), `K = 1` RLOO `j = 0` `H = 6` `T1pub|repair` on `w(c_feas)·q_join` with UCB `vs|pid|names` archive, top-`G+` `ExGRPO`/`LUFFY` replay, budget-closed `vids` with `−1.0·σ_ref` DAPO ramp, `T4` maintenance, and `T2pub|anchor` (`24 / 16 / 7 / 8 / 5 / 4 / 0` draw, flat-progress `W = 6`, `.15` think line). Whereas earlier RL stages stalled because deep `(1,1,1)` truss transitions and `Sau_CFCC`-class circuit repairs lay outside 9B's sampling support, `cbd1`'s entropy-preserving contrastive distillation places those multi-step strategies directly inside `merged_cbd1`'s active support so on-policy `mfr2` can rapidly optimize `S_40` early arrival (`w(c)`), multi-turn radius stabilization on `T3`, and Pass@1 crossing reliability on `T1pub`, measured on **`T3 (b)` raw `S_40` vs `cbd1`** (or **`T1pub (a)` raw `S_40` vs `cbd1`** if `cbd1` already separated `T3` from `cs3` by `> max(se_prob, se_seed)`) to complete 4-of-4 Criterion-1 separation and carry the project's RL claim (`12-02`) into Criteria 2 and 3.

---

## 5. Primary-Source Literature Basis (arXiv ID + Section)

| Component of `cbd1` + `mfr2` | Primary source (arXiv ID + section) | Specific result relied upon |
|---|---|---|
| Why RL alone plateaus on out-of-support solutions, requiring a supervised support-expansion stage | Yue et al. (2025), *Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?*, **arXiv:2504.13837**, **Sections 3 & 4** *(verified in `PATH.md:28`)* | RLVR sharpens sampling toward solutions already reachable by the base/start policy and fails to add solutions outside support — justifying supervised injection of `base 27B` beam-search leaps before `mfr2`. |
| Training-time Finisher-Oracle Beam Search distilled into a fast policy, followed by RL | Anthony, Tian & Barber (NeurIPS 2017), *Thinking Fast and Slow with Deep Learning and Tree Search (Expert Iteration)*, **arXiv:1705.08439**, **Section 2 (§§2.1–2.2)** | Separating a strong search/expert step (beam search guided by an oracle) from supervised distillation into the neural policy expands policy capability beyond single-shot rollouts and seeds subsequent RL. |
| On-learner-state supervision eliminating covariate shift | Ross, Gordon & Bagnell (AISTATS 2011), *A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning (DAgger)*, **arXiv:1011.0686**, **Section 3 (§3.1)** *(cited in `PATH.md:29`)* | Querying the stronger policy on states visited by the current learner (`Stream 2`) corrects exposure bias on the exact failure states the learner encounters. |
| Student-native self-rationalization for verified target actions | Zelikman, Wu, Mu & Goodman (NeurIPS 2022), *STaR: Bootstrapping Reasoning With Reasoning*, **arXiv:2203.14465**, **Section 3 (§3.1, Rationalization)** | Conditioning the student itself on verified target actions to generate student-native reasoning chains, then training on unmodified hint-free prompts, injects reasoning without foreign-CoT style mismatch. |
| Reference-anchored contrastive preference loss & 1-epoch schedule | Rafailov et al. (NeurIPS 2023), *Direct Preference Optimization*, **arXiv:2305.18290**, **Section 4 (Eq. 6–7), Section 5 & Appendix B** | Closed-form KL-constrained preference optimization anchored to frozen $\pi_{\text{ref}} = M_{\text{RL}}$ over 1 epoch suppresses losing modes while keeping updates near $\pi_{\text{ref}}$. |
| Positive likelihood term paired with DPO for reasoning targets | Pang et al. (NeurIPS 2024), *Iterative Reasoning Preference Optimization (Iterative RPO)*, **arXiv:2404.19733**, **Section 2 (§2.2, Eq. 1–2)** | Pairing DPO with a positive pull on winning reasoning trajectories prevents likelihood displacement so out-of-mode winning moves actually rise in probability. |
| Bounded off-policy policy shaping replacing raw NLL (`1/π_θ` protection & entropy preservation) | Yan et al. (NeurIPS 2025), *Learning to Reason under Off-Policy Guidance (LUFFY)*, **arXiv:2504.14945**, **Section 3 (§§3.1–3.2)** *(full text verified in `PATH.md:458`)* | Shaping $f(\pi_\theta) = \pi_\theta / (\pi_\theta + 0.1)$ bounds off-policy gradients (eliminating SFT's $1/\pi_\theta$ KL blowup), peaks on uncertain pivotal decision tokens ($\pi_\theta = 0.10$), and tapers near $1.0$ to preserve entropy for RL. |
| On-policy reverse-KL anchoring & KL-bounded forgetting control | Agarwal et al. (ICLR 2024), *GKD*, **arXiv:2306.13649**, **Section 2**; Shenfeld, Pari & Agrawal (2025), *RL's Razor*, **arXiv:2509.04259**, **Sections 4 & 5** *(verified in `PATH.md:198`, `STAGE11_GEMINI.md` §4)* | Catastrophic forgetting scales with $D_{\text{KL}}(\pi_\theta \| M_{\text{RL}})$ on retained domains; mode-seeking on-policy reverse-KL on all four families (`T2pub`, `T4`, `T3`, `T1pub`) preserves prior RL gains without overwrite. |
| Sequential supervised-then-RL order, stagewise reference reset, & non-forgetting RL | Limozin et al., **arXiv:2604.23747**; Chen et al., **arXiv:2510.18874**; Liu et al., *ProRL*, **arXiv:2505.24864**, **Section 2.3.1** *(verified in `PATH.md:30–33, 133`)* | Sequential supervised expansion followed by KL-anchored RL with reset reference/optimizer outperforms mixed-policy schedules and retains prior skills. |
| Baldwinian converged-finisher basin valuation & zero-penalty think ceiling | Petersen et al., **arXiv:1912.04871**, **Section 3.2**; Setlur et al., **arXiv:2410.08146**, **Sections 3 & 4**; Yu et al., *DAPO*, **arXiv:2503.14476**, **Section 3.4 (Eq. 13)**; Ecoffet et al., *Go-Explore*, **arXiv:2004.12919**, **Phase 1** *(verified in `PATH.md:212, 283, 331–332`)* | Converged inner continuous finishers (`fin_t4d1`, `fin_t3f m_cont`, `L_full`) credit outer structural leaps cleanly; `L_max - L_max/5 = 6,400` sets the exact zero-penalty think ceiling. |

---

## 6. Exact Reuse of Existing Parts vs. New Code and New Data

### Reused Directly (Zero Rewrite)
- **Checkpoints & weights:** `$R9/merged_fcr1g17` (or `$R9/merged_mfr1g<N>`), local `base Qwen3.8-27B` weights already staged on `drc` (`BASELINES_C2.md`), `merge_sft_adapter.py`.
- **Simulators, harness, and converged training-time basin operators:** `harness_rs1` (format-v2, unchanged), `fin_t4d1` (`t4val.py`, A9 residual), `fin_t3f` (`radii-only` `m_cont`, `pkval.cbr1_t3_value`, `$R9/cbr1/fin_cache_t3` + `$R9/mfr1/fin_cache_t3`), Stage 7's deterministic full-parameter `L_full` sweep (`lsearch.py`), `fin_fd` on `trace` CPUs, `configs/q_table_fcr1.json`, `fcr1x` pure-crossing reward.
- **Stored training pools & rollout archives:** `pool_pkb1` (`10,758` prefixes: 88 T4 boards, 146 T3 frames, 9 T1pub circuits), `pool_t2pub` (`1,658` prefixes across 50 T2pub train airfoils), stored train rollouts `$R9/{pkb1,exr1,fcr1,cbr1,mfr1}/rollouts_gpg` (Stream 2 bottleneck states + paired $y^-$ + Stream 3 self-breakthroughs), and `cbr1_prep/seed_t3_archive.py`.
- **Trainer & loss infrastructure (`impl_mfr1` + `pref1`):** FSDP2 + vLLM Ray engine, `losses.dopt_gpg_luffy` shaping formula ($\gamma = 0.1$), `low_var_kl` reference pass (`KL = 0.05`), `impl_mfr1`'s single-turn `T2pub|anchor` zero-simulator vLLM dispatch (generalized to `16 × 4` families), `pref1`'s stored DPO $\beta$, and **100% of `impl_mfr1` unchanged for Stage 13 (`mfr2`)**.
- **Held-out evaluation stage:** `98q`/`98s`/`98u` 4-family evaluation form + `t4d1_score.py` + `score_c2.py` reused verbatim as `98w_evalcbd1_9b`.

### New Code
1. **Finisher-Oracle Beam Search & DAgger Collector (`cbd1_prep/beam_collect.py`):** Drives `base Qwen3.8-27B` (1 replica on `drc` GPU 4, 4 BF16 replicas on Orchard 4×H100) for Stream 1 (`W = 3`, $H_f$-stage forward-pruning beam search with basin-convergence early stop) and Stream 2 (`W = 3`, $H_f$-call DAgger windows on the exact one-start-per-cell/board selection from stored $M_{\text{RL}}$ zero-contrast/failed states), invoking existing `fin_t4d1` / `fin_t3f m_cont` / `L_full` / `fcr1x` caches.
2. **Five-Gate Filter & Bayesian Self-Rationalization Pipeline (`cbd1_prep/build_cbd_dataset.py`):** Runs Gate 2 basin-advantage check vs $M_{\text{RL}}$, Gate 3 DAG-ancestor causal turn extractor ($\mathcal{A}(\tau^+) = \operatorname{Ancestors}(d^*) \cup \operatorname{Ancestors}(d_{\text{feas}})$ dropping dead ends and in-basin polishing), Gate 4 $M_{\text{RL}}$ offline self-rationalization ($m = 4$, forecast-stripped digest, $\Delta_{\text{lift}} > 0$ + greedy `PARENT`/verb-set match + $\arg\max J_{M_{\text{RL}}}$ on unmodified $x_t$), and Gate 5 state-matched $y^-$ pairing + mastery drop, writing one unified JSONL dataset of `(x_t, y_t^+, y_t^-)` pairs.
3. **CBD Supervised Loss & Anchor Loop (`impl_cbd1/losses_cbd.py`, `impl_cbd1/trainer_cbd.py`, `configs/b1_9b_cbd1.yaml`, `98v_cbd1_9b.sh`, `98w_evalcbd1_9b.sh`):** Adds the 50/50 span-balanced weight mask (`</think>` boundary, total effective mass `2|a_i^+|`), computes $\mathcal{L}_{\text{CBD}}$ over `64` contrastive pairs per step alongside `impl_mfr1`'s single-turn on-policy vLLM anchor (`64` rows = `16 × 4` families, `low_var_kl`, $\beta_{\text{KL}} = 0.05$, live `.15` think-budget monitor), and runs 1 epoch at `lr = 1e-5` cosine decay.

### New Data (Strictly `split == "train"`, `$0.00` Paid API)
- **Stream 1 & Stream 2 `base 27B` training rollouts** on `T4` (88 boards), `T3` (50 archive frames + 1-per-cell `(pid, σ)` zero-contrast states), and `T1pub` (9 circuits × 3 roots + 1-per-cell `vs|pid|names` / `(pid, M)` states), started on free `drc` GPU 4 during Stage 11 and completed on Orchard 4×H100 (4 BF16 replicas).
- **Verified contrastive dataset `$R9/cbd1_prep/cbd1_pairs.jsonl`** (Streams 1 + 2 + 3 passing Gates 1–5, zero duplicated rows).

### Recorded Limits (For the Coordinator's Quality Gate)
- **Multiple coordinated upgrades land in one supervised stage** (Finisher-Oracle Beam Search + DAgger, DAG-ancestor filtering, Bayesian $M_{\text{RL}}$-native self-rationalization, 50/50 span-balanced `DPO` + `LUFFY`, all-4-family on-policy reverse-KL anchor); under the standing one-run, one-reading rule, separate contributions are not measured within `cbd1`.
- **Gate-4 self-rationalization yield** on out-of-support `base 27B` moves and exact Stream 1–2 wall time across `drc` + Orchard 4×H100 are not measured until collection runs.
- **On `T3` raw `S_40`:** single-shot `base 27B` scores `.647` raw vs `.950` finished (`785.9 kg`); `cbd1` injects deeper `(1,1,1)` basins into 9B's support, while converting them into early-arrival raw `S_40` gains on `T3` rests jointly on `cbd1` and follow-up RL stage `mfr2`.
- **On `T2pub`:** retention of `fcr1g17`'s `+.058` lead relies on `16` on-policy reverse-KL anchor rows per step (`KL = 0.05`, zero `base 27B` `T2pub` pairs) and is verified directly at `98w_evalcbd1_9b`.

---

## 7. Paid API Cost (USD, from Stored Per-Episode Costs)

- **Paid API spend of `cbd1` + `mfr2`:** **`$0.00 USD`** (zero OpenRouter / external API calls; the remaining `$6.64` under the `$15.00` ceiling after the `$8.36` teacher reference spend stays untouched; no paid-collection approval needed).
- **Quantitative basis from stored per-episode costs and `BASELINES_C2.md`:**
  - Stored `DeepSeek-V4.1-Flash` per-episode costs are **`$0.0820 / episode`** overall (`$8.36 / 102` held-out episodes in `BASELINES_C2.md`) and **`$0.104–$0.107 / episode`** on `T1pub`/`T2pub` (`DONE_GEMINI.md` / `FACTS` §2).
  - Running Stream 1's `165` base problem-roots (`88` T4 + `50` T3 + `27` T1pub) through the paid teacher (even as 1-shot episodes, without width-3 beam search) would cost **`$13.53–$17.66 USD`** (exceeding the `$6.64` remaining ceiling on its own), yet `BASELINES_C2.md` proves free local `base Qwen3.8-27B` **equals or beats** the paid teacher on every family `cbd1` targets:
    - **`T4`:** `base 27B` `q_40` `.868 -> .876` (`30/30` feas) vs paid teacher `.868 -> .875` (`30/30` feas);
    - **`T1pub`:** `base 27B` `11/12` feas (`S_40 .471`) vs paid teacher `9/12` feas;
    - **`T3`:** `base 27B` finished median mass `785.9 kg` (`.983` `q_fin` on feasible episodes) vs paid teacher `803.5 kg`.
  - The sole family where the paid teacher exceeds `base 27B` is **`T2pub`** (`q_40 .878 -> .947` vs `base 27B` raw `S_40 .671`), where `fcr1g17` already clears Criterion 1 (`+.058`, `> 2 SE`) and `cs3`'s finished `q_40` (`.938 (.012)`) already sits within `< 1 SE` of the teacher's `.947 (.012)`. Even collecting `50` paid `T2pub` training episodes (`50 × $0.0820–$0.107 = $4.10–$5.35 USD`) could not yield a `> 1 SE` Criterion-2 move on `T2pub`, so `$0.00` API spend with `T2pub` reverse-KL anchoring is strictly dominant.

---

## Coordinator gate (12-21)

Status: accepted as the supervised stage that follows if stage 11 (mfr1) shows no effect on its own target. The method
is settled only after mfr1's held-out reading and, if that reading is null, its cause readout (diagnose-before-next-stage
rule); that readout may amend this design. Only Stream 1 collection starts now (below).

Checked against the records:
- BASELINES_C2.md numbers quoted in §§1-2, 7 match the table (27B raw T4 .782, T1pub .471 11/12; T3 finished .950,
  785.9 kg; teacher T1pub 9/12, T2pub .947). pkb1g18 T4 finished q_40 .773 is in EVIDENCE4.md line 16.
- arXiv ids cited (1705.08439 ExIt, 1011.0686 DAgger, 2203.14465 STaR, 2305.18290 DPO, 2404.19733 IRPO, 2504.14945
  LUFFY, 2306.13649 GKD, 2509.04259, 2504.13837) are the papers named.

Amendments (binding on the build):
1. `pool_t2pub` is not a file. The T2pub anchor prompts are the 3,448 T2pub entries of pool_exr1, as installed in mfr1.
2. Gate 4 selection: the model being tuned does not judge its own data (owner rule). Strike the Delta_lift and
   argmax J selection under M_RL. M_RL still writes the candidate rationales (STaR rationalisation, action given at
   generation, hint-free prompt at training), but a candidate is kept by deterministic checks only: length cap
   min(6,400, L_q75(M_RL, f)); no numeric forecast of solver outputs; no hint or target text copied; names the verb and
   the element/parameter of a_t^+. The first passing candidate in sampling order is kept; none passing drops the turn.
3. The 27B think length (~6.5-7k tokens per decision) is a projection in DONE_GEMINI.md, not a measurement. The builder
   reads the actual length from the 27B episode files before Gate 4's cap is applied.
4. The start checkpoint rule in §3.1 stands; it is read from 98u's tables.

Starts now (drc GPU 4 is idle, no API money): Stream 1 only, base 27B with W = 3 finisher-oracle beam search on the
training splits named in §3.2 (T4 88 boards, T3 50 archive frames, T1pub 9 circuits x 3 roots), written as raw
trajectories with their oracle values. Streams 2-3, Gates 2-5, the CBD trainer and mfr2 are built only after mfr1's
reading.
