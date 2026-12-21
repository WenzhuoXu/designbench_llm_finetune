# Stage 11 Method: `mfr1` — Magnitude-Preserving Frontier-Ratchet, Budget-Closed & KL-Anchored RL

**Scope:** method and data only.

---

## 1. Agreement with Each Owner Goal Sentence

1. **12-10 ("the model reaches a feasible point in the global optimum's convex cone (the right basin/region), then hands off to a local numerical finisher; terminal tuning is the finisher's job, not the LLM's"):**
   - Every after-feasibility credit (`T3|improve`, `T4|improve`) remains mediated strictly by a converged, training-only **continuous basin operator** (`fin_t3f` unrounded `m_cont` radii-only on T3, `fin_t4d1` `hw` on T4) with **zero in-class terminal tuning**:
     - On `T3|improve`, `mfr1` preserves Stage 10's verified equal-footing continuous valuation (`B(C) = -min(raw_min(C), m_cont(C)) / s_P` on both $C_0$ and $C_{\text{new}}$, which eliminated Stage 9's `-1.27` rounding losses down to `23` sessions at `-.002`, `CBR1_CAUSE.md` §1.1), while **fixing the three defects that kept training trapped on tiny `.015` swaps instead of region-closing leaps**: (i) removing `p95 - p5` + `±S_ref` saturation so a `.27` topology/material leap receives **`18×` the advantage** of a `.015` tweak instead of `1×`; (ii) removing the premature `raw < raw(d_0)` early stop on gate-open windows so structural moves can compound across `H = 4` turns (e.g., material + member removal + joint offset) with causal turn weighting; and (iii) driving the 7-regime Go-Explore archive directly from freshly discovered multi-axis frontier cells rather than stale starts.
     - On `T1pub`, `mfr1` keeps `T1pub|improve = 0` (`fin_fd` costs `1,465–1,893` ngspice calls; three prior unconverged-operator stages read `+.006, -.010, -.023`) and preserves Stage 10's working `T1pub|repair` recipe (`K = 1` RLOO, `j = 0`, `H = 6`, pure `w(c_feas)·q_join` crossing, Paprika-UCB `vs|pid|names` archive, hard-start `E_c` replay — which cut `Fan_SMC s0` first-feasible call `37 -> 8` and `Peng_ACBC` `25 -> 14` & `32 -> 14`, raising `T1pub (a)` by `+.038` in just 7 updates before the think-budget stop!).
     - On `T2pub`, `mfr1` does **not** pay terminal drag tuning (`A = 0` identically; `0` XFOIL calls; `0` `fin_t2cd` noise) — instead it protects `merged_fcr1g17`'s `+.058 (.027; .007)` Criterion-1 lead directly via **on-policy reverse-KL anchoring (`T2pub|anchor`)** on stored `pool_t2pub` training prompts.
   - Pass@1 hand-off preservation (`D <= 0`) remains active on `T3|improve` and `T4|improve`.

2. **12-16 ("记得平衡模型的拓扑改进以及我们现在的停止要求 同时也要鼓励大胆的新方法 因为现在循规蹈矩的付酬方式不work 你要对最终方法的质量把关"):**
   - **Why Stage 10 (`cbr1`) stopped at step 8 without moving `T3 (b)` (`+.007`, se `.011`) while losing `T2pub` (`−.055`) — three exact structural failures uncovered by `CBR1_CAUSE.md`:**
     1. *Scale saturation + small-move truncation starved genuine topology leaps (`CBR1_CAUSE.md` §1):* In `T3|improve`, large region-closing gains (`G+ >= .05`) occurred in **`4.4%`** of sessions (`100% - 4.4% = 95.6% > 95%`), so **`p95 - p5` missed the entire breakthrough tail** (`S_T3 = .016–.056`, multiplier `31–47×`) and **`clip(±S_ref)` equalized every gain above `~0.02`** — giving a trivial `2%` single-bar material swap the **exact same gradient** as a `27%` topology/material breakthrough! Combined with `1/L` dilution and `T1pub|repair` taking `.39` of the update, `G+ >= .05` received only **`.21 × .15 = 3.1%`** of the total model update. Meanwhile, the premature `raw < raw(d_0)` early stop terminated 1-call `.015` swaps at `L = 1` (`w_row = 1.0`) before multi-axis compounding could happen, and the run's own archive entries — which produced **`10×` higher rate of `G+ >= .05` (`29.5%` vs `2.9%`, 1/3 of all large gains from 5% of sessions)** — waited behind 361 stale warm-seeded cells and received only **`1.6%`** of T3's weight.
     2. *Budget-end return exemption created a self-reinforcing think-budget escape hatch (`CBR1_CAUSE.md` §3):* Even though marginal `Cov(A, think_tokens) < 0` in every cell and trained budget-ended rows had small negative `A` (`mean A·w = −.059` on `T1pub|repair`, `−.031` on `T3|improve`), **excluding budget-ended trajectories from `vids` set their `A_ret = 0`**, while Stage 10's new `K = 1` RLOO (`T1pub|repair`, `T4|repair`) and `46.6×`-amplified `T3|improve` assigned **cleanly failing (`G+ = 0`) trajectories `A_ret ≈ −0.35` to `−0.70`**. Conditional on a hard state where the policy cannot readily cross/improve, **stalling to the 8,000-token ceiling was penalized `5–10×` LESS than closing `</think>` cleanly and failing** (`A_budget − A_clean_fail > +0.30`), while `u_bad = −0.1` sat `7×` below `S_ref ≈ 0.70` and multi-turn `T3|improve` trajectories dropped from `vids` jumped `34 -> 55` of `192` per update! That shared-policy shift toward suppressing `</think>` propagated across every turn (`j >= 1` on `T1pub|repair`, `T4|repair .077 -> .250`, `T2pub +220` tokens) and terminated the run at step 8.
     3. *Unanchored `T2pub` drifted under `0`-prompt KL (`CBR1_CAUSE.md` §2):* With `0` `T2pub` starts in Stage 10, `KL = 0.05` was evaluated **exclusively on `T3`/`T1pub`/`T4` prompts**, imposing **zero** functional penalty on $\text{KL}(\pi_\theta(\cdot | x_{\text{T2pub}}) \,\|\, \pi_{\text{fcr1g17}}(\cdot | x_{\text{T2pub}}))$. Shared-weight drift toward longer thinking and global structural moves shifted `T2pub` away from `MOVE_CP` (`509 -> 443`) into `SET_CAMBER`/`SET_WEIGHT` (`244 -> 273`, `50 -> 79`), raising divergences (`85 -> 98`) and erasing `fcr1g17`'s `+.058` lead by `−.055`.
   - **The bold Stage-11 replacement (`mfr1`) — four coordinated structural upgrades:**
     1. **Unclipped Batch-Wise `RMS` Advantage Standardization (`DLER §3.4`):** Replaces `S_cell = p95 - p5` + `clip(±S_ref)` with unclipped per-cell `RMS(A_ret)` normalization to `σ_ref = median_cells(σ_cell)` — eliminating `.02`-vs-`.27` saturation completely (`27%` breakthrough earns **`18×`** a `1.5%` tweak), concentrating `~75%` of positive T3 weight onto `G+ >= .05` leaps, and restoring `T3|improve`'s L2 gradient parity as lead cell.
     2. **Full-Horizon `H = 4` Compound Structural Chaining + Causal Turn Masking + `Go-Explore` Frontier-First UCB & Top-`G+` `ExGRPO` Replay on `T3|improve`:** Keeps the `L = 1` early stop when `C(root) == C_0`, removes the premature `raw < raw(d_0)` early stop when `C(root) != C_0` so structural moves compound across all 4 decisions (`REMOVE_MEMBER` + `SET_MATERIAL` + `MOVE_JOINT`), masks clean idle trailing turns `j > j_end` (`w_row = 1/(j_end + 1)` on `j <= j_end`, preserving exact zero-sum `Σ w_row = 1`), resets `n_draw = 0` on every newly created/improved 7-regime archive cell with descending `popcount(σ)` tie-break (`(1,1,1)` full multi-axis first!) under `dopt_arch_ucb`, warm-seeds from `cbr1` + prior train rollouts on CPU, and draws `E_T3|improve` replay slots descending by `G+(tau*)`.
     3. **Budget-Closed Return Groups (`ThinkPrune` / `DLER`) + `σ_ref`-Matched `DAPO` Eq. 13 Overlong Penalty:** Keeps **all** model-caused failures (think-budget ends `L_think >= 8,000`, malformed, refused) **inside `vids` with `G+ = 0, D = min(0, D_i)`** (excluding only infra/`fin_missing` errors) and scales DAPO's `[6,400, 8,000]` ramp ceiling from fixed `-0.1` to **`-1.0 * σ_ref`** (exact DAPO §3.4 Eq. 13 ratio `|-1| / σ({-1,+1}) = 1.0`), permanently closing the budget-end escape hatch so budget-ending is strictly dominated by clean failure in every group.
     4. **Zero-Simulator On-Policy Reverse-KL Domain Anchoring (`T2pub|anchor`, `GKD §2` / `RL's Razor §§4–5`):** Adds `4` `T2pub` training starts/update (`32` single-turn replies from existing `pool_t2pub`, `0` XFOIL calls, `A = 0`, `KL = 0.05` `low_var_kl` to `merged_fcr1g17`) directly into the `token-mean` update, locking in `fcr1g17`'s exact `MOVE_CP` policy and `2,354`-token think length on `T2pub` without paying terminal tuning.
   - **Stop/hand-off balance with zero new actions (`HANDOFF()` remains forbidden):** Exact `S_40` arrival weight `w(c)`, Pass@1 `D <= 0`, budget-closed `vids`, and `σ_ref`-scaled DAPO ramp.

3. **12-14 ("one training lineage, each stage with a role (RL where RL fits, SFT where SFT fits); GPUs never idle"):**
   - Continues the single lineage from **`merged_fcr1g17`** (detailed record justification vs `cbr1g7` in §3.1) as a pure KL-anchored RL stage (`KL = 0.05` to `merged_fcr1g17`; no SFT after RL), while harvesting all `4,220` Baldwinian train-split rollouts of Stage 10 (`cbr1`) on CPU into Stage 11's warm-seeded T3 frontier archive so none of Stage 10's discoveries are wasted.
   - Distinct stage role: Stage 9 (`fcr1`) established Criterion 1 decisively on `T4` (`+.081`) and `T2pub` (`+.058`); **Stage 11 (`mfr1`) locks `T2pub` and `T4` in place while driving `T3` and `T1pub` past Criterion 1 over a full flat-progress RL run**.
   - Zero offline GPU collection and $0 API cost (~1–2 min CPU warm-seed + ~110 LOC delta on `impl_cbr1`), so the four free H100s start immediately.

4. **11-25 ("real physical reasoning that generalises across problem types"):**
   - Trains one shared LoRA adapter across three active physical simulation domains (`T3` 3-D pin-jointed trusses, `T1pub` sky130 analog circuits, `T4` 2-D thermal PCB layouts) while on-policy reverse-KL anchoring preserves `T2pub` aerodynamics — rewarding genuine multi-axis structural/material/geometry leaps on trusses and fast, concise physical spec closure (`SET_CC`/`SET_BIAS`) on circuits. Zero solver forecasting, zero element hints, zero witnesses, and zero prompt/harness action changes.

5. **12-18 ("如果不满足结果标准就想办法继续训 如果满足了就进入result collection和ablation 这是接下来的长程任务目标。") + Completion Criteria 1–3:**
   - Criterion 1 (RL beyond `cs3` on all 4 held-out families by `> SE_prob` and `> SE_seed`): `merged_fcr1g17` holds decisively on `T4` (`+.081 (.023; .031)`) and `T2pub` (`+.058 (.027; .007)`), leaving only `T3` (`+.024 (.032; .014)`) and `T1pub` (`+.006 (.067; .074)`). Stage 11 pins `T2pub` and `T4`, amplifies large region-closing `T3` leaps by `~8–10×` in update share, and gives Stage 10's working `T1pub|repair` recipe a full `18+`-update budget-clean run — directly targeting 4-of-4 Criterion-1 completion to unlock Criteria 2–3 evaluation and result collection.
   - Criterion 2 (end-to-end after hand-off) & Criterion 3 (transfer to unseen EngiBench `Beams2D` + `HeatConduction2D`): held-out problems and EngiBench tasks remain strictly untouched; training `T3` on unrounded `m_cont` and curbing think-budget bloat directly benefits both hand-off basin quality and unseen-domain inference efficiency.

---

## 2. Finding-by-Finding Response to All Three Sections of `CBR1_CAUSE.md`

### 2.1 Section 1 of `CBR1_CAUSE.md` (`T3 (b)`: revaluation took effect, paid crossings are small moves)

| Finding in `CBR1_CAUSE.md` §1 | How Stage 11 (`mfr1`) addresses it (or why it does not need to) |
|---|---|
| **1.1 What the revaluation fixed:** `D < 0` fell from `287` at `−1.27` to `23` at `−.002`; `G+ > 0` in `289 / 1,622` (`17.8%`); gate opened in `44%`. | **Preserved verbatim.** Keeps `pkval.cbr1_t3_value` symmetric `m_cont` valuation (`B(C) = -min(raw_min(C), m_cont(C)) / s_P`, `2e-4` tolerance, `C(root) != C_0` gate) untouched. |
| **1.2 What is paid is small & member-set changes are rare:** median `G+ .015` (`123/289 < .01`; only `71/1,622 = 4.4%` at `>= .05`; max `.27`); no trend across batches; `46%` zero-contrast groups; member-set changes only `9%` (`52`) of paid moves and combinations only `20` vs `303` material / `227` offset; `63%` stop at `L = 1`, `L = 2–3` paid, `466` ran to `L = 4`. | **Addressed directly on four fronts:** (i) Unclipped `RMS` scaling gives a `.27` breakthrough **`18×`** the advantage of a `.015` swap and **`54×`** of a `.005` swap (shifting `~75%` of positive T3 weight onto `G+ >= .05` instead of `34%`); (ii) Removing the premature `raw < raw(d_0)` early stop on gate-open windows (`C(root) != C_0`) runs all `H = 4` decisions so a `j = 0` swap can chain `REMOVE_MEMBER` + `MOVE_JOINT` + stabilization into a compound `.10–.27` gain, while causal turn masking (`j <= j_end`) eliminates smearing onto idle trailing turns; (iii) Frontier archive `n_draw = 0` tie-breaking by descending `popcount(σ)` prioritizes multi-axis `(1,1,1)` / `(1,1,0)` / `(1,0,1)` member-set regimes ahead of single-axis `(0,1,0)` material swaps; (iv) `E_T3|improve` draws replay starts descending by `G+(tau*)`, drilling the largest discovered leaps first instead of `.003–.015` swaps. |
| **1.3 Archive starts contribution:** fixed pool (`69%` weight) gave `2.9%` `G+ >= .05` (`mean .0046`), seeded archive (`29%`) gave `3.6%` (`mean .0054`), while **the run's own archive (`1.6%` weight) gave `29.5%` `G+ >= .05` (`23/71` large gains from `5%` of sessions, `mean .026`, raw end `.972` of start)**, drawn only at steps 3, 7, 8. | **Addressed directly.** (i) Step-0 CPU warm-seed scans `$R9/cbr1/rollouts_gpg` alongside `pkb1`/`exr1`/`fcr1` so `cbr1`'s 431 archive cells and 23 large-gain breakthroughs start active at step 0; (ii) Replaces uniform regime sampling with `pool.py`'s `dopt_arch_ucb` + **`n_draw = 0` reset whenever any cell is created or strictly improved** (and descending `popcount(σ)` tie-break), putting every newly discovered online frontier cell straight to the front of the very next update instead of waiting behind 361 stale seeded cells. |
| **1.4 `adv_scale` saturation & T3 weight share:** `S_T3 = p95 - p5` collapsed to `.016–.056` (`95% < 95.6%`, missing the entire `4.4%` `>= .05` tail!), multiplying by `31–47×` and **clipping everything above `.02` to `+S_ref`**, equalizing a `2%` and `27%` gain; `T3|improve` took only `.21` of update weight (`mean |A|·w = .045` vs `.13–.19`; `T1pub|repair .39`), leaving `G+ >= .05` with only `.15 × .21 = 3.1%` of the total update. | **Addressed directly.** Replaces `p95 - p5` + `clip(±S_ref)` with **unclipped batch-wise `RMS(A_ret)` standardization** to `σ_ref = median_cells(σ_cell)` (`DLER §3.4`, `GRPO §4.1.1`). Eliminates `.02`-vs-`.27` saturation completely, eliminates the `46.6×` noise multiplier (`σ_ref / σ_T3 ≈ 10×`), preserves exact linearity and zero-sum without post-clip distortion, and equalizes per-start L2 gradient energy across cells (lifting `T3|improve` from `.21` to `~0.38–0.42` of the update and `G+ >= .05` from `3.1%` to `~25–30%` of the total update). |
| **1.5 Held-out T3:** class moves rose `+1.43`, incumbent class changes `+.73` (`28/30` vs `20/30` episodes, `1` vs `5` stuck in `d_0`), yet end mass stayed `1.559` vs `1.562` and `20/30` episodes never changed the member set; held-out `m_cont` not measured. | **Addressed via 1.2–1.4 + full `18+`-update run.** Held-out crossing already started moving in just 7 updates; removing saturation, unleashing multi-axis compound chaining + frontier-first `(1,1,1)` starts, and running the full `18+` updates directly converts higher crossing rate into genuine member-set + material + offset mass reduction. Held-out `m_cont` is not needed during training (held-out problems are never touched; Criterion 2 measures `q_fin` separately). |
| **1.6 Second signal loss (budget-ended trajectories dropped from return term):** removed `T3|improve` trajectories rose `34 -> 55` of `192` per update (`18% -> 29%`). | **Addressed directly.** Budget-ended trajectories are **never removed from `vids`** — they remain inside `vids` with `G+ = 0, D = min(0, D_i)` (`ThinkPrune` / `DLER`) plus `-1.0 * σ_ref` DAPO penalty on the budget-ended turn(s), stopping the `34 -> 55` trajectory loss and closing the escape hatch. |

### 2.2 Section 2 of `CBR1_CAUSE.md` (`T2pub −.055` with no `T2pub` draws)

| Finding in `CBR1_CAUSE.md` §2 | How Stage 11 (`mfr1`) addresses it (or why it does not need to) |
|---|---|
| **Gap timing & part (`(a) = −.001`, sits in `(b)`):** paired `Δq` opens between calls 5 and 10 (`−.071` at call 10, `−.072` at call 20, `−.047` at call 40). | **Addressed directly by start checkpoint + `T2pub|anchor`.** Starting from `merged_fcr1g17` restores `fcr1g17`'s `.752` (`+.058` over `cs3`) `T2pub` policy immediately; `T2pub|anchor` samples across `pool_t2pub`'s full `calls 0..39` prefixes (covering the exact call-5..40 regime) to hold `fcr1g17`'s trajectory distribution in place. |
| **Unchanged behaviour:** stop timing (40 calls), `MOVE_CP |step|` median `.002`, bundle size `1.31` vs `1.26`, improving calls `19.9` vs `19.3`. | **Does not need intervention** — already healthy on `merged_fcr1g17` and preserved by `T2pub|anchor`. |
| **Changed behaviour & shared-weight carryover with `0` `T2pub` draws:** thinking `+220` tokens/call (`2,354 -> 2,574`), budget ends `6 -> 27`, divergences `85 -> 98`, verb mix shifted from single `MOVE_CP` (`509 -> 443`) to global `SET_CAMBER` (`244 -> 273`) / `SET_WEIGHT` (`50 -> 79`), smaller gain per improvement; `KL = 0.05` never evaluated on `T2pub` prompts. | **Addressed directly by BOTH mechanisms:** (i) **`T2pub|anchor`** (`4` starts × `8` single-turn replies = `32` rows/update from existing `pool_t2pub`, `0` XFOIL calls, `A = 0`, `KL = 0.05` `low_var_kl` to `merged_fcr1g17`, `GKD §2` / `RL's Razor §§4–5`) explicitly enforces $\text{KL}(\pi_\theta(\cdot | x_{\text{T2pub}}) \,\|\, \pi_{\text{fcr1g17}}(\cdot | x_{\text{T2pub}}))$ directly on `T2pub` prompts (~`9%` of batch KL weight with zero opposing PG gradient!), locking in `fcr1g17`'s `MOVE_CP` mix, low divergence rate, and `2,354`-token think length without terminal-tuning reward; (ii) Closing the think-budget escape hatch (§2.3) eliminates the shared-weight upward drift in thinking length across all families. |

### 2.3 Section 3 of `CBR1_CAUSE.md` (The think-budget rise)

| Finding in `CBR1_CAUSE.md` §3 | How Stage 11 (`mfr1`) addresses it (or why it does not need to) |
|---|---|
| **Training think-budget explosion (`.094 -> .161` in 8 batches) across `T1pub|repair` (`.116 -> .184`, `939` rows), `T3|improve` (`.093 -> .175`, `3,513 -> 4,536` tok), and `T4|repair` (`.077 -> .250`, `3,909 -> 5,350` tok); flat on `T4|improve` and `T3|repair`; rose at all turns (incl. untrained `j >= 1` on `T1pub|repair`) and on both fixed (`.096 -> .159`) and archive (`.080 -> .153`) starts — a shared policy change.** | **Addressed directly by starting from `merged_fcr1g17` + closing the budget-end escape hatch + scaling DAPO penalty to `σ_ref`.** Starting from `merged_fcr1g17` resets held-out think-budget rates from `.141 / .121 / .115 / .022` back to `.054 / .074 / .084 / .005`. Every model-caused failure (budget-end, malformed, refused) now remains inside `vids` with `G+ = 0` (`ThinkPrune` / `DLER`) plus `-1.0 * σ_ref` DAPO penalty, reversing the shared-policy drift that suppressed `</think>` across trained and untrained turns alike. |
| **Negative marginal `Cov(A, think_tokens)` everywhere (`−598` to `−68`) and negative `A` on trained budget rows (`Σ A·w = −4.7 / −4.6`, mean `−.031 / −.059`); records do not identify the mechanism from marginals alone.** | **Reconciled and addressed directly.** `CBR1_CAUSE.md` §3 establishes that the naive marginal hypothesis (`A_budget > 0`) is false. Analytically, marginal `Cov(A, L) < 0` and `A_budget ≈ −.059` coexist with an upward policy shift because (i) **conditional on failing a hard state**, exempting budget-ends from `vids` (`A_ret = 0`, `A = u - b^u ≈ −.059`) penalizes stalling to `8,000` tokens **`5–10×` less** than closing `</think>` cleanly and failing (`A_ret ≈ −0.35` to `−0.70` under Stage 10's new `K = 1` RLOO on `T1pub|repair`/`T4|repair` and `46.6×` scale on `T3|improve`; worse, turns `j = 0..L-2` of a budget-ended `T3|improve` trajectory got `A_ret = 0, u - b^u >= 0`), (ii) per-depth `b^u` cancelled `u` to `0` whenever only one sibling reached depth `j >= 1` on `T3|improve`, and (iii) fixed `u_bad = −0.1` sat `7×` below `S_ref ≈ 0.70`. Keeping budget-ends inside `vids` with `G+ = 0` AND applying trajectory-level `u_i` scaled to DAPO's exact `−1.0 * σ_ref` centered over all `n` siblings guarantees **`A_budget < A_clean_fail`** in every group with zero cancellation and zero escape hatch. |
| **Removed invalid trajectories rose `34 -> 55` (`T3|improve`) and `17 -> 37` (`T1pub|repair`) per update.** | **Addressed directly.** Keeping budget-ended, malformed, and refused trajectories inside `vids` at `G+ = 0` (excluding only infra/`fin_missing` errors) recovers all `34 -> 55` and `17 -> 37` trajectories into contrast groups while punishing budget-ends strictly below clean failures, breaking the self-reinforcing removal spiral. |
| **Held-out think-budget jump (`T1pub .054 -> .141`, `T3 .074 -> .121`, `T4 .084 -> .115` with `61/144` refused, `T2pub .005 -> .022`); `Sau_CFCC` `.31` (`38/124`, calls `25+` at `.196`, `64/69` still executed an action, `0/3` feasible); `T1pub +.028` came from `Fan_SMC s0` (`37 -> 8`) and `Peng_ACBC s0/s2` (`25 -> 14`, `32 -> 14`), while `Peng_IAC s0/s1` dropped (`.742/.640` vs `.840/.822`).** | **Addressed directly.** (i) Starting from `merged_fcr1g17` removes `cbr1g7`'s `.141` cliff and `61` T4 refusals; (ii) Preserves Stage 10's working `T1pub|repair` credit (`K = 1` RLOO, `j = 0`, `H = 6`, `w(c_feas)·q_join`, UCB `vs|pid|names` archive with `n_draw = 0` on `V`-improvement, hard-start `E_c` sorted descending by `G+`) that drove `Fan_SMC s0` and `Peng_ACBC`, while closing the budget-end + refusal escape hatch so `Sau_CFCC` no longer spirals into `.31` budget turns, `Peng_IAC` no longer burns late calls (`25+`) on budget ends, and `T1pub|repair` gets a full `18+`-update run instead of stopping at step 7. |

---

## 3. Stage-11 Method: `mfr1` (Complete Specification)

### 3.1 Start Checkpoint, Adapter Reset, and Optimizer

- **Start checkpoint $M_{\text{start}}$:** **`merged_fcr1g17`** (Stage 9's stop checkpoint `fcr1g17` merged onto `merged_pkb1g18`, already built on Orchard `$R9/merged_fcr1g17` with verified `MERGE.json` / `SHA1SUMS`).
  - *Record-based choice between allowed starts `merged_fcr1g17` and `cbr1g7` (`PATH.md`, `CBR1_CAUSE.md`, `STAGE11_BRIEF_gemini.md`):* Under `PATH.md`'s start rule, both are allowed (`cbr1g7` T3 `(b)` `+.007 >= 0`, max held-out think rate `.141 <= .15`). Stored held-out records decide decisively for **`merged_fcr1g17`**:
    1. **Criterion-1 preservation (owner's 1-SE rule):** `merged_fcr1g17` holds Criterion 1 decisively on **both** `T2pub` (`+.058 (.027; .007)` vs `cs3`, `S_40 .752`) and `T4` (`+.081 (.023; .031)` vs `cs3`, `S_40 .678`), whereas `cbr1g7` regressed beyond `1 SE` on **both** (`T2pub −.055 (.025; .019)`, wiping out its Criterion-1 lead to `+.003`; `T4 −.029 (.021; .024)`).
    2. **Null own-target gain on `cbr1g7`:** `cbr1g7 − fcr1g17` did not exceed `SE_prob` on either trained target (`T3 (b) +.007 (.011; .003)`, end-mass ratio `1.559` vs `1.562`, `−.003 (.023)`; `T1pub +.028 (.043; .048)`).
    3. **Think-budget headroom:** `cbr1g7` sits pressed against the `.15` stop wall (`T1pub .141`, `T3 .121`, `T4 .115`, training batches 7–8 at `.155 / .161`), risking immediate stop-rule termination, whereas `merged_fcr1g17` starts with wide headroom (`T1pub .054`, `T3 .074`, `T4 .084`, `T2pub .005`) and clean `T2pub` verb mix (`509` single `MOVE_CP`, `2,354` think tok).
    4. **Zero waste of Stage 10's discoveries:** All `4,220` Baldwinian train-split rollouts of `cbr1` (including `cbr1`'s 431 archive cells and 23 large-gain frontier entries) are harvested on CPU into Stage 11's step-0 T3 archive (§3.2.2).
- **Adapter, reference, and run-state reset (`ProRL §2.3.1`):** Fresh LoRA (`r = 64`, `alpha = 128`) on `merged_fcr1g17`, fresh AdamW (`lr = 1e-5`, betas `[0.9, 0.95]`, strictly 1 optimizer step per update via `ppo_mini_batch_size = 256` prompts = `2,048` rows `>>` max active rows `~620`, `bypass_mode: true`), `loss_agg_mode: token-mean` (`Dr. GRPO §3`), and `KL = 0.05` (`low_var_kl`) anchored to `merged_fcr1g17`. Fresh run dir `$R9/mfr1`, fresh `adv_scale.json` (storing `RMS` scales), fresh `progress.jsonl`, empty $\mathcal{E}_c$, inheriting `impl_cbr1`'s `REF_EARLY_ALL = False`, `FSDP_WARM_ROWS = 4`, and `disable_log_stats: false`.

---

### 3.2 Training Data (`pool_pkb1` + `pool_t2pub` Reused + Frontier-First Go-Explore Archives + Top-`G+` `ExGRPO` Buffers, $0 API Cost)

All prefixes come strictly from `split == "train"` problems under the unchanged format-v2 prompt and `harness_rs1` (`think_budget = 8,000`, `k_recent = 3`; held-out problems, EngiBench tasks, and `witnesses_private` are never read).

1. **Fixed start pools (100% reused read-only on Orchard, zero offline GPU collection, $0 API cost):**
   - **`pool_pkb1` (`10,758` prefixes):** `T3` (`1,084` improve + `332` repair, 146 train frames), `T1pub` (`1,228` repair across all 9 train circuits; `T1pub|improve` not drawn), `T4` (`5,316` improve + `429` repair, 88 train boards). Fixed RL starts use `pool.py`'s existing Paprika UCB sampler and are the **only** starts scored by `progress.jsonl`.
   - **`pool_t2pub` (`1,658` fixed T2pub training prefixes already built for Stage 8 `exr1` across all 50 training airfoils, `PATH.md` Stage 8 run record):** Used exclusively by `T2pub|anchor` (stratified by distinct `pid`, least-recently-drawn `pid` first, uniform over the `pid`'s stored prefixes spanning calls `0..39`).

2. **Live `Go-Explore` Frontier-First Archives (`Ecoffet et al., arXiv:2004.12919` Phase 1; Baldwinian: operator designs never enter prefixes; enforces $\ge H_f$ calls remaining):**
   - **`T3|improve` 7-Regime Off-`d_0` Structural Ratchet *(upgraded from uniform draw to frontier-first UCB)*:**
     - Keeps `impl_cbr1`'s exact parameter-free key `(pid, σ, kind)` where $\sigma(d) = (\mathbf{1}[\text{installed} \ne \text{installed}_0],\, \mathbf{1}[\text{mat}_{\text{common}} \ne \text{mat}_{0,\text{common}}],\, \mathbf{1}[\text{offset} \ne \text{offset}_0]) \in \{0,1\}^3 \setminus \{(0,0,0)\}$ (`PATH_STAGE10_CBR1.md` dev. 2), harvesting every in-window decision state with $\ge 4$ calls left and an incumbent: `feas` slot = lowest valid `m_cont` (raw-feasible), `post` slot = lowest `V` (raw-infeasible, no failure, class changed from parent).
     - **CPU warm-seed at step 0 (~1–2 min on CPU, $0 API cost, 0 GPU runs):** Run `mfr1_prep/seed_t3_archive.py` scanning all four stored `split == "train"` Baldwinian actor rollout sets (`$R9/{pkb1,exr1,fcr1,cbr1}/rollouts_gpg/step*/*.jsonl`, only `b1_learner` decision states, $\ge 4$ calls remaining), starting from `$R9/cbr1/fin_cache_t3` so Stage 10's 431 archive cells and 23 large-gain frontier entries seed step 0 immediately.
     - **Frontier-First UCB Cell Selection (`dopt_arch_ucb`, replacing uniform regime draw):** Track empirical draw count `n_draw` and positive-return rate per `(pid, σ, kind)` cell. **Whenever a cell is newly created OR strictly improved during the run (new lower `m_cont` on `feas`, or new lower `V` on `post`), reset `n_draw = 0`.** At each update, draw `T3|improve`'s archive slots within each draw key (`#feas` / `#post`) across distinct `pid`s:
       1. Prioritize unvisited cells (`n_draw == 0`) **first** — ensuring every fresh frontier state discovered by the run itself (the population that produced `29.5%` `G+ >= .05` in Stage 10!) is drawn immediately on the very next update rather than waiting behind stale warm-seeded cells.
       2. Among tied `n_draw == 0` cells (both at step 0 and when multiple fresh frontiers exist), break ties by **descending `popcount(σ)` (`3 -> 2 -> 1`)** (prioritizing `(1,1,1)` full topology+material+offset frontiers ahead of single-axis `(0,1,0)` material swaps; least-recently-drawn `pid` within the same `popcount`).
       3. Once all cells have `n_draw >= 1`, select by `pool.py`'s existing Paprika UCB edge-of-competence score (least-recently-drawn `pid` / highest UCB regime).
   - **`T1pub|repair` Frontier-First UCB Violated-Spec-Set Archive *(upgraded from `impl_cbr1`)*:**
     - Retains `impl_cbr1`'s `vs|pid|names` key (`>= 6` calls left, lowest `V` kept per cell) and `dopt_arch_ucb` selection, adding the same **`n_draw = 0` reset whenever a cell is strictly improved (lower `V`)** so newly uncovered low-violation `Ts`/`vos_abs`/`PM_max` launchpads are drawn immediately.
   - **`T3|repair`, `T4|improve`, `T4|repair`:** Unchanged `impl_cbr1` live learner pools.

3. **Online Self-Experience Breakthrough Buffers $\mathcal{E}_c$ (`ExGRPO §3` + `LUFFY §3.2`, starts empty on update 1, $0 API cost):**
   - Maintained on `T3|improve` (stores causal turns `j = 0..j_end` of $\tau^*$ with `w_row = 1/(j_end + 1)`) and `T1pub|repair` (stores `j = 0` anchor turn $\tau^*_0$ with `w_row = 1.0`).
   - **Admission & retirement (unchanged exact `impl_cbr1` median rules):**
     - `T3|improve`: admit/update `(s_0, \tau^*)` iff `G+(tau*) > 0`, `D(tau*) == 0`, no budget/parse failure on $\tau^*$, and `G+(tau*) > median(G+)`; retire when `median(G+) >= G+(tau*)`.
     - `T1pub|repair`: admit/update `(s_0, \tau^*_0)` iff `G+(tau*) > 0`, no budget/parse failure, and `median(G+) == 0` (`< n_valid / 2` crossed); retire when `>= n_valid / 2` fresh siblings cross or `median(G+) >= G+(tau*)`.
   - **Upgraded draw priority (replacing uniform least-recently-replayed, zero thresholds by eye):** Draw replay slots across distinct `pid`s **sorted descending by `G+(tau*)`** (tie-breaking within `1e-4` by lowest mean token entropy, `ExGRPO §3`). On `T3|improve`, this automatically drills the largest discovered `.08–.27` structural breakthroughs ahead of `.003–.015` tweaks until mastered and retired; on `T1pub|repair`, it prioritizes fast, high-`q_join` crossings on hard (`< 50%`) starts.

---

### 3.3 Rollout Topology, Basin Operators, Reward, and Credit Assignment

#### A. Rollout Structure by Cell (Flat Independent `N = 8` Groups — Full `H = 4` Compounding on `T3|improve`, Pure KL Anchor on `T2pub`)

| Cell | Rollout geometry & early stop | Horizon $H_f$ (record basis) | Trained turns | Row weight $w_{\text{row}}$ on `(PG + KL)` | Raw rows / start |
|---|---|---|---|---|---|
| **`T3\|improve`** | Flat `8` independent siblings; stop at `L_i = 1` **only** if `j = 0` makes no node or `C(root_i) == C_0`; **if `C(root_i) != C_0`, run full `H = 4` decisions** (up to episode cap `40`; **no premature `raw < raw(d_0)` early stop**) | $H = 4$ (recorded 4-call recovery horizon, `T4D1_ITEMS:23-26`, `PATH_STAGE10_CBR1.md`) | Causal turns `j = 0..j_end` (all executed turns `0..L_i-1` on failed/budget-ended trajectories; `j_end = max(j_last_G, j_drop, max{j : u < 0})` when `G+ > 0` or `D < 0`) | **`1 / (j_end + 1)`** on `j <= j_end`, **`0`** on clean idle `j > j_end` (`Σ_j w_row = 1.0` identically!) | `~18` (`8–32`) |
| **`T1pub\|repair`** | Flat `8` independent siblings; stop at first raw-feasible design | $H = 6$ (established `lab27`/Stage-7/9/10 horizon; `FCR1_CAUSE.md` §4) | **`j = 0` only** (`GiGPO §4.2`; `H = 6` Monte Carlo $Q$-rollout) | **`1.0`** | `8` |
| **`T3\|repair`** | Flat `8` independent siblings; stop at first feasibility | $k = 2$ (`PAGE_t4d1:41`) | `j = 0` only | `1.0` | `8` |
| **`T4\|improve`** | Flat `8` independent siblings (unchanged `impl_cbr1`) | $k = 3$ (`STAGE6_GEMINI.md` §2.2B) | `j = 0` only | `1.0` | `8` |
| **`T4\|repair`** | Flat `8` independent siblings (unchanged `impl_cbr1`) | $k = 2$ (`STAGE6_GEMINI.md` §2.2B) | `j = 0` only | `1.0` | `8` |
| **`T2pub\|anchor`** | Flat `8` single-turn replies on `pool_t2pub` (`0` XFOIL calls, `0` operator calls) | `1` reply (no env step) | `j = 0` only (`kl_anchor = True`, **`A = 0`**, pure `KL = 0.05`) | **`1.0`** (`KL` only) | `8` |

Every RL trajectory across all five RL cells carries exact equal trajectory mass ($\sum_j w_{\text{row}}(i, j) = 1.0$), exact zero-sum balance, and exact `|A_ret| / beta_kl` invariance.

#### B. Training-Only Basin Operators (Reused Verbatim from `impl_cbr1`)

- **`T3|improve` (`pkval.cbr1_t3_value`, unchanged):** Both $C_0$ (from $d_0$) and every new class $C_{\text{new}}$ are valued symmetrically on unrounded continuous `fin_t3f` (`radii-only`) end-point mass `m_cont` (`end` present, finite, no error, no `end_failure`): $B(C) = -\min(\text{raw}_{\min}(C),\, m_{\text{cont}}(C)) / s_P$, criticality step `2e-4`. Starts whose $d_0$ lacks valid `m_cont` are refused at open; lineage designs lacking valid `m_cont` are counted as `fin_missing` (never valued by raw). Cache `fin_cache_t3` starts from `$R9/cbr1/fin_cache_t3`.
- **`T4|improve` (`fin_t4d1.finish` `hw` mode, unchanged):** Cached by `(pid, class_key)`, utility $-\ln(\max(0, F) + o_{\text{board}})$ with A9 residual.
- **`T1pub|repair`, `T3|repair`, `T4|repair`, `T2pub|anchor`:** **Zero finishing operator calls** (`T2pub|anchor`: **zero simulator calls**).

#### C. Clean Returns $(G^+, D)$ (Zero Constants Set by Eye)

With `dopt/score.py`'s exact `S_40` arrival weight $w(c) = 0.3 + 0.7(41 - c)/40$:

1. **`T3|improve` (unchanged `cbr1_t3_value`, now compounding over full `H = 4` on gate-open windows):**
   - If `j = 0` creates no node or $C(\text{root}_i) = C_0$: stop at $L_i = 1$, $G^+_i = 0, D_i = 0$.
   - Otherwise run full $H = 4$ decisions (to $c_{\text{end}} \le \min(40, c_0 + 4)$). Walking calls $c \in \{c_0 + 1, \dots, c_{\text{end}}\}$ with $B^*_{c_0} = B_0$, each distinct new class $C \ne C_0$ reached by at least one raw-feasible descendant $n_c \in \mathcal{L}_i$ carries its single window-wide continuous utility $B(C)$ at its first raw-feasible call $c_{\text{first}}(C)$; whenever $B(C) > B^*_{c-1} + 2\times 10^{-4}$, update $B^*_c = B(C)$ and credit:
     $$G^+_i = \mathbf{1}[C(\text{root}_i) \ne C_0]\sum_{c = c_0 + 1}^{c_{\text{end}}} \mathbf{1}\bigl[n_c \in \mathcal{L}_i,\ C(n_c) \ne C_0,\ c = c_{\text{first}}(C(n_c))\bigr]\, w(c)\,\max\!\bigl(0,\ B^*_c - B^*_{c-1}\bigr).$$
     If the final raw-feasible incumbent $d_{\text{inc}, c_{\text{end}}} \in \mathcal{L}_i$ lies in $C_{\text{end}} \ne C_0$ with $B(C_{\text{end}}) < B_0 - 2\times 10^{-4}$, then $D_i = -w(c_{\text{drop}})(B_0 - B(C_{\text{end}})) < 0$; else $D_i = 0$.
   - **Zero-return model-failure rule (`ThinkPrune` / `DLER`):** If **any** executed turn in $\tau_i$ hits the think budget (`L_think >= 8,000`), is malformed, or is refused, override **$G^+_i \leftarrow 0$** while retaining $D_i \leftarrow \min(0, D_i)$ (never crediting a budget-ended/invalid trajectory, and never letting it escape a genuine `D < 0` regression).
2. **`T1pub|repair` and `T3|repair` (`fcr1x` pure verifiable crossing, unchanged):**
   - Early stop at first raw-feasible design within $H_f$ (`6` on `T1pub|repair`, `2` on `T3|repair`): $G^+(\tau_i) = w(c_{\text{feas}, i})\, q_{\text{join}}(F(d_{\text{feas}, i}))$ (from `configs/q_table_fcr1.json`, `q_join ∈ [0.5, 1.0]`) if feasible and free of budget-end (`L_think >= 8,000`), parse, or refusal failures across the rollout turns up to crossing, **`0`** otherwise; $D(\tau_i) = 0$.
3. **`T4|improve` and `T4|repair`:** Unchanged `impl_cbr1` returns, with the same zero-return model-failure override ($G^+_i \leftarrow 0, D_i \leftarrow \min(0, D_i)$ on any budget/parse/refusal failure in the window).
4. **`T2pub|anchor`:** No reward (`A = 0` identically; pure on-policy `low_var_kl` to `merged_fcr1g17`).

#### D. Credit Assignment: Budget-Closed `vids`, Unclipped `RMS` Standardization, `σ_ref`-Matched `DAPO` Ramp, and KL-Invariant Loss

1. **Per-cell $K_c$ (unchanged exact Fisher-peak rule $K_c = \operatorname{clip}(\operatorname{round}(1/p_c - 1), 1, \lfloor N/2 \rfloor)$ on stored records):**
   - `T1pub|repair`: $K_c = 1$ (RLOO, from stored $p = 0.44$, `FCR1_CAUSE.md` §4).
   - `T3|improve`: update-1 self-calibrated over all `vids` of fixed-pool `T3|improve` starts and frozen in `k_table_mfr1.json` across updates `1..end` (reusing `impl_cbr1`).
   - `T4|improve`: $K_c = 3$; `T3|repair`: $K_c = 1$; `T4|repair`: $K_c = 1$.

2. **Active-scheduled `ExGRPO` + `LUFFY` replay (`T3|improve` and `T1pub|repair`, replay-before-filter ordering unchanged):**
   - Drawn descending by `G+(tau*)` across distinct `pid`s (§3.2.3). If $g_{\text{on}} = \max_{i \in \text{vids}} G^+_i < G^+(\tau^*)$, inject $\tau^*$ (`0..j_end` causal turns on `T3|improve`, `j = 0` on `T1pub|repair`) as the 9th member of `vids` before advantage and DAPO filtering, trained with `LUFFY` shaping ($\gamma = 0.1$, `kl_mask = 0`): $\mathcal{L}_{\text{replay}, t}(\theta) = -\frac{\pi_\theta(a_t | s_t)}{\pi_\theta(a_t | s_t) + 0.1}\, A_{\tau^*, j}$.

3. **Budget-Closed `vids`, Unbiased `sloo`/`RLOO`, DAPO Dynamic Sampling, Unclipped Batch-Wise `RMS` Standardization, and `σ_ref`-Scaled Trajectory-Level `DAPO` Soft Overlong Term:**
   - **Budget-closed group membership (`vids`, `ThinkPrune` `arXiv:2504.01296` §3.2; `DLER` `arXiv:2510.15110` §3):** Exclude from `vids` **ONLY** infrastructure / unvalued-operator errors (`fin_missing` or simulator crash). **Keep ALL model-caused failures** (think-budget ends `L_think >= 8,000`, malformed, refused) **inside `vids` with `G+ = 0, D = min(0, D_i)`**! If $n = |\text{vids}| < 2$, $A^{\text{ret}}_i = 0$; else with $K_{\text{eff}} = \min(K_c, n - 1)$:
     $$A^{\text{ret}}_i = A^{\text{pkpo}}_{n, K_{\text{eff}}}(G^+)_i + \frac{n}{n - 1}\bigl(D_i - \bar{D}_{\text{vids}}\bigr).$$
   - **DAPO Dynamic Sampling (`arXiv:2503.14476` §3.2):** Drop RL start groups with $\max_{i \in \text{vids}} |A^{\text{ret}}_i| \le 10^{-12}$ from the training batch before adding `u - b^u` (kept in `progress.jsonl`; `T2pub|anchor` bypasses this filter with `kl_anchor = True`).
   - **Unclipped Batch-Wise `RMS` Per-Cell Standardization (`DLER` `arXiv:2510.15110` §3.4; `GRPO` `arXiv:2402.03300` §4.1.1 — kills `CBR1_CAUSE.md` §1.4 saturation with zero free constants):**
     For each of the 5 RL cells (`T2pub|anchor` excluded), maintain the EMA ($\beta = 0.2$, `min_rows = 12` active trajectories, self-seeded on update 1) of the trajectory-level (`w_row`-weighted) root-mean-square over active contrast trajectories:
     $$\sigma_{\text{cell}} = \operatorname{EMA}_{\beta = 0.2}\!\left(\sqrt{\frac{\sum_{i, j \in \text{active}} w_{\text{row}}(i, j)\,(A^{\text{ret}}_i)^2}{\sum_{i, j \in \text{active}} w_{\text{row}}(i, j)}}\right), \qquad \sigma_{\text{ref}} = \operatorname{median}_{\text{5 RL cells}}(\sigma_{\text{cell}}),$$
     $$\tilde{A}^{\text{ret}}_i = A^{\text{ret}}_i \cdot \frac{\sigma_{\text{ref}}}{\max(\sigma_{\text{cell}},\, \epsilon)} \qquad \text{(NO }\pm\text{1 saturation clip!)}.$$
     *Exact properties:* (i) Exact zero-sum $\sum_{i \in \text{vids}} \tilde{A}^{\text{ret}}_i = 0$ holds automatically with zero post-clip bias; (ii) Exact linearity preserves physical gain magnitude (a `.27` T3 breakthrough receives `18×` a `.015` tweak instead of `1×`); (iii) Equalizes per-start L2 gradient energy across all 5 RL cells (`T3|improve` rises from `.21` to `~0.35–0.40` of the update, `σ_ref / σ_T3 ≈ 10×` instead of `46.6×`, without multi-turn trajectories double-counting in `σ_cell`).
   - **`σ_ref`-Matched Trajectory-Level `DAPO` Soft Overlong & Validity Term (`arXiv:2503.14476` §3.4 Eq. 13):**
     In DAPO Eq. 13, binary outcome rewards `{-1, +1}` have standard deviation $\sigma_R = 1.0$, and `R_length ∈ [-1, 0]` spans exact amplitude **`1.0 × σ_R`** over the final `L_cache = L_max / 5 = 1,600` buffer (`[6,400, 8,000]`). Matching that exact ratio in our `σ_ref`-standardized space (replacing the obsolete hard-coded `-0.1`), define the per-turn penalty:
     $$u_{i, j} = \begin{cases} 0 & \text{valid and } L_{\text{think}, i, j} \le 6{,}400, \\[3pt] -\sigma_{\text{ref}} \cdot \dfrac{L_{\text{think}, i, j} - 6{,}400}{1{,}600} & \text{valid and } 6{,}400 < L_{\text{think}, i, j} < 8{,}000, \\[3pt] -\sigma_{\text{ref}} & \text{refused / malformed / } L_{\text{think}, i, j} \ge 8{,}000. \end{cases}$$
     Form the trajectory-level overlong/validity penalty over each trajectory's **trained** turns — $u_i = \min_{0 \le j \le j_{\text{end}}} u_{i, j}$ on multi-turn `T3|improve` (where any budget-ended turn forces `j_end = L_i - 1`, so `u_i = -\sigma_{\text{ref}}`) and $u_i = u_{i, 0}$ on 1-turn-trained cells (`T1pub|repair`, `T3|repair`, `T4|improve`, `T4|repair`, so a clean `j = 0` reply is not mis-labeled as overlong by an untrained downstream turn) — and center over **all $n$ siblings in `vids`** ($b^u = \frac{1}{n}\sum_{k \in \text{vids}} u_k$):
     $$A_{i, j} = \tilde{A}^{\text{ret}}_i + (u_i - b^u).$$
     *Exact guarantees:* (i) Exact zero-sum $\sum_{i \in \text{vids}}\sum_j w_{\text{row}}(i, j) A_{i, j} = 0$; (ii) Eliminates per-depth singleton cancellation on `T3|improve` (where `63%` stop at `L = 1`, so a lone sibling reaching `j = 2` and hitting budget previously cancelled `u - b^u = 0`!) and eliminates `1/L` dilution of the overlong penalty; (iii) In every active group, a budget-ended or refused trained trajectory carries **both** the full negative failure return advantage $\tilde{A}^{\text{ret}}_i < 0$ **and** $u_i - b^u < 0$, guaranteeing strictly `A_budget < A_clean_fail` with zero escape hatch.

4. **KL-Invariant Combined Row-Weighted Token-Mean Loss (`losses.dopt_gpg_fcr1`, reused verbatim with ZERO changes to `losses.py`):**
   $$\mathcal{L}(\theta) = \frac{\sum_{i, j, t} w_{\text{row}}(i, j)\, m_{i, j, t}\,\Bigl[\mathcal{L}^{\text{PG}}_{i, j, t}(\theta; A_{i, j}) + \beta_{\text{KL}}\,\mathbf{1}[\text{on-policy}_{i}]\,\text{KL}_{i, j, t}(\theta)\Bigr]}{\sum_{i, j, t} w_{\text{row}}(i, j)\, m_{i, j, t}}, \qquad \beta_{\text{KL}} = 0.05.$$
   On `T2pub|anchor` rows (`kl_anchor = True`, `on-policy = True`, `w_row = 1.0`, `A_{i,0} = 0`), $\mathcal{L}^{\text{PG}}(\theta; 0) = 0$ identically inside stock `losses.dopt_gpg_fcr1` and the loss reduces verbatim to on-policy reverse-KL (`low_var_kl`) toward `merged_fcr1g17` (`GKD §2`).

---

### 3.4 Draw Over Families (`64` Starts per Update, `512` Trajectories)

Every quota follows directly from an installed Stage-5/6/8/9/10 record rule or the exact sum-to-64 residual (none by eye):

| Cell | Rollout & trained turns | Starts | Fixed / Replay / Archive | $K_c$ | Stated rule on stored records |
|---|---|---:|---|---:|---|
| **`T3\|improve`** | Flat `8`, `H = 4` full on gate-open (`L = 1` if `C(root) = C_0`), causal turns `j <= j_end`, `fin_t3f` `m_cont` | **24** (lead) | `12 / 6 (top-G+) / 6 (Go-Explore UCB frontier)`; `#post 7 / #feas 17` (`share_post = .299`, `PATH.md:499`) | update-1 rule | Installed Stage-6/8/9/10 lead-improve size (`24`, `STAGE6_GEMINI.md` §2.3) |
| **`T1pub\|repair`** | Flat `8`, `H = 6` early-stop, `j = 0` only (`w_row = 1.0`), pure crossing `w · q_join` | **16** (co-lead) | `8 / 4 (hard-start top-G+) / 4 (UCB vs\|pid\|names)` | **`1`** (RLOO) | Exact residual `64 - (24 + 7 + 8 + 5 + 4) = 16` (also matches Stage-5 installed `T1pub|repair = 16`, `PATH.md:195`); `K = round(1/.44 - 1) = 1` (`FCR1_CAUSE.md` §4) |
| **`T3\|repair`** | Flat `8`, `k = 2` early-stop, `j = 0` only, pure crossing `w · q_join` | **7** | `4 / 0 / 3` (live learner) | `1` | Installed `rs1k` session match (`14 × 4 = 7 × 8`, `STAGE6_GEMINI.md` §2.3) |
| **`T4\|improve`** | Flat `8`, `k = 3`, `j = 0` only, `fin_t4d1` | **8** | `4 / 0 / 4` (live learner); `#post 4 / #sheets 2 / #bare 2` | `3` | Installed Stage-6 `#post`-floor min (`2 × ceil(12 / (8 × .463)) = 8`, `STAGE8_GEMINI.md` §2.4; held `T4 +.011` in Stage 9 `fcr1`) |
| **`T4\|repair`** | Flat `8`, `k = 2`, `j = 0` only, `rs1k` | **5** | `3 / 0 / 2` (live learner) | `1` | Installed `rs1k` session match (`11 × 4 ≈ 5 × 8`, `STAGE6_GEMINI.md` §2.3) |
| **`T2pub\|anchor`** | Flat `8`, `1` turn, `0` XFOIL calls, `A = 0`, `KL = 0.05` only | **4** | `4` fixed (`pool_t2pub`, `32` rows/update) | — | Exact Stage-6 Step-3 retention shift `0 -> 4` triggered by `d_T2 = −.055 < −se_prob(T2) = −.025` (`STAGE6_GEMINI.md` §3 Step 3) |
| **`T1pub\|improve`** | — | **0** | — | — | Three consecutive null/negative stages (`+.006, -.010, -.023`); converged `fin_fd` costs `1,465–1,893` calls |
| **Total** | `512` trajectories (`~690` raw rows, `~510–560` kept incl. `32` `T2pub\|anchor` rows) | **64** | 50/50 fixed / learner per RL cell | — | `<< 2,048` mini-batch (strictly 1 optimizer step/update) |

---

### 3.5 Stopping Rule

1. **Standing flat-progress rule (`progress_rule.py`, unchanged):** Window **`W = 6` updates** (`3,072` trajectories/window; first decision at `3W = 18` updates; stops when two consecutive window Welch $z$-scores are both $\le 1.0$).
   - Logged per-batch quantity (`mode: gpg_mix1_mfr1`): stratum-balanced mean over **all `vids` (including budget-ended / malformed / refused trajectories at `G+ = 0`) of fixed-pool RL starts ONLY** (`T3|improve`, `T1pub|repair`, `T3|repair`, `T4|improve`, `T4|repair`; **`T2pub|anchor`, archive, and replay starts strictly excluded**; zero-contrast fixed RL starts are NOT dropped from `progress.jsonl`) of $\hat{v}_i = \frac{n}{K_{\text{eff}}^2} s_i(G^+, K_{\text{eff}}) + D_i$.
2. **Standing think-budget stop line (`PATH.md:24`):** `dopt/think_end/budget > 0.15` for two consecutive updates writes `STOP_REQUEST` and ends training. Computed strictly over the **5 RL cells only** (excluding `T2pub|anchor`'s 32 short rows so `T2pub|anchor` can never dilute the `.15` monitor).

---

### 3.6 Held-Out Target (`98u_evalmfr1_9b`, Reusing `98q`/`98s` Evaluation Form Unchanged)

One GPU evaluation pass of Stage 11's stop checkpoint (`mfr1g<N>`) in unchanged `harness_rs1` (`40` counted calls, `3` seeds, all four families, no `HANDOFF()`):

- **Single primary held-out target:**
  - **Family:** **`T3`** (10 held-out frames × 3 seeds = 30 episodes)
  - **Part:** **`(b)`** (calls after both paired episodes are feasible plus the final term)
  - **Reading:** paired **raw `S_40` `(b)`** (mean with SE over problems and SE over seeds)
  - **Reference arm:** **`fcr1g17`** (Stage 11's actual start checkpoint, stored `98q` episodes on Orchard)
- **Printed beside the primary target in the exact same single 4-family evaluation (zero extra GPU runs):**
  - **Full Criterion-1 table (`mfr1g<N> − cs3`)** across all four families (`T4` stage & raw, `T2pub`, `T3`, `T1pub`), each with `(a)/(b)`, SE over problems and SE over seeds;
  - **`T1pub` `(a)`, `(b)`, and total `S_40`** per circuit (`Fan_SMC`, `Peng_ACBC`, `Peng_IAC`, `Sau_CFCC`) with first-feasible calls vs `fcr1g17`, `cbr1g7`, `pkb1g18`, and `cs3`;
  - Paired differences vs `fcr1g17`, `cbr1g7`, and `pkb1g18` on `T4`, `T2pub`, `T3`, and `T1pub`;
  - Held-out think-budget-reached rates across all four families (standing `.15` line).

---

## 4. Primary-Source Literature Basis (arXiv ID + Section Read)

| Component of `mfr1` | Primary source (arXiv ID + section) | Specific result relied upon |
|---|---|---|
| Unclipped batch-wise `RMS` normalization & zero-return truncation penalty | Liu et al. (2025), *DLER: Doing Length pEnalty Right — Incentivizing More Intelligence per Token via Reinforcement Learning*, **arXiv:2510.15110**, **Section 3 (§§3.1–3.4)**; Shao et al. (2024), *DeepSeekMath (GRPO)*, **arXiv:2402.03300**, **Section 4.1.1** | Batch-wise standard-deviation/RMS normalization preserves relative advantage magnitudes without `p95 - p5` / `±1` saturation clipping, while pairing truncation zero-return inside the optimization group with dynamic sampling stabilizes length control. |
| Budget-ended trajectories kept inside return group at `G+ = 0` | Hou et al. (2025), *ThinkPrune: Pruning Long Chain-of-Thought of LLMs via Reinforcement Learning*, **arXiv:2504.01296**, **Section 3 (§3.2)** | Assigning strict zero outcome return (`R = 0`) to budget-truncated responses inside RL — rather than exempting them from the return baseline — trims redundant thinking without collapsing reasoning. |
| `σ_ref`-scaled soft overlong ramp & dynamic sampling | Yu et al. (2025), *DAPO: An Open-Source LLM Reinforcement Learning System at Scale*, **arXiv:2503.14476**, **Section 3.2 (Dynamic Sampling) & Section 3.4 (Eq. 13)** | Zero-return-contrast filtering eliminates `u`-only tokens; linear ramp over `L_cache = L_max / 5` (`[6,400, 8,000]`) scaled to `1.0 × σ_R` (`|-1|` on `{-1, +1}` outcome spread) enforces strict dominance of clean failures over budget ends. |
| On-policy reverse-KL domain anchoring (`T2pub\|anchor`, `A = 0`) | Agarwal et al. (ICLR 2024), *On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes (GKD)*, **arXiv:2306.13649**, **Section 2**; Shenfeld, Pari & Agrawal (2025), *RL's Razor: Why Online Reinforcement Learning Forgets Less*, **arXiv:2509.04259**, **Sections 4 & 5** | Forgetting on a domain scales with KL shift on that domain's prompt distribution (`RL's Razor`); mode-seeking on-policy reverse-KL $\mathbb{E}_{y \sim \pi_\theta}[D_{\text{KL}}(\pi_\theta(\cdot|x,y_{<t}) \| \pi_{\text{ref}}(\cdot|x,y_{<t}))]$ (`GKD §2`) locks in `fcr1g17`'s `T2pub` policy without SFT overwrite or terminal-tuning rewards. |
| Frontier-first archive cell selection (`n_draw = 0` on discovery/improvement, multi-axis progress priority) | Ecoffet et al. (*Nature* 2021), *First Return, Then Explore (Go-Explore)*, **arXiv:2004.12919**, **Phase 1 (Archive & Exploration Loop / Cell Selection)** | Prioritizing newly discovered/improved, low-visit, higher-progress frontier cells rather than uniform selection over stale cells drives systematic outward exploration into deeper `(1,1,1)` regions. |
| Continuous $\max_g@K$ (`sloo`) vs Pass@1 `RLOO` ($K = 1$) separation | Walder & Karkhanis (2025), *Pass@K Policy Optimization*, **arXiv:2505.15201**, **Section 3 (Eq. 29 & 33)**; Chen et al. (2025), **arXiv:2508.10751**, **Sections 3 & 4**; Ahmadian et al. (2024), *Back to Basics (RLOO)*, **arXiv:2402.14740**, **Section 3** | Unbiased zero-sum `sloo(K)` focuses Fisher leverage on bold basin discovery (`T3\|improve`, `T4\|improve`), while Pass@1 `RLOO` ($K = 1$) optimizes reliable feasibility crossing (`T1pub\|repair`, `T3\|repair`, `T4\|repair`). |
| Top-return self-experience breakthrough replay & regularized policy shaping | Zhan et al. (ICLR 2026), *ExGRPO*, **arXiv:2510.02245**, **Sections 3 & 4**; Yan et al. (NeurIPS 2025), *LUFFY*, **arXiv:2504.14945**, **Section 3 (§§3.1–3.2)** | Prioritizing highest-return median-beating self-generated breakthroughs (low-entropy tie-break, self-retirement) under $f(\pi_\theta) = \pi_\theta / (\pi_\theta + 0.1)$ focuses replay on `.08–.27` structural leaps and hard `< 50%` circuit repairs. |
| Same-anchor `j = 0` step grouping vs causal multi-turn episode grouping | Feng et al. (2025), *GiGPO*, **arXiv:2505.10978**, **Section 4.2** | Same-anchor `j = 0` comparison (`T1pub\|repair`, `T3\|repair`, `T4`) eliminates multi-turn smearing, while causal multi-turn episode credit (`T3\|improve`, `j <= j_end`) trains compound structural leap + stabilization sequences. |
| Pure verifiable repair reward & Baldwinian continuous-basin operators | DeepSeek-AI (2025), *DeepSeek-R1*, **arXiv:2501.12948**, **Section 2.2**; Petersen et al. (ICLR 2021), **arXiv:1912.04871**, **Section 3.2**; Setlur et al. (ICLR 2025), **arXiv:2410.08146**, **Sections 3 & 4**; Veviurko et al. (ICML 2024), **arXiv:2402.01361**, **Section 4**; Wu et al. (NeurIPS 2021), **arXiv:2111.03466**, **Section 3** | Verifiable crossing prevents `ΔV` hacking on repair; symmetric converged continuous operators (`m_cont`, `fin_t4d1`) credit outer structural choices cleanly. |
| Token-mean loss, reference reset, sequential domain-wise RL | Liu et al., *Dr. GRPO*, **arXiv:2503.20783**, **Section 3**; Liu et al., *ProRL*, **arXiv:2505.24864**, **Section 2.3.1**; *Nemotron-Cascade*, **arXiv:2512.13607**, **Section 4.1.1** | `token-mean` removes per-sequence `1/\|o\|` negative-advantage bias; hard-resetting $\pi_{\text{ref}}$ and AdamW at `merged_fcr1g17` with `KL = 0.05` stabilizes sequential RL. |

---

## 5. Exact Reuse of Existing Orchard Parts vs. New Code / New Data

### Reused Directly (Zero Rewrite)
- **`impl_cbr1` trainer & runtime core:** `pkval.cbr1_t3_value` (equal-footing unrounded `m_cont` T3 valuation), `fin_worker.py` (`end_failure` + `m_cont` caching), `losses.dopt_gpg_fcr1` (KL-invariant `w_row` weighting via `rollout_is_weights`), `losses.dopt_gpg_luffy` + `trainer._exr1_step` + `pool.py` `replay` / `_draw_replay` / `replay_update` (including `impl_fcr1c`'s single-row fetch and batched injection), `fcr1x` pure-crossing repair reward `w(c_feas)·q_join`, `pool.py` 7-regime T3 archive key `(pid, σ, kind)`, `vs|pid|names` T1pub archive key, and `dopt_arch_ucb` Paprika UCB selector, update-1 `K_T3|improve` self-calibration (`k_table`), `progress_rule.py` (`W = 6`), `.15` think-budget stop, `REF_EARLY_ALL = False`, `FSDP_WARM_ROWS = 4`, `disable_log_stats: false`, `ppo_mini_batch_size = 256` prompts (`2,048` rows), `token-mean` FSDP2 update (`KL = 0.05` `low_var_kl`), per-update checkpoint + Drive backup.
- **Operators, pools, caches, and checkpoints:** `fin_t3f` (`radii-only`, `$R9/cbr1/fin_cache_t3`), `fin_t4d1` (`t4val.py`), `configs/q_table_fcr1.json`, `pool_pkb1` (`10,758` prefixes read-only), **`pool_t2pub`** (`1,658` fixed T2pub training prefixes already built for Stage 8 `exr1`, read-only), `cbr1_prep/seed_t3_archive.py`, and **`$R9/merged_fcr1g17`** (already merged and SHA1-verified on Orchard).
- **Held-out measurement stage (`98q`/`98s` form):** Reused verbatim as `98u_evalmfr1_9b`.

### New Code (~110 LOC delta on `impl_cbr1`)
1. **Budget-closed `vids`, unclipped `RMS` standardization, and trajectory-level `σ_ref`-scaled `DAPO` ramp (`adv.py`, ~35 LOC):**
   - Replace `S_cell = p95 - p5` + `clip(±S_ref)` with unclipped trajectory-level (`w_row`-weighted) `σ_cell = EMA(RMS(A_ret))` (`β = 0.2`, `min_rows = 12` active trajectories, `σ_ref = median_5_RL_cells(σ_cell)`).
   - Keep all model-caused failures (budget-end `L_think >= 8,000`, malformed, refused) inside `vids` with `G+ = 0, D = min(0, D_i)` (excluding only infra/`fin_missing` errors).
   - Scale DAPO soft overlong / validity penalty `u_bad` from fixed `-0.1` to **`-1.0 * σ_ref`** on `[6,400, 8,000]`, aggregated over trained turns (`min_{j <= j_end} u_{i,j}` on `T3|improve`, `u_{i,0}` on 1-turn cells) and centered across all `n` siblings in `vids`.
   - Pass `T2pub|anchor` rows through with `A = 0, kl_anchor = True` (exempt from DAPO zero-contrast drop and `σ_cell` EMA).
2. **Full `H = 4` gate-open `T3|improve` + causal turn weighting + `T2pub|anchor` single-turn rollout (`harness_worker.py` / `agent_loop.py`, ~30 LOC):**
   - On `T3|improve`, remove the premature `raw < raw(d_0)` early stop so gate-open windows (`C(root) != C_0`) always run full `H = 4` (retaining `L = 1` stop when `C(root) == C_0` or no node); assign `w_row = 1 / (j_end + 1)` on `j <= j_end` (`j_end = max(j_last_G, j_drop, max{j : u < 0})`, or `L_i - 1` on failed/budget-ended trajectories) and `0` on clean idle trailing turns `j > j_end`.
   - Add `T2pub|anchor` dispatch: `8` single-turn vLLM replies on `pool_t2pub` starts with `0` XFOIL calls and `kl_anchor = True`.
3. **Frontier-first `Go-Explore` UCB archive + top-`G+` `ExGRPO` replay (`pool.py`, ~30 LOC):**
   - Connect `dopt_arch_ucb` to `T3|improve`'s 7-regime archive with **`n_draw = 0` reset on cell creation or strict improvement** (`m_cont` or `V`) and descending `popcount(σ)` tie-break among `n_draw == 0` cells (stratified by distinct `pid`); add the same `n_draw = 0` reset on strict `V` improvement to `T1pub|repair`'s `vs|pid|names` archive.
   - Sort `E_c` replay draws (`T3|improve` and `T1pub|repair`) descending by `G+(tau*)` across distinct `pid`s (low-entropy tie-break within `1e-4`), saving turns `0..j_end` for `T3|improve`.
4. **KL-only anchor retention, stop-metric isolation, and stage config (`trainer.py`, `configs/b1_9b_mfr1.yaml`, `98t_mfr1_9b.sh`, `98u_evalmfr1_9b.sh`, ~15 LOC + YAML):**
   - Keep `kl_anchor` rows (`T2pub|anchor`) through the `|A| <= 1e-12` drop for `low_var_kl` only (`PG = 0`, `KL = 0.05`); exclude `T2pub|anchor` from `progress.jsonl` (`mode: gpg_mix1_mfr1`) and from the `.15` `dopt/think_end/budget` stop rule. Start from `merged_fcr1g17`, draw `24 / 16 / 7 / 8 / 5 / 4 / 0`.

### New Data (CPU-Only Prep, ~1–2 min, $0 API Cost, 0 Offline GPU Runs)
- **Step-0 T3 7-regime archive warm-seed (`mfr1_prep/seed_t3_archive.py`):** Extends `cbr1_prep/seed_t3_archive.py` to scan `$R9/cbr1/rollouts_gpg/step*/*.jsonl` alongside `pkb1`/`exr1`/`fcr1` (strictly `split == "train"`, `b1_learner` decision states only, $\ge 4$ calls remaining) and seeds Stage 11's `fin_cache_t3` from `$R9/cbr1/fin_cache_t3`. `pool_pkb1`, `pool_t2pub`, and `configs/q_table_fcr1.json` are mounted read-only untouched.

### Recorded Limits (For the Coordinator's Quality Gate)
- **Unclipped `RMS` scaling** relies on `AdamW` gradient clipping (`1.0`), `KL = 0.05`, `lr = 1e-5`, and `bypass_mode` to absorb rare large breakthroughs (`G+ >= .25` -> `tilde_A ≈ +2.5..+3.5` on `~1%` of rows); because equal-footing `m_cont` eliminated `cbr1`'s `-1.27` `D` outliers down to `-.002`, no pathological negative outlier tail remains in `T3|improve`.
- **On `T3|improve`,** removing the premature `raw < raw(d_0)` early stop while keeping no raw-gain gate maximizes compound multi-axis basin discovery (`m_cont`), relying on the full `H = 4` stabilization horizon plus the policy's existing `SET_RADIUS` rate over the remaining held-out calls to translate deeper `(1,1,1)` basins into raw `S_40` `(b)`.
- **On `T1pub`,** `4` held-out circuits with binary `Sau_CFCC` feasibility still carry wide `se_seed`; Stage 11 relies on closing the budget-end escape hatch (removing `Sau_CFCC`'s `.31` budget-turn spiral and `Peng_IAC`'s late-call truncations) and letting Stage 10's working `K = 1` RLOO + `j = 0` + UCB `vs|pid|names` + hard-start `E_c` run a full `18+` updates rather than stopping at step 7.
- **On `T2pub|anchor`,** `4` starts (`32` rows/update, `~9%` of batch KL weight at `KL = 0.05`, `A = 0`) is derived directly from Stage 6's `0 -> 4` retention-shift rule; whether `32` KL-only rows fully holds `fcr1g17`'s `+.058` lead across `18+` updates is measured at `98u`.
- **Multiple coordinated upgrades land in one Stage-11 run** (unclipped `RMS` standardization, full `H = 4` causal-masked `T3|improve`, frontier-first UCB + top-`G+` replay, budget-closed `vids` + `σ_ref`-scaled DAPO ramp, `T2pub|anchor` reverse-KL); under the standing one-run, one-reading rule, separate contributions are not measured within Stage 11.

---

## Coordinator gate (12-21)

Checked against the records (CBR1_CAUSE.md, PATH.md, STAGE6_GEMINI.md, STAGE8_GEMINI.md, PATH_STAGE10_CBR1.md) and the owner goal sentences. The spec is accepted with these amendments; the build follows the spec as amended.

**Owner goal sentences.**
- No new reply action is added; there are no hints and no forecasting targets.
- Terminal tuning stays with the finishers (T3 `m_cont`, T4 `hw`).
- T2pub is held by KL only; it gets no drag-tuning reward.
- The stage pays region/topology moves more strongly while keeping the existing stop rules.

**Start.**
- `merged_fcr1g17` is an allowed start under the PATH rule, and the reasons given come from the records:
  - criterion 1 holds on T2pub and T4;
  - cbr1g7 has no own-target gain;
  - cbr1g7 sits close to the think line.
- Accepted.

**Mechanism claim in §2.3 is a hypothesis, not a finding.**
- CBR1_CAUSE §3 states that the stored records do not identify what drove the think-budget rise.
- Gemini's account is analytic and has not been measured: budget-ended trajectories were removed from `vids`, so their A_ret was 0, while clean failures got A_ret about −.35 to −.70 and were penalised 5–10× more.
- The fix does not depend on that account. Model-caused failures stay in `vids` at G+ = 0, with a length penalty in the published DAPO ratio. Keeping budget-truncated responses inside the group at zero return is the published practice (ThinkPrune §3.2; DAPO §3.4, Eq. 13).

**Projected figures are estimates and are struck as evidence.** These include:
- "T3|improve rises to ~.38–.42 of the update";
- "G+ ≥ .05 rises to ~25–30% of the update";
- "σ_ref/σ_T3 ≈ 10×";
- "~75% of positive T3 weight";
- "~110 LOC";
- "~1–2 min".

What is accepted is the mechanism: the advantage is linear in G+ with no saturation clip.

**Constants. Each must come from an existing rule, or be dropped.**
- **σ_cell EMA:** β = 0.2 and min_rows = 12 must be impl_cbr1's existing adv_scale EMA settings. If they are not, use the existing ones.
- **Entropy tie-break:** the 1e-4 window is struck. Break ties by entropy only on exact G+ ties, or within the 2e-4 criticality step that the valuation already uses.
- **Ramp:** [6,400, 8,000] = L_max − L_max/5, from DAPO's L_cache ratio. The −1.0·σ_ref amplitude is DAPO's |R_length| / σ({−1,+1}). Accepted.

**"Refused" counts as a model-caused failure only if the harness's `refused` kind is a reply the harness rejected as invalid.** That is the same class as malformed. If `refused` means something else in harness_rs1, it stays out of the failure set and the build notes it.

**T2pub|anchor draw.**
- The rule cited is STAGE6_GEMINI §3 Step 3: 4 starts move into a family that regressed by more than se_prob. That rule moved RL starts, and only from imp1.
- Here it is applied to KL-only rows on `pool_t2pub` (1,658 prefixes, built for stage 8, PATH.md:567). The 4 are taken from T1pub|repair, which keeps 16, the size installed at stage 5.
- Accepted as an adaptation of that rule. The T2pub reading vs fcr1g17 is printed beside the target.

**T3|improve full H = 4 on gate-open windows.**
- This raises operator calls per update.
- The build compares update 1's phase times with the hardware floor (infra rule 8) and fixes any phase that is far off.

**Own target:** T3 (b), raw S_40, against fcr1g17, with se over problems and over seeds. Beside it:
- all families against fcr1g17, cbr1g7, pkb1g18 and cs3;
- the (a)/(b) split;
- the held-out think-budget rate per family.

The flat-progress rule (W = 6) and the think-budget line (.15, two updates, over the 5 RL cells) are unchanged.
