# Stage 10 Method: `cbr1` — Continuous-Basin Structural Ratchet & Reliable-Crossing Repair RL

**Scope:** method and data only.

---

## 1. Agreement with Each Owner Goal Sentence

1. **12-10 ("the model reaches a feasible point in the global optimum's convex cone (the right basin/region), then hands off to a local numerical finisher; terminal tuning is the finisher's job, not the LLM's"):**
   - Every after-feasibility credit (`T3|improve`, `T4|improve`) is mediated strictly by a converged, training-only **continuous basin operator** (`fin_t3f` radii-only on T3, `fin_t4d1` `hw` on T4) with **zero in-class terminal tuning** and **zero format-rounding distortion**:
     - On `T3|improve`, `cbr1` eliminates Stage 9's mixed-footing bug (`FCR1_CAUSE.md` §1) by valuing **both** the start class $C_0$ and every new class $C_{\text{new}}$ on the **exact same continuous-basin footing**: `fin_t3f`'s unrounded continuous feasible end point $m_{\text{cont}}(C)$ *before* `to_format`'s rounding and uniform-scaling write-out (which inflated $m_{\text{op}}$ by **`1.89×`**, turning 284 raw-improving new-class moves into `-1.27` losses). This aligns training credit with Criterion 2's exact unrounded `fin_t3f` scoring (`DONE_GEMINI.md` §A.1) while keeping same-class `SET_RADIUS` at **exact `0`** via the `C(root) != C_0` gate.
     - On `T1pub`, `cbr1` keeps `T1pub|improve = 0` starts (all three prior unconverged-operator stages read `+.006, -.010, -.023` while `fin_fd` costs `1,465–1,893` ngspice calls) and targets **reaching a strong feasible basin reliably** (`T1pub|repair`: pure verifiable crossing weighted by exact `S_40` quality `w(c_feas) · q_join`, zero partial-`ΔV` tuning).
     - On `T2pub`, Stage 9 (`fcr1g17`) already established a `> 2 SE` Criterion-1 lead (`+.058 (.027; .007)` vs `cs3`); `cbr1` keeps `T2pub = 0` starts and preserves that lead via `KL = 0.05` anchored to `merged_fcr1g17`.
   - Pass@1 hand-off preservation ($D \le 0$) remains active on `T3|improve` and `T4|improve`, now penalizing only genuine basin regressions under symmetric $m_{\text{cont}}$ rather than write-out rounding artifacts.

2. **12-16 ("记得平衡模型的拓扑改进以及我们现在的停止要求 同时也要鼓励大胆的新方法 因为现在循规蹈矩的付酬方式不work 你要对最终方法的质量把关"):**
   - **Why Stage 9 (`fcr1`) stalled on both remaining Criterion-1 families (two exact structural failures uncovered by `FCR1_CAUSE.md`):**
     1. *On `T3|improve` (Findings 1–3):* Mixed footing (`min(raw, m_op)` on $C_0$ vs `1.89×`-inflated `m_op` alone on $C_{\text{new}}$) paid **$-0.083$ (se $.016$)** for opening the class gate within groups, blew up `S_T3|improve` to `2.17` (`adv_mult = .61`, down to `.31` early), and trained only `j = 0` (`2,003` rows vs `8,156` on `T1pub|repair`) while its unbounded exact-class archive `(pid, installed, mat, offsets)` kept drawing starts near `d_0` (`1.57×` above best-known mass, keeping `d_0`'s member set and `6–9%` non-aluminium).
     2. *On `T1pub|repair` (Finding 4):* Two compounding defects froze repair completely for 17 updates even with `8,156` trained rows and `37%` crossings on `Ts`:
        - **Risk-seeking `K = 4` (`sloo`) on a `p = 0.44` repair cell is mathematically inverted:** in `sloo(n, K)` (`Walder & Karkhanis, arXiv:2505.15201 §3, Eq. 29`), the **bottom $K$ order statistics** $g_{(1)}, \dots, g_{(K)}$ satisfy $s_1 = \dots = s_K$ and $\widehat{J}_K^{(-1)} = \dots = \widehat{J}_K^{(-K)}$ identically, so for `K = 4, N = 8`, **half of every group always receives the exact same negative advantage**. At `p = 0.44`, roughly half of all groups have $\ge 4$ crossings: on a `4/8` group (`g = 0.5` vs `0`), `sloo(4)` shrinks crossing-vs-failure advantage to `±0.0143` (**`20×` smaller** than Pass@1 `RLOO`'s `±0.2857`), and on `5/8..7/8` groups it assigns slower successful crossings (`g_{(4)}`, `g_{(3)}`) the **exact same negative advantage as total failure (`g = 0`)**. That crushed `S_T1pub|repair` to `.146` -> `.124`, triggering a `4.62×` (up to `6.40×`) noise multiplier while promoting reckless 1-in-4 `BUNDLE` gambling (`28 BUNDLE`s on stuck held-out seeds). Across all nine stages, every `K = 1` (RLOO) repair stage moved `T1pub (a)` positively (`rs1k2 +.024`, `rs1k3 +.007`, `imp1 +.059`), while every `K = 4` repair stage regressed `T1pub (a)` (`pkb1 -.028`, `txr1 -.080`, `fcr1 -.073`).
        - **All-turn uniform trajectory smearing over `4.6` turns/session (`H = 6`):** applying one terminal crossing bit equally across 4.6 multi-verb `BUNDLE` turns reinforced detour `BUNDLE`s (`.56–.74` flat) alongside pivotal `SET_CC`/`SET_BIAS` turns, while uniform archive sampling mixed trivial `8/8` cells with hard `Ts`/`vos_abs` cells.
   - **The bold Stage-10 replacement (`cbr1`) — matching credit geometry strictly to physical task structure:**
     1. **Equal-Footing Continuous-Basin Multi-Turn Structural-Leap + Stabilization RL on `T3|improve`:** Value both $C_0$ and $C_{\text{new}}$ by unrounded `fin_t3f` $m_{\text{cont}}(C)$; expand horizon to the recorded 4-call recovery span ($H = 4$) with **exact causal early-stop** (stop immediately at $L_i = 1$ with `0` if `C(root) == C_0`, eliminating ~50% wasted rollout turns and 100% of `SET_RADIUS` leakage; otherwise stop immediately upon landing a raw-feasible $C \ne C_0$ that claims a new raw incumbent `raw < raw(d_0)`, else run to $H = 4$ with **no raw-gain gate**); train **all causal turns `j = 0..L_i - 1`** under `impl_fcr1d`'s KL-invariant `w_row = 1 / L_i` loss + multi-turn `ExGRPO`/`LUFFY` replay, crediting *both* the opening topology/material/geometry leap (`j = 0`) *and* the stabilization + radius-trimming turns (`j = 1..L_i - 1`) that convert an infeasible jump (`84%` of held-out class proposals) into a real raw-feasible basin gain!
     2. **Self-Escalating 7-Regime Off-`d_0` Structural Go-Explore Ratchet on `T3|improve`:** Replace the unbounded exact-class archive key with the parameter-free 3-bit structural signature `(pid, has_topo, has_mat, has_off)` (excluding `(0, 0, 0)`), retaining the **single lowest-$m_{\text{cont}}$ raw-feasible prefix** (and lowest-$V$ `#post` prefix) per off-`d_0` regime, warm-seeded on CPU from stored `pkb1`/`exr1`/`fcr1` train rollouts. Every deeper member-removal, Ti6Al4V/S355 material, or joint-offset improvement overwrites its regime cell and launches the next update's rollouts from that deeper frontier — ratcheting training systematically off `d_0`'s member set and materials toward the `1.0×` basin.
     3. **Pass@1 Same-Anchor Reliability RL (`K = 1` RLOO, `j = 0` only, `H = 6` Monte Carlo Q-rollout) + Edge-of-Competence UCB Violated-Spec Archive on `T1pub|repair`:** Explicitly separate **risk-seeking basin discovery** (`T3|improve`, `T4|improve`: `max@K`, $K > 1$) from **high-reliability feasibility repair** (`T1pub|repair`: Pass@1 `K = 1` RLOO, derived directly from `FCR1_CAUSE.md` §4's stored `p = 0.44` via `round(1/0.44 - 1) = 1`), localize credit to exact same-anchor `j = 0` decisions (`GiGPO §4.2`, zero 4.6-turn detour `BUNDLE` smearing, 5× fewer repair rows so `T3|improve` and `T1pub|repair` enter in balanced gradient parity), apply `pool.py`'s Paprika UCB edge-of-competence selection to the `(pid, violated_spec_set)` archive to concentrate on learnable `Ts`/`vos_abs`/`PM_max` frontier cells, and drill hard `< 50%`-crossing starts via `j = 0` `ExGRPO`/`LUFFY` self-replay.
     4. **Stop/hand-off balance with zero new actions (`HANDOFF()` remains forbidden):** Exact `S_40` arrival weighting $w(c)$, Pass@1 non-destruction $D \le 0$ under truthful $m_{\text{cont}}$, and `DAPO` soft overlong ramp `[6,400, 8,000]` inside active return-contrast groups.

3. **12-14 ("one training lineage, each stage with a role (RL where RL fits, SFT where SFT fits); GPUs never idle"):**
   - Continues the single lineage directly from Stage 9's accepted checkpoint **`merged_fcr1g17`** (`PATH.md:20-21`: Stage 9's own target `T3 (b)` is `+.001 >= 0`, locking in `T2pub +.058 (.027; .007)` and `T4 +.081 (.023; .031)` vs `cs3`) as a pure KL-anchored RL stage (`KL = 0.05` to `merged_fcr1g17`; no SFT after RL).
   - Distinct stage role: Stage 6 established T4; Stage 9 locked in T2pub (`+.058`) and extended T4 (`+.081`); **Stage 10 (`cbr1`) closes the final two Criterion-1 gaps (`T3` and `T1pub`)** in one fast RL stage while holding T4 and T2pub.
   - Zero offline GPU collection and $0 API cost (reuses `pool_pkb1`, `q_table_fcr1.json`, `fin_cache_t3`, and a ~1–2 min CPU warm-seed of the T3 7-regime archive from stored training rollouts), so the four free H100s start immediately once the ~140 LOC delta on `impl_fcr1d` is installed.

4. **11-25 ("real physical reasoning that generalises across problem types"):**
   - Trains one shared LoRA adapter across three distinct physical simulation domains (`T3` 3-D trusses, `T1pub` sky130 analog circuits, `T4` 2-D thermal PCB layouts) while `KL = 0.05` holds `T2pub` aerodynamics — rewarding genuine multi-step structural/material/geometry transitions plus stabilization on trusses and reliable physical constraint closure (`SET_CC`/`SET_BIAS` breaking `Ts`/`vos_abs`/`PM_max` locks) on circuits. Zero solver forecasting, zero element hints, zero witnesses, and zero prompt/harness action changes.

5. **12-18 ("如果不满足结果标准就想办法继续训 如果满足了就进入result collection和ablation 这是接下来的长程任务目标。"):**
   - On `merged_fcr1g17`, Criterion 1 already holds decisively on `T4` (`+.081 (.023; .031)`) and `T2pub` (`+.058 (.027; .007)`), and fails only on `T3` (`+.024 (.032; .014)`) and `T1pub` (`+.006 (.067; .074)`). Stage 10 concentrates 44 of 64 starts directly on `T3|improve` (`24`) and `T1pub|repair` (`20`) with corrected credit and self-escalating data, moving the lineage straight toward full 4-family Criterion-1 completion and Criteria 2–3 evaluation.

---

## 2. Finding-by-Finding Response to `FCR1_CAUSE.md`

| Finding in `FCR1_CAUSE.md` | How Stage 10 (`cbr1`) addresses it |
|---|---|
| **1. `T3\|improve`: crossing a class was booked as a loss (`−.083` se `.016` within groups; 284 of 287 `D < 0` sessions lowered raw mass; `D = −1.27` vs `G+ = .082`) because `C_0` got `min(raw, m_op)` while `C_new` got `m_op` alone, where `m_op` (`to_format`) averaged `1.89×` `fin_t3f`'s own continuous end point** | **Addressed directly.** Replaces `pkval.fcr1_t3_value` with symmetric continuous-basin valuation `pkval.cbr1_t3_value`: **both** $C_0$ and every new class $C_{\text{new}}$ are valued on the exact same footing using `fin_t3f`'s unrounded continuous feasible end point $m_{\text{cont}}(C)$ *before* `to_format` rounding/rescaling (`B(C) = -min(raw(d_C), m_cont(C)) / s_P` symmetrically on both sides, `2e-4` criticality step). Write-out `1.89×` inflation vanishes completely, genuine lighter-basin class leaps book `G+ > 0, D = 0`, and `D < 0` fires only on true continuous-basin regressions. |
| **2. Signal per cell: `T3\|improve` had `45%` zero-contrast groups, trained only `j = 0` (`2,003` rows vs `8,156` on `T1pub\|repair`), and the fake `D = −1.27` tail inflated `S_T3\|improve` to `2.17` (`adv_mult = .61`, `.31` early) while `S_T1pub\|repair` collapsed to `.146` (`adv_mult = 4.62`, up to `6.40`)** | **Addressed directly on both cells.** (i) Removing the `1.89×` inflation eliminates the fake `-1.27` `D` tail, restoring `S_T3\|improve` to its true continuous-basin spread (lifting `T3\|improve` cleanly to `S_ref` scale) and roughly doubling the share of gate-open sessions earning `G+ > 0` (cutting zero-contrast groups). (ii) `T3\|improve` expands to causal multi-turn training (`j = 0..L_i - 1`, `w_row = 1 / L_i`, `H = 4`) while `T1pub\|repair` switches to `j = 0` only (`w_row = 1.0`) and `K = 1` (RLOO), raising `S_T1pub\|repair` from `.146` to `~0.75–0.90` (`adv_mult ≈ 1.0`, eliminating the `4.62×` noise blowup) and balancing trained trajectory-units across `T3\|improve` (`~150/step`) and `T1pub\|repair` (`~112/step`). |
| **3. Held-out `T3`: `fcr1` made fewer post-feasibility class moves (`6.63` vs `8.17`), only `1.27–1.33` of them raw-feasible, and both arms end at `1.56–1.58×` the best-known mass (region gap: `0–28%` fewer members, `10–73%` Ti6Al4V/S355, `12–20` moved joints vs `d_0`'s member count and `6–9%` non-Al)** | **Addressed directly in both data and multi-turn credit.** (i) **Data:** Replaces T3's unbounded exact-class archive with the parameter-free **7-regime off-`d_0` structural Go-Explore ratchet** `(pid, has_topo, has_mat, has_off)` (excluding `(0, 0, 0)`), keeping the single lowest-$m_{\text{cont}}$ raw-feasible prefix (and lowest-$V$ `#post` prefix) per regime and warm-seeded on CPU from stored `pkb1`/`exr1`/`fcr1` train rollouts — so training starts sit off `d_0`'s member set and materials from update 1 and ratchet progressively lighter every update. (ii) **Method:** `H = 4` causal multi-turn rollouts (stopping at `L_i = 1` when `C(root) == C_0`, or upon landing a raw-feasible new-class incumbent `raw < raw(d_0)`) train *both* the bold structural jump (`j = 0`) *and* the multi-step stabilization + radius-trim turns (`j = 1..L_i - 1`) that convert the `84%` initially infeasible class proposals into raw-feasible incumbent improvements, reinforced by multi-turn `ExGRPO`/`LUFFY` replay. |
| **4. `T1pub\|repair`: crossing share (`.26–.53`, mean `.44`) and `BUNDLE` share (`.56–.74`) were flat for 17 updates under crossing-only pay at `×4.6` with all-turn training; held-out deficit (`−.080`, `se_seed .082`) is seed-level from three episodes stuck on no-settling `Ts` (`199.8 µs`) + `vos_abs`, even though training windows had `37%` crossings on `Ts` and `34%` on `vos_abs`** | **Addressed directly.** Eliminates all three root causes of Stage 9's flat repair training without reintroducing Stage 7's hackable `0.5 ΔV`: (i) **Replaces risk-seeking `K = 4` with Pass@1 `K = 1` (RLOO)** (`round(1 / 0.44 - 1) = 1` from `FCR1_CAUSE.md` §4's stored `p = 0.44`), removing `sloo(4)`'s mathematical collapse across the bottom 4 order statistics (which assigned slower crossings the exact same negative advantage as total failures on `5/8..7/8` groups and crushed `S` to `.146` -> `4.62×` noise); (ii) **Replaces 4.6-turn uniform smearing with exact same-anchor `j = 0` step credit** (`GiGPO §4.2`, `H = 6` early-stop Monte Carlo Q-rollout, `w_row = 1.0`), isolating pivotal `SET_CC`/`SET_BIAS` decisions from downstream `BUNDLE` detours; (iii) **Upgrades the `(pid, violated_spec_set)` archive from uniform sampling to `pool.py`'s Paprika UCB edge-of-competence selection** (focusing on high-contrast `Ts`/`vos_abs`/`PM_max` frontier cells) paired with hard-start (`< n/2` crossing) `j = 0` `ExGRPO`/`LUFFY` replay. |

---

## 3. Stage-10 Method: `cbr1` (Complete Specification)

### 3.1 Start Checkpoint, Adapter Reset, and Optimizer

- **Start checkpoint $M_{\text{start}}$:** **`merged_fcr1g17`** (Stage 9's stop checkpoint `fcr1g17` merged onto `merged_pkb1g18`).
  - *Lineage rule basis (`PATH.md:20-21`, `STAGE10_BRIEF_gemini.md`, `FCR1_CAUSE.md` §§1, 3, 4):* Stage 9 ended by its flat-progress rule and its own target (`T3 (b)` raw `S_40` vs `pkb1g18`) is **`+.001` (`>= 0`, not negative)** — accepted under the exact written rule that carried forward `rs1k3g26` (`+.007`) and `imp1g17` (`+.006`). Carrying `merged_fcr1g17` forward locks in decisive `> 2 SE` Criterion-1 leads on **both** `T2pub` (`+.058 (.027; .007)` vs `cs3`, `+.031 (.015; .014)` above `pkb1g18`) and `T4` (`+.081 (.023; .031)` vs `cs3`, `+.011` above `pkb1g18`), while `FCR1_CAUSE.md` §§1, 3, 4 confirm `fcr1g17` preserved full T3 gate-opening rate (`.405` at steps 13–18 vs `.394` at steps 1–6; `1.27` vs `1.33` raw-feasible class proposals; `1.56` vs `1.58` end-mass ratio) and unchanged T1pub verb mix (`.54/.21/.08/.08/.06` vs `.54/.20/.11/.09/.03`, `se_seed .082 > .080`). *(Per standing `PATH.md:21-22`, if any stored `98q` held-out family think-budget rate exceeded `.15`, the start falls back to `merged_pkb1g18`.)*
- **Adapter, reference, and run-state reset (`ProRL §2.3.1`):** Fresh LoRA (`r = 64`, `alpha = 128`) on `merged_fcr1g17`, fresh AdamW (`lr = 1e-5`, betas `[0.9, 0.95]`, strictly 1 optimizer step per update via `ppo_mini_batch_size = 256` prompts = `2,048` rows `>>` max active rows `~725`, `bypass_mode: true`), `loss_agg_mode: token-mean` (`Dr. GRPO §3`), and `KL = 0.05` (`low_var_kl`) anchored to `merged_fcr1g17`. Runs in a fresh run directory (`$R9/cbr1`) with fresh `adv_scale.json` (never inheriting Stage 9's corrupted `.86 / .20` scales), fresh `progress.jsonl`, and empty $\mathcal{E}_c$, while inheriting `impl_fcr1d`'s `REF_EARLY_ALL = False`, `FSDP_WARM_ROWS = 4`, and `disable_log_stats: false`.

---

### 3.2 Training Data (`pool_pkb1` Reused + 7-Regime T3 Structural Ratchet + UCB Violated-Spec Archive, $0 API Cost)

All prefixes come strictly from `split == "train"` problems under the unchanged format-v2 prompt and `harness_rs1` (`think_budget = 8,000`, `k_recent = 3`; held-out problems, EngiBench tasks, and `witnesses_private` are never read).

1. **Fixed start pools (100% reused read-only from Orchard `pool_pkb1`, `10,758` prefixes, zero offline GPU collection, $0 API cost):**
   - `T3`: `1,084` improve (`#feas` + `#post`) + `332` repair prefixes (146 train frames).
   - `T1pub`: `1,228` repair prefixes across all 9 training circuits (`T1pub|improve` not drawn).
   - `T4`: `5,316` improve (`#sheets / #bare / #post`) + `429` repair prefixes (88 train boards).
   - Fixed-pool starts are sampled via `pool.py`'s existing Paprika UCB edge-of-competence sampler and are the **only** starts scored by `progress.jsonl`.

2. **Live Go-Explore Frontier Archives (Baldwinian: operator designs never enter prefixes; enforces $\ge H_f$ calls remaining):**
   - **`T3|improve` 7-Regime Off-`d_0` Structural Ratchet *(upgraded from `impl_fcr1d`)*:**
     - Let `(installed_0, mat_0, offset_0)` be `design0`'s structural class on training frame `pid` (`t3val.class_key`). For any node `d` with $\ge 4$ calls remaining, compute its parameter-free 3-bit structural signature relative to `design0` (zero thresholds by eye):
       $$\sigma(d) = \bigl(\mathbf{1}[\text{installed}(d) \ne \text{installed}_0],\ \mathbf{1}[\text{mat}(d) \ne \text{mat}_0],\ \mathbf{1}[\text{offset}(d) \ne \text{offset}_0]\bigr) \in \{0, 1\}^3.$$
     - Exclude `(0, 0, 0)` (the `d_0` regime is already covered by fixed `pool_pkb1`). Across the **7 off-`d_0` regimes** per problem (`(1,0,0)` topology, `(0,1,0)` material, `(0,0,1)` geometry, `(1,1,0)`, `(1,0,1)`, `(0,1,1)`, `(1,1,1)` full mixed regime):
       - **`feas` slot `(pid, σ, "feas")`:** retains the **single raw-feasible prefix with the lowest continuous finished mass $m_{\text{cont}}(C(d))$** seen so far for that regime. Every deeper member removal, richer Ti6Al4V/S355 mix, or improved joint layout that strictly lowers $m_{\text{cont}}$ overwrites the cell, ratcheting starts progressively deeper into the `1.0×` region without cell explosion.
       - **`post` slot `(pid, σ, "post")`:** retains the **single lowest-violation raw-infeasible post-structural-move prefix** ($\ge 4$ calls left) for that regime.
     - **CPU warm-seed at step 0 (~1–2 min on CPU, $0 API cost, zero GPU runs):** Populate the initial 7-regime `feas` and `post` slots from stored `split == "train"` Baldwinian actor session logs already on Orchard (`$R9/{pkb1,exr1,fcr1}/rollouts_gpg/step*/*.jsonl`, same provenance rule that built `q_table_fcr1.json`, `PATH_STAGE9_FCR1.md` fact 3; operator designs never enter prefixes; enforces $\ge 4$ calls remaining), reading continuous end points from existing `fin_cache_t3` where cached and running `fin_t3f` only on uncached train winners so `T3|improve`'s archive slots start off `d_0`'s member set and materials from update 1.
     - **Archive sampling:** Stratify uniformly over populated `pid`s first, then uniformly over populated off-`d_0` regimes $\sigma \ne (0,0,0)$ within each `pid` (falling back to fixed-pool UCB only where no archive entry exists).
   - **`T1pub|repair` UCB Violated-Spec-Set Archive *(upgraded from `impl_fcr1d`)*:**
     - Retains `impl_fcr1d`'s `vs|pid|names` key (`(problem_id, frozenset(violated_spec_names))`, $\ge 6$ calls remaining, lowest `V` kept per cell, harvesting every intermediate and terminal infeasible state across all `H = 6` rollout turns).
     - **Upgraded cell selection:** Replaces uniform archive sampling with `pool.py`'s **existing Paprika UCB edge-of-competence selector** (tracking empirical crossing rate per `vs|pid|names` cell, prioritizing intermediate-rate high-contrast frontier cells like `{"Ts"}`, `{"Ts", "vos_abs"}`, `{"Ts", "PM_max"}` over trivial `8/8` and uncrossed `0/8` cells; stratified over distinct `pid`s first so all 9 training circuits remain balanced).
   - **`T3|repair`, `T4|improve`, `T4|repair`:** Unchanged `impl_fcr1d` live learner pools.

3. **Online Self-Experience Breakthrough Buffers $\mathcal{E}_c$ (`pool.py` `replay` / `trainer._exr1_step` / `losses.dopt_gpg_luffy`, starts empty on update 1, $0 API cost):**
   - Maintained on the two lead cells: **`T3|improve`** (stores all causal turns `j = 0..L* - 1` of $\tau^*$, with `w_row = 1 / L*`) and **`T1pub|repair`** (stores the `j = 0` anchor turn $\tau^*_0$, with `w_row = 1.0`, reusing `impl_fcr1c`'s multi-row fetch fix for single-row `tau*`).
   - **Exact admission & retirement rules (`ExGRPO §3`):** After any on-policy group from start $s_0$ with $n_{\text{valid}} \ge 2$ valid trajectories, let $\tau^* = \arg\max_{i \in \text{vids}:\, D_i = 0} G^+_i$ (tie-breaking within `1e-4` by lowest mean token entropy):
     - On **`T3|improve`**, admit or update `(s_0, \tau^*)` in $\mathcal{E}_{\text{T3|improve}}$ iff $G^+(\tau^*) > 0$, $D(\tau^*) = 0$, and $G^+(\tau^*) > \operatorname{median}_{i \in \text{vids}}(G^+_i)$; retire $s_0$ when $\operatorname{median}_{i \in \text{vids}}(G^+_i) \ge G^+(\tau^*)$.
     - On **`T1pub|repair`**, because $G^+ = w(c_{\text{feas}}) q_{\text{join}}$ is continuous, apply the exact median criterion to the binary crossing indicator $\mathbf{1}[G^+_i > 0]$: admit or update `(s_0, \tau^*_0)` in $\mathcal{E}_{\text{T1pub|repair}}$ iff $G^+(\tau^*) > 0$ **and** $\operatorname{median}_{i \in \text{vids}}(G^+_i) = 0$ (strictly fewer than half of valid siblings crossed, i.e., `1/8, 2/8, 3/8` hard starts), and retire $s_0$ as soon as at least half of fresh on-policy siblings cross ($\sum_{i \in \text{vids}} \mathbf{1}[G^+_i > 0] \ge n_{\text{valid}} / 2$) or $\operatorname{median}_{i \in \text{vids}}(G^+_i) \ge G^+(\tau^*)$. This ensures 100% of `T1pub|repair`'s 5 active replay slots drill genuinely hard `Ts`/`vos_abs`/`PM_max` bottleneck starts rather than already-reliable `5/8..7/8` starts.

---

### 3.3 Rollout Topology, Basin Operators, Reward, and Credit Assignment

#### A. Rollout Structure by Cell (All Flat Independent `N = 8` Groups — Credit Matched to Physics)

| Cell | Rollout geometry & early stop | Horizon $H_f$ (record basis) | Trained turns | Row weight $w_{\text{row}}$ on `(PG + KL)` | Raw rows / start |
|---|---|---|---|---|---|
| **`T3\|improve`** | Flat `8` independent siblings; stop at `L_i = 1` if `j = 0` creates no node or `C(root_i) == C_0`, else stop at first raw-feasible lineage node $n_c \in \mathcal{L}_i$ with `C(n_c) != C_0` and `raw(n_c) < raw(d_0)` | $H = 4$ (4-call post-jump recovery horizon, `T4D1_ITEMS:23-26`, `STAGE8_GEMINI.md` §2.3A) | **All executed turns `j = 0..L_i - 1`** ($L_i \le 4$) | **`1 / L_i`** on combined `(PG + KL)` (`dopt_gpg_fcr1`) | `~16` (`8–32`) |
| **`T1pub\|repair`** | Flat `8` independent siblings; stop at first raw-feasible design | $H = 6$ (established `lab27`/Stage-7/Stage-9 T1pub horizon; `.44` crossing rate in `FCR1_CAUSE.md` §4) | **`j = 0` only** (exact same-anchor `GiGPO §4.2`; `H = 6` rollout is unbiased Monte Carlo $Q$-estimator) | **`1.0`** | `8` |
| **`T3\|repair`** | Flat `8` independent siblings; stop at first feasibility | $k = 2$ (`PAGE_t4d1:41`) | `j = 0` only | `1.0` | `8` |
| **`T4\|improve`** | Flat `8` independent siblings (unchanged `impl_pkb1`/`impl_fcr1d`) | $k = 3$ (`STAGE6_GEMINI.md` §2.2B) | `j = 0` only | `1.0` | `8` |
| **`T4\|repair`** | Flat `8` independent siblings (unchanged `impl_pkb1`/`impl_fcr1d`) | $k = 2$ (`STAGE6_GEMINI.md` §2.2B) | `j = 0` only | `1.0` | `8` |

Every start across all five cells carries exact equal trajectory mass (**`8` trajectory-units/start**), exact zero-sum balance ($\sum_{i \in \text{vids}} \sum_{j=0}^{L_i - 1} w_{\text{row}}(i,j)\tilde{A}^{\text{ret}}_i = \sum_{i \in \text{vids}} \tilde{A}^{\text{ret}}_i = 0$), and exact invariant `|A_ret| / beta_kl` and `|A_ret| / |u|` ratios.

#### B. Training-Only Basin Operators (Symmetric Continuous Footing; Zero T1pub/T2pub Operator Calls)

- **`T3|improve` (`fin_t3f` `radii-only`, upgraded to equal-footing continuous valuation):**
  - Per-design finish cache `fin_cache_t3` (`t3val.py`, preserving sibling independence from rollout order per `PATH_STAGE9_FCR1.md` fact 4) records **`m_cont(d)`**: `fin_t3f`'s **unrounded continuous feasible end-point mass before `to_format`** (valid iff continuous objective is finite, continuous constraints are feasible, and no solver error occurred — never using `to_format`'s rounded/rescaled write-out mass).
  - For any structural class $C = (\text{installed\_key}, \text{mat\_key}, \text{offset\_key})$ represented in the window (start class $C_0$ via $d_0$, or a new class $C_{\text{new}}$ via the window's raw-feasible lineage designs in $C_{\text{new}}$), let $m_{\text{cont}}(C)$ be the minimum valid continuous finish mass over the window's raw-feasible designs in $C$, and let $\text{raw}_{\min}(C)$ be their minimum raw mass. Value **both** $C_0$ and every $C_{\text{new}}$ on the **exact same footing**:
    $$B(C) = -\frac{\min\!\bigl(\text{raw}_{\min}(C),\, m_{\text{cont}}(C)\bigr)}{s_P}$$
    where $s_P$ is `design0`'s mass. *(Because continuous radii-only BFGS starts at feasible $d$ and descends monotonically on continuous mass, $m_{\text{cont}}(C) \le \text{raw}_{\min}(C)$ holds up to `fin_t3f`'s `2e-4` criticality; the symmetric `min` is strictly a monotonicity floor on both sides and cannot inflate or bias either class.)*
  - If $C_0$ fails to produce a valid continuous finish on $d_0$, refuse the start at open (sampler retires it, unchanged `impl_fcr1d`); if a descendant's class $C_{\text{new}}$ fails to produce a valid continuous finish, exclude that design from valuation rather than falling back to raw mass.
  - Minimum improvement / degradation tolerance: **`2e-4`** (`fin_t3f`'s exact stopping criticality `.0002`, `FINISHER_T3:176-192`).
- **`T4|improve` (`fin_t4d1.finish` `hw` mode, unchanged `impl_fcr1d`):**
  - Cached by `(pid, class_key)`, utility $-\ln(\max(0, F) + o_{\text{board}})$ with A9 residual threshold.
- **`T1pub|repair`, `T3|repair`, `T4|repair`:** **Zero finishing operator calls.**

#### C. Clean Returns $(G^+, D)$ (Zero Constants Set by Eye)

Let $w(c) = 0.3 + 0.7(41 - c)/40$ be `dopt/score.py`'s exact `S_40` arrival weight at counted call $c$.

1. **`T3|improve` — Equal-Footing Continuous-Basin Return (`#feas` and `#post`):**
   Let $C_0 = C(d_0)$ with start continuous utility $B_0 = B(C_0)$, `root_i` be the node created by sibling $i$'s `j = 0` reply, and $\mathcal{L}_i$ be the set of nodes descending from `root_i` (including `root_i`). If `j = 0` creates no node or $C(\text{root}_i) = C_0$, the rollout stops at $L_i = 1$ with $G^+_i = 0, D_i = 0$.
   - **Basin-discovery return $G^+_i \ge 0$ (NO raw-gain gate, single valuation per class):** Initialize $B^*_{c_0} = B_0$. Each distinct new class $C \ne C_0$ reached by at least one raw-feasible descendant $n_c \in \mathcal{L}_i$ carries its single window-wide continuous utility $B(C)$ at the **first** call $c_{\text{first}}(C) \in \{c_0 + 1, \dots, c_{\text{end}}\}$ ($c_{\text{end}} \le \min(40, c_0 + 4)$) where a raw-feasible lineage node in $C$ appears (so subsequent in-class `SET_RADIUS` trims never double-count $C$ from BFGS starting-point jitter). Walking calls $c \in \{c_0 + 1, \dots, c_{\text{end}}\}$ in order, whenever a newly landed class $C = C(n_c) \ne C_0$ with $c = c_{\text{first}}(C)$ satisfies $B(C) > B^*_{c-1} + 2\times 10^{-4}$, update $B^*_c = B(C)$ and credit:
     $$G^+_i = \mathbf{1}[C(\text{root}_i) \ne C_0]\sum_{c = c_0 + 1}^{c_{\text{end}}} \mathbf{1}\bigl[n_c \in \mathcal{L}_i,\ C(n_c) \ne C_0,\ c = c_{\text{first}}(C(n_c))\bigr]\, w(c)\,\max\!\bigl(0,\ B^*_c - B^*_{c-1}\bigr).$$
   - **Hand-off non-destruction $D_i \le 0$ (equal footing):** If the window's final raw-feasible incumbent $d_{\text{inc}, c_{\text{end}}} \in \mathcal{L}_i$ lies in a class $C_{\text{end}} \ne C_0$ with $B(C_{\text{end}}) < B_0 - 2\times 10^{-4}$, then $D_i = -w(c_{\text{drop}})\,\bigl(B_0 - B(C_{\text{end}})\bigr) < 0$ (with $c_{\text{drop}}$ the call of the end incumbent, `PATH_STAGE9_FCR1.md` fact 7); else $D_i = 0$.
   - *Why the early-stop condition (`raw_feasible & C != C_0 & raw < raw(d_0)`) pairs cleanly with no raw-gain gate:* Immediate raw-improving structural leaps finish at $L_i = 1$ (`w_row = 1.0`, peak speed weight); initially infeasible or raw-heavier structural leaps get up to `H = 4` calls to stabilize and trim radii below `raw(d_0)` (training every stabilization and radius-trim turn causally), while bold leaps that reach a raw-feasible lighter-$m_{\text{cont}}$ basin still slightly above `raw(d_0)` at call 4 still earn their full $G^+ > 0$ so `REMOVE_MEMBER` and `MOVE_JOINT` are never starved.

2. **`T1pub|repair` and `T3|repair` — Pure Verifiable Feasibility-Crossing Return (`fcr1x`, Unchanged Exact `S_40` Form):**
   Each trajectory $\tau_i$ runs up to $H_f$ counted calls (`6` on `T1pub|repair`, `2` on `T3|repair`) and stops immediately upon its first raw-feasible design $d_{\text{feas}, i}$ at call $c_{\text{feas}, i}$. Using Orchard's existing training-split `configs/q_table_fcr1.json` (`PATH_STAGE9_FCR1.md` facts 2–3, where `q_join = dopt.score.q_of ∈ [0.5, 1.0]` already incorporates `Q_FEAS = 0.5`):
   $$G^+(\tau_i) = \begin{cases} w(c_{\text{feas}, i})\, q_{\text{join}}\bigl(F(d_{\text{feas}, i})\bigr) & \text{if feasible at } c_{\text{feas}, i} \le \min(40, c_0 + H_f), \\[4pt] 0 & \text{otherwise (stays infeasible),} \end{cases} \qquad D(\tau_i) = 0.$$

3. **`T4|improve` and `T4|repair`:** Unchanged proven `impl_pkb1` / `impl_fcr1d` returns (`STAGE6_GEMINI.md` §2.2B).

#### D. Credit Assignment, Calibrated $K_c$, DAPO Dynamic Sampling, Symmetric Standardization, Active Replay, and KL-Invariant Loss

1. **Per-cell $K_c$ (exact Fisher-peak rule $K_c = \operatorname{clip}(\operatorname{round}(1/p_c - 1), 1, \lfloor N/2 \rfloor)$ on stored records; zero by eye):**
   - **`T1pub|repair`:** $p_c = 0.44$ (`FCR1_CAUSE.md` §4, 18-step mean crossing rate over `2,962` identical flat `H = 6` sessions) $\implies \operatorname{clip}(\operatorname{round}(1/0.44 - 1), 1, 4) = \operatorname{round}(1.27) = \mathbf{K_c = 1}$ **(exact Pass@1 RLOO)**. Eliminates `sloo(4)`'s collapse across the bottom 4 order statistics and aligns repair credit with Pass@1 every-seed reliability.
   - **`T3|improve` (update-1 self-calibrated and frozen, reusing `impl_exr1b`'s exact rule, `STAGE8_GEMINI.md` §2.3D.3):** Because equal-footing `m_cont` and `H = 4` change the positive-return rate relative to buggy Stage 9 (`.106` under `1.89×` inflation) and Stage 6 (`20/96 = .208` at `k = 3`), after update 1's rollout and `fin_t3f` valuation (before computing update-1 advantages or writing update-1 `progress.jsonl`), compute empirical $\hat{p}_{\text{T3}} = \text{mean}(\mathbf{1}[G^+_i > 0])$ over all valid fixed-pool `T3|improve` sessions (`96` sessions), set $K_{\text{T3|improve}} = \operatorname{clip}(\operatorname{round}(1 / \max(\hat{p}_{\text{T3}}, 10^{-6}) - 1), 1, 4)$, and freeze it in `k_table_cbr1.json` across updates `1..end` (keeping `progress.jsonl` units strictly stationary).
   - **`T4|improve`:** $p_c = 0.279$ (`PAGE_t4d1:321`) $\implies \mathbf{K_c = 3}$.
   - **`T3|repair`:** $p_c \ge 0.52$ (`PATH.md:553`; 30/30 held-out feasible) $\implies \mathbf{K_c = 1}$ (RLOO).
   - **`T4|repair`:** $p_c = 0.50$ (`PAGE_t4d1:321`) $\implies \mathbf{K_c = 1}$ (RLOO).

2. **Active-scheduled `ExGRPO` + `LUFFY` breakthrough replay (on `T3|improve` and `T1pub|repair`, reused from `impl_fcr1d`):**
   - Exact replay-before-filter ordering (`STAGE9_GEMINI.md` §3.3D.2–3): within each lead cell, learner slots split 50/50 between active replay draws from $\mathcal{E}_c$ (stratified by distinct `pid`, least-recently-replayed) and Go-Explore archive draws.
   - For each replay start $(s_0, \tau^*) \in \mathcal{E}_c$, roll out 8 fresh on-policy trajectories from $s_0$. If $g_{\text{on}} = \max_{i \in \text{vids}} G^+_i < G^+(\tau^*)$, inject $\tau^*$ (all `L*` turns with `w_row = 1/L*` on `T3|improve`; `j = 0` turn with `w_row = 1.0` on `T1pub|repair`) as the 9th member of the group **before** `sloo`/RLOO and DAPO filtering, trained with `LUFFY` policy shaping (`arXiv:2504.14945 §3.2`, $\gamma = 0.1$, `kl_mask = 0`):
     $$\mathcal{L}_{\text{replay}, t}(\theta) = -\frac{\pi_\theta(a_t | s_t)}{\pi_\theta(a_t | s_t) + 0.1}\, A_{\tau^*, j}.$$
   - If $g_{\text{on}} \ge G^+(\tau^*)$: do not inject; retire $s_0$ from $\mathcal{E}_c$ under §3.2.3's rule ($\operatorname{median}_{i \in \text{vids}} G^+_i \ge G^+(\tau^*)$ on `T3|improve`; additionally $\sum_{i \in \text{vids}} \mathbf{1}[G^+_i > 0] \ge n_{\text{valid}}/2$ on `T1pub|repair`); else if $g_{\text{on}} > G^+(\tau^*)$ with $D = 0$, replace $\tau^*$ in $\mathcal{E}_c$.

3. **Unbiased `max@K` (`sloo`) / Pass@1 `RLOO` Advantage, DAPO Dynamic Sampling, Symmetric `S_cell` Standardization, and `DAPO` Soft Overlong Term (reused from `adv.dopt_fcr1_advantages`):**
   - Valid trajectories `vids`: every trained turn in $\tau_i$ parsed cleanly with `L_think < 8,000`. If $n = |\text{vids}| < 2$, $A^{\text{ret}}_i = 0$.
   - Otherwise, with $K_{\text{eff}} = \min(K_c, n - 1)$:
     $$A^{\text{ret}}_i = A^{\text{pkpo}}_{n, K_{\text{eff}}}(G^+)_i + \frac{n}{n - 1}\bigl(D_i - \bar{D}_{\text{vids}}\bigr)$$
     (reducing identically to Pass@1 RLOO on `T1pub|repair`, `T3|repair`, and `T4|repair`).
   - **DAPO Dynamic Sampling (`arXiv:2503.14476 §3.2`):** If $\max_{i \in \text{vids}} |A^{\text{ret}}_i| \le 10^{-12}$, drop the start group from the training batch before adding `u - b^u` (kept in `progress.jsonl`).
   - **Symmetric per-cell standardization (`adv.dopt_fcr1_advantages`):** Using EMA ($\beta = 0.2$, `min_rows = 12`) of $S_{\text{cell}} = \text{p95} - \text{p5}$ over contrast rows and $S_{\text{ref}} = \operatorname{median}_{\text{cells}}(S_{\text{cell}})$:
     $$\tilde{A}^{\text{ret}}_i = \operatorname{clip}\!\left(\frac{A^{\text{ret}}_i}{\max(S_{\text{cell}},\, \epsilon)} \cdot S_{\text{ref}},\ -S_{\text{ref}},\ +S_{\text{ref}}\right),$$
     re-centered to zero-sum over `vids`. With both Stage 9 distortions gone (no `-1.27` `D` tail on `T3|improve`; `K = 1` RLOO restoring `S_T1pub|repair` from `.146` to `~0.75–0.90`), `T1pub|repair`, `T3|repair`, and `T4|repair` sit cleanly near `adv_mult ≈ 1.0`, while `T3|improve` is lifted cleanly to `S_ref` on truthful continuous-basin signal.
   - **DAPO soft overlong & validity term (`arXiv:2503.14476 §3.4, Eq. 13`):** Applied only inside active return-contrast groups, centered per depth (`0` for valid `L_think <= 6,400`, linear to `-0.1` on `(6,400, 8,000)`, `-0.1` for refused/malformed/truncated): $A_{i, j} = \tilde{A}^{\text{ret}}_i + (u_{i,j} - b^u_{i,j})$.

4. **KL-Invariant Combined Row-Weighted Token-Mean Loss (`losses.dopt_gpg_fcr1`, reused verbatim):**
   $$\mathcal{L}(\theta) = \frac{\sum_{i, j, t} w_{\text{row}}(i, j)\, m_{i, j, t}\,\Bigl[\mathcal{L}^{\text{PG}}_{i, j, t}(\theta; A_{i, j}) + \beta_{\text{KL}}\,\mathbf{1}[\text{on-policy}_{i}]\,\text{KL}_{i, j, t}(\theta)\Bigr]}{\sum_{i, j, t} w_{\text{row}}(i, j)\, m_{i, j, t}}, \qquad \beta_{\text{KL}} = 0.05.$$

---

### 3.4 Draw Over Families (`64` Starts per Update, `512` Trajectories)

Every quota follows directly from an installed Stage-6/8/9 record rule or the exact sum-to-64 residual (none by eye):

| Cell | Rollout & trained turns | Starts | Fixed / Replay / Archive (Learner) | $K_c$ | Stated rule on stored records |
|---|---|---:|---|---:|---|
| **`T3\|improve`** | Flat `8`, `H = 4` causal early-stop, all turns `j = 0..L_i-1` (`w_row = 1/L_i`), `fin_t3f` `m_cont` | **24** (lead) | `12 / 6 / 6` (7-regime ratchet); `#post 7 / #feas 17` (`share_post = .299`, `PATH.md:499`) | update-1 rule | Installed Stage-6/8/9 lead-improve size (`pkb1` Var A `24`, `STAGE6_GEMINI.md` §2.3) |
| **`T1pub\|repair`** | Flat `8`, `H = 6` early-stop, `j = 0` only (`w_row = 1.0`), pure crossing `w · q_join` | **20** (co-lead) | `10 / 5 / 5` (Paprika-UCB `vs\|pid\|names` archive) | **`1`** (RLOO) | Exact residual `64 - (24 + 7 + 8 + 5) = 20` (`<= 20` 64-CPU safe cap); `K = round(1/.44 - 1) = 1` (`FCR1_CAUSE.md` §4) |
| **`T3\|repair`** | Flat `8`, `k = 2` early-stop, `j = 0` only, pure crossing `w · q_join` | **7** | `4 / 0 / 3` (live learner) | `1` | Installed `rs1k` session match (`14 × 4 = 7 × 8`, `STAGE6_GEMINI.md` §2.3) |
| **`T4\|improve`** | Flat `8`, `k = 3`, `j = 0` only, `fin_t4d1` | **8** | `4 / 0 / 4` (live learner); `#post 4 / #sheets 2 / #bare 2` | `3` | Installed Stage-6 `#post`-floor min (`2 × ceil(12 / (8 × .463)) = 8`, `STAGE8_GEMINI.md` §2.4) |
| **`T4\|repair`** | Flat `8`, `k = 2`, `j = 0` only, `rs1k` | **5** | `3 / 0 / 2` (live learner) | `1` | Installed `rs1k` session match (`11 × 4 ≈ 5 × 8`, `STAGE6_GEMINI.md` §2.3) |
| **`T1pub\|improve`** | — | **0** | — | — | Three consecutive null/negative stages (`+.006, -.010, -.023`); converged `fin_fd` costs `1,465–1,893` calls |
| **`T2pub`** | — | **0** | — | — | Holds Criterion 1 at `+.058 (.027; .007)` vs `cs3` on `merged_fcr1g17`; `fin_t2cd` `ρ = .10`; held by `KL = 0.05` |
| **Total** | `512` trajectories (`~725` raw rows, `~550` active after DAPO drop) | **64** | 50/50 fixed / learner per cell | — | `<< 2,048` mini-batch (strictly 1 optimizer step/update) |

---

### 3.5 Stopping Rule

1. **Standing flat-progress rule (`progress_rule.py`, unchanged):** Window **`W = 6` updates** (`3,072` trajectories/window; first decision at `3W = 18` updates; stops when two consecutive window Welch $z$-scores are both $\le 1.0$).
   - Logged per-batch quantity (`mode: gpg_mix1_cbr1`): stratum-balanced mean over **ALL valid fresh on-policy trajectories of fixed-pool starts ONLY** (`source in ("initial", "base", "teacher")`; replay and archive starts excluded; zero-contrast fixed starts are NOT dropped from `progress.jsonl`) of $\hat{v}_i = \frac{n}{K_{\text{eff}}^2} s_i(G^+, K_{\text{eff}}) + D_i$ (reducing identically to $\bar{G}^+ + \bar{D}$ on all `K = 1` cells).
2. **Standing think-budget stop line (`PATH.md:24`):** `dopt/think_end/budget > 0.15` for two consecutive updates writes `STOP_REQUEST` and ends training.

---

### 3.6 Held-Out Target (`98s_evalcbr1_9b`, Reusing `98q` Evaluation Form Unchanged)

One GPU evaluation pass of Stage 10's stop checkpoint (`cbr1g<N>`) in unchanged `harness_rs1` (`40` counted calls, `3` seeds, all four families, no `HANDOFF()`):

- **Single primary held-out target:**
  - **Family:** **`T3`** (10 held-out frames × 3 seeds = 30 episodes)
  - **Part:** **`(b)`** (calls after both paired episodes are feasible plus the final term)
  - **Reading:** paired **raw `S_40` `(b)`** (mean with SE over problems and SE over seeds)
  - **Reference arm:** **`fcr1g17`** (Stage 10's actual start checkpoint, stored `98q` episodes on Orchard; `pkb1g18` only if the standing `.15` think-rate fallback applied)
- **Printed beside the primary target in the exact same single 4-family evaluation (zero extra GPU runs):**
  - **Full Criterion-1 table (`cbr1g<N> - cs3`)** across all four families (`T4` stage & raw, `T2pub`, `T3`, `T1pub`), each with `(a)/(b)`, SE over problems and SE over seeds;
  - **`T1pub` `(a)`, `(b)`, and total `S_40`** per circuit (`Fan_SMC`, `Peng_ACBC`, `Peng_IAC`, `Sau_CFCC`) with first-feasible calls vs `fcr1g17`, `pkb1g18`, `imp1g17`, and `cs3`;
  - Paired differences vs `fcr1g17` and vs `pkb1g18` on `T4`, `T2pub`, `T3`, and `T1pub`;
  - Held-out think-budget-reached rates across all four families (standing `.15` line).

---

## 4. Primary-Source Literature Basis (arXiv ID + Section Read)

| Component of `cbr1` | Primary source (arXiv ID + section) | Specific result relied upon |
|---|---|---|
| Continuous $\max_g@K$ (`sloo`) vs Pass@1 `RLOO` ($K = 1$) separation | Walder & Karkhanis (2025), *Pass@K Policy Optimization: Solving Harder Reinforcement Learning Problems*, **arXiv:2505.15201**, **Section 3 (Eq. 29 & 33)**; Chen et al. (2025), **arXiv:2508.10751**, **Sections 3 & 4**; Ahmadian et al. (2024), *Back to Basics: Revisiting REINFORCE Style Optimization for Learning from Human Feedback in LLMs*, **arXiv:2402.14740**, **Section 3 (RLOO)** | `sloo(K)` concentrates Fisher leverage at $p^* = 1/(K+1)$ for multi-basin discovery (`T3\|improve`, `T4\|improve`), while its bottom $K$ order statistics $g_{(1)},\dots,g_{(K)}$ carry identical advantage — proving why $K = 4$ collapses at $p = 0.44$ (`±0.0143` vs `±0.2857` on `4/8`, zero separation between failures and slower crossings on `5/8..7/8`) and why Pass@1 `RLOO` ($K = 1$) is required for reliable feasibility repair (`T1pub\|repair`, `T3\|repair`, `T4\|repair`). |
| Same-anchor step grouping (`j = 0`) vs episode-level trajectory grouping | Feng et al. (2025), *GiGPO: Group-in-Group Policy Optimization for LLM Agent Training*, **arXiv:2505.10978**, **Section 4.2** | Step-level comparison across siblings branching from the exact same state (`j = 0` on `T1pub\|repair`, `T3\|repair`, `T4`) avoids multi-turn smearing without a critic, while episode-level grouping trains coupled multi-turn structural leap + stabilization sequences (`T3\|improve`). |
| Coarse cell-indexed frontier archive & cell-selection prioritization (Go-Explore) | Ecoffet et al. (*Nature* 2021), *First Return, Then Explore*, **arXiv:2004.12919**, **Phase 1 (Archive & Exploration Loop)** | Coarse domain-meaningful cell keys (`(pid, has_topo, has_mat, has_off)` retaining best $m_{\text{cont}}$ per off-`d_0` regime on T3) prevent cell dilution, while performance-weighted cell selection (`pool.py` Paprika UCB on `T1pub\|repair` `vs\|pid\|names`) focuses exploration on learnable frontier cells. |
| Pure verifiable outcome reward on repair (no heuristic `ΔV` shaping) | DeepSeek-AI (2025), *DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning*, **arXiv:2501.12948**, **Section 2.2 (§§2.2.1–2.2.2)** | Rule-based verifiable outcome rewards prevent dense heuristic reward hacking (`0.5 ΔV` farming easy specs while leaving `Ts` violated). |
| Baldwinian inner continuous-optimizer credit (unrounded continuous optimum) | Petersen et al. (ICLR 2021), **arXiv:1912.04871**, **Section 3.2**; Setlur et al. (ICLR 2025), **arXiv:2410.08146**, **Sections 3 & 4**; Veviurko et al. (ICML 2024), **arXiv:2402.01361**, **Section 4**; Wu et al. (NeurIPS 2021), **arXiv:2111.03466**, **Section 3** | Outer structural choices must be credited by the inner continuous optimizer's true converged basin optimum ($m_{\text{cont}}(C)$ on symmetric footing for both $C_0$ and $C_{\text{new}}$), not by raw mass or write-out rounding artifacts. |
| Dynamic sampling (zero-contrast group drop) & soft overlong shaping | Yu et al. (2025), *DAPO: An Open-Source LLM Reinforcement Learning System at Scale*, **arXiv:2503.14476**, **Section 3.2 (Dynamic Sampling) & Section 3.4 (Eq. 13)** | Filtering zero-return-contrast groups removes zero-return `u`-only tokens; linear ramp over `L_cache = L_max / 5` (`[6,400, 8,000]`) curbs think-budget truncation smoothly. |
| Active-scheduled self-experience breakthrough replay & regularized policy shaping | Zhan et al. (ICLR 2026), *ExGRPO*, **arXiv:2510.02245**, **Sections 3 & 4**; Yan et al. (NeurIPS 2025), *LUFFY*, **arXiv:2504.14945**, **Section 3 (§§3.1–3.2)** | Median-beating self-replay with low-entropy tie-breaking, self-retirement, and $f(\pi_\theta) = \pi_\theta / (\pi_\theta + 0.1)$ shaping reinforces rare multi-turn T3 structural breakthroughs and hard `< 50%`-crossing `T1pub` repairs. |
| Token-mean loss, reference reset, cross-domain KL retention | Liu et al., *Dr. GRPO*, **arXiv:2503.20783**, **Section 3**; Liu et al., *ProRL*, **arXiv:2505.24864**, **Section 2.3.1**; Shenfeld et al., *RL's Razor*, **arXiv:2509.04259**, **Sections 4 & 5**; *Nemotron-Cascade*, **arXiv:2512.13607**, **Section 4.1.1** | `token-mean` removes length bias; hard-resetting $\pi_{\text{ref}}$ and AdamW to `merged_fcr1g17` with `KL = 0.05` holds `T4` (`+.081`) and `T2pub` (`+.058`) while closing `T3` and `T1pub`. |

---

## 5. Exact Reuse of Existing Orchard Parts vs. New Code / New Data

### Reused Directly (Zero Rewrite)
- **`impl_fcr1d` trainer & runtime core:** Flat `N = 8` rollout loop, `losses.dopt_gpg_fcr1` (KL-invariant `w_row = 1 / L_i` weighting via `rollout_is_weights`), `pool.py` `replay` / `_draw_replay` / `replay_update` + `trainer._exr1_step` + `losses.dopt_gpg_luffy` (including `impl_fcr1c`'s single-row `_exr1_save` and batched injection fix), `adv.dopt_fcr1_advantages` (`sloo` + Pass@1 `D` + DAPO zero-contrast drop + symmetric `S_cell` standardization + DAPO overlong ramp `[6,400, 8,000]`), `fcr1x` pure-crossing repair reward `w(c_feas) · q_join`, `pool.py` Paprika UCB sampler and `vs|pid|names` archive index, `progress_rule.py` (`W = 6`), `.15` think-budget stop, `REF_EARLY_ALL = False`, `FSDP_WARM_ROWS = 4`, `disable_log_stats: false`, `ppo_mini_batch_size = 256` prompts (`2,048` rows), `token-mean` FSDP2 update (`KL = 0.05` `low_var_kl`), per-update checkpoint + Drive backup.
- **`impl_exr1b` helper:** Update-1 self-calibration & freeze of $K_c$ from fixed-pool $\hat{p}_c$ (`STAGE8_GEMINI.md` §2.3D.3).
- **Operators, tables, and pools:** `fin_t3f` (`radii-only`, `t3val.py` + `fin_cache_t3` with 2,101 existing finishes), `fin_t4d1` (`t4val.py`), `configs/q_table_fcr1.json`, `pool_pkb1` (`10,758` prefixes read-only), and `merged_fcr1g17` (`fcr1g17` merged on `merged_pkb1g18`).
- **Held-out measurement stage (`98q` form):** Reused verbatim as `98s_evalcbr1_9b`.

### New Code (~140 LOC delta on `impl_fcr1d`)
1. **Equal-footing continuous T3 valuation (`pkval.py` / `t3val.py`, ~30 LOC):** Add `pkval.cbr1_t3_value` reading `fin_t3f`'s unrounded continuous feasible end-point mass `m_cont` (before `to_format`) from `fin_cache_t3` / `fin_t3f`, applying symmetric `B(C) = -min(raw_min(C), m_cont(C)) / s_P` identically to both $C_0$ and $C_{\text{new}}$ with `2e-4` step tolerance.
2. **Causal early-stop multi-turn `T3|improve` & `j = 0` `T1pub|repair` dispatch (`agent_loop.py` / `harness_worker.py`, ~40 LOC):** Set `T3|improve` to `H = 4` stopping immediately at `L_i = 1` if `j = 0` creates no node or `C(root_i) == C_0`, else upon the first raw-feasible lineage node $n_c \in \mathcal{L}_i$ with `C(n_c) != C_0` and `raw(n_c) < raw(d_0)`, emitting all executed turns `j = 0..L_i - 1` with `w_row = 1 / L_i` into `dopt_gpg_fcr1` and multi-turn `E_c` replay; switch `T1pub|repair` to emit `j = 0` only (`w_row = 1.0`) and hard-start (`median(G+) == 0`) `j = 0` `E_c` replay while retaining `H = 6` early-stop rollouts and intermediate-state harvesting into `vs|pid|names`.
3. **7-regime off-`d_0` T3 archive ratchet & Paprika-UCB `T1pub|repair` archive sampling (`pool.py`, ~45 LOC):** Replace T3's exact-class archive key with `(pid, has_topo, has_mat, has_off)` (excluding `(0, 0, 0)`), keeping lowest-`m_cont` `feas` and lowest-`V` `post` prefixes (`>= 4` calls left) per regime; connect `pool.py`'s existing Paprika UCB cell scorer to `T1pub|repair`'s `vs|pid|names` archive slots.
4. **Update-1 $K_{\text{T3|improve}}$ self-calibration, `K_T1pub|repair = 1`, and stage config (`adv.py`, `configs/b1_9b_cbr1.yaml`, `98r_cbr1_9b.sh`, `98s_evalcbr1_9b.sh`, ~25 LOC + YAML):** Port `impl_exr1b`'s update-1 `K_c` calibration for `T3|improve` (`k_table_cbr1.json`), set `K_T1pub|repair = 1`, start from `merged_fcr1g17`, draw `24 / 20 / 7 / 8 / 5 / 0 / 0`, `mode: gpg_mix1_cbr1`.

### New Data (CPU-Only Prep, ~1–2 min, $0 API Cost, 0 Offline GPU Runs)
- **Step-0 T3 7-regime archive warm-seed (`cbr1_prep/seed_t3_archive.py`):** Scans stored `split == "train"` Baldwinian actor session logs already on Orchard (`$R9/{pkb1,exr1,fcr1}/rollouts_gpg/step*/*.jsonl`) and populates the initial off-`d_0` `(pid, has_topo, has_mat, has_off)` `feas` and `post` archive slots ($\ge 4$ calls remaining) using continuous `m_cont` from `fin_cache_t3` (running `fin_t3f` only on uncached train designs). Fixed `pool_pkb1` is untouched, so `progress.jsonl` stays strictly on the fixed pool.

### Expected Orchard Wall Time (4×H100, 64 CPUs, inheriting `impl_fcr1d`)
- **Rollout:** Early-stopping `T3|improve` at `L_i = 1` on `C(root) == C_0` saves ~40–50% of T3 generation turns (offsetting `H = 4` on active structural leaps); `T1pub|repair` keeps `H = 6` early-stop (~830 ngspice calls, fully overlapped with vLLM) -> **`~21–24 min`**.
- **Reference pass + actor update:** Active kept rows drop from Stage 9's `~645` (and `1,707` raw) to `~550` (`~725` raw) because `T1pub|repair` trains `j = 0` only -> ref pass `~3 min` + actor update `~13 min` + sync/ckpt `~0.5 min`.
- **Total step time:** **`~38–41 min/update`** (faster than `impl_fcr1d`'s measured `46 min/update`; `18` updates $\approx 11.5\text{–}12.3\text{ h}$).

### Recorded Limits (For the Coordinator's Quality Gate)
- On `T3|improve`, keeping no raw-gain gate pays feasible lighter-$m_{\text{cont}}$ structural classes even when raw mass is still slightly above `d_0` at call 4; the `raw < raw(d_0)` early-stop trains initial radius trimming inside `H = 4`, and held-out raw `S_40` `(b)` relies on that plus the policy's existing `SET_RADIUS` rate over the remaining episode calls.
- On `T1pub|repair`, training `j = 0` only over `H = 6` rollouts eliminates multi-turn smearing and relies on the `vs|pid|names` Go-Explore archive to turn downstream repair states into `j = 0` anchor starts; `T1pub` also has only 4 held-out circuits (`Sau_CFCC` binary feasibility induces wide `se_seed`), so passing Criterion 1 requires faster, reliable feasibility across `Peng_ACBC`, `Fan_SMC`, and `Sau_CFCC`.
- `T2pub` (`0` starts) relies on `KL = 0.05` anchored to `merged_fcr1g17` to preserve its `+.058 (.027; .007)` Criterion-1 lead.
- Multiple coordinated fixes land in one Stage-10 run (equal-footing `m_cont`, `H = 4` causal multi-turn `T3|improve`, 7-regime T3 archive ratchet, `T1pub|repair` `K = 1` + `j = 0` + UCB archive); under the standing one-run, one-reading rule, their separate contributions are not measured within Stage 10.

---

## Coordinator gate (12-21)

Accepted for build, with these amendments (checked against the records):
- **Start:** merged_fcr1g17 follows PATH.md's start rule: stage 9's own target reading is +.001 (not negative), and held-out think-budget rates are T1pub .054, T2pub .005, T3 .074, T4 .084 (all <= .15; `fcr1_eval/tables/think_*.txt`).
- **T3 valuation:** m_cont (unrounded fin_t3f end point) is the footing the T3 lines are scored on (`DONE_GEMINI.md` §A.1: "scored on unrounded env.solve output, matching fin_t3f"). Both C_0 and C_new use B(C) = -min(raw_min(C), m_cont(C)) / s_P.
- **Struck rationale:** the cross-stage claim "every K = 1 repair stage moved T1pub (a) positively, every K = 4 stage regressed" is not evidence (different stages, starts and references) and is not part of the method's basis. K_T1pub|repair = 1 stands on the stage-8/9 rule K_c = clip(round(1/p_c - 1), 1, N/2) applied to the stored p = .44 (`FCR1_CAUSE.md` §4).
- Wall-time and scale figures in §3 and §5 are estimates; the build compares the first update's phase times with the hardware floor (infra rule 8).
