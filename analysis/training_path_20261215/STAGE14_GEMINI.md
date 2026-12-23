# Stage 14 Method (`gpk1`): Guided-Sibling Mixed-Policy Pass@K RL with `9B`-Native Concise Bridges on `T4` + `T1pub`

Scope: method and data only. Start: `merged_fcr1g17`. Hardware: Orchard `4×H100-80GB`, `drc` `1×RTX PRO 6000 96GB`, CPUs for simulators. No paid API. Student prompt, action set, 40-call budget, and 8,000-token think budget are unchanged.

---

## 1. What Stages 0–13 Together Say About Why Gains Stopped After Stage 6

Across thirteen stages on one lineage, every held-out gain larger than its standard error occurred in **Stages 0–6** (plus `fcr1`'s unscheduled side gain on `T2pub`):

| Stage | Method | Target & Held-Out Reading vs Start | Held-Out Think Rate | What Moved vs What Stalled |
|---|---|---|---|---|
| **0 `cs3`** | SFT (Flash) | T3 `.633`, T4 `.597` (`.616` stg), T2 `.694`, T1 `.371` | `.006–.077` | Learned simulator contract across all 4 families |
| **1 `lab27s8`** | SFT (11,416 rows) | T1 `(a) −.005 (.065)` | low | Side gains T4 `+.023`, T3 `+.029`, T2 `.694→.714`; flat on own T1 target |
| **2 `rs1k2`** | Flat RL, KL `.05` | **T1 `(a) +.024 (.009/.014)`**; side **T4 `+.047 (.025)`** | `.018–.088` | Clean 2-call crossing signal, KL `.05`, flat short windows |
| **3 `t4d1p`** | Flat `j=0` RL, KL `.05` | T4 `+.017 (.015)` (`t4d1c` `+.052 (.028)`); **line T4 `.709` (`+.092 (.025)` vs `cs3`)** | `.005–.105` | Dedicated T4, converged `fin_t4d1`, 36–38 updates; T2 `−.024` (0 starts) |
| **4 `rs1k3`** | Flat RL, KL `.05` | T1 `(a) +.007 (.039)` | low | Only 1/4 circuits had headroom (`Peng_ACBC +.100`, `Fan_SMC −.089`) |
| **5 `imp1`** | Flat RL, KL `.05` | T1 `(b) +.006 (.008)`; **line T1 `.494` (`+.123 (.045/.012)` vs `cs3`, 4/0)**, T2 `.722` | `.003–.082` | `L_20` noisy on `(b)`, yet 103 T1 starts lifted T1 `(a)` and total to lineage peak |
| **6 `pkb1`** | Flat `j=0` `PKPO` RL | **T4 `(b) +.031 (.013/.009)`** (`imp1→pkb1` `.668→.687` stg); T3 `+.019`, T2 `−.001` | `.005–.104` | Last own-target win: `j=0`, converged `fin_t4d1`, `K=3 sloo`, `mean |A| ≈ .024` |
| **7 `txr1`** | 6-turn tree RL | T1 `(b) −.023 (.026)`, total `−.103 (.042/.084)` | `.008–.101` | `op1p` paid 59% in-valley polish; repair paid 63% ΣG short of feasibility |
| **8 `exr1`** | 4-turn tree RL + replay | T3 `(b) −.001 (.017)` | low | Finish noise (`ρ = .26/.10`, 40% T3 finish = start); return diluted to 1/5 of `|A|` |
| **9 `fcr1`** | Flat RL + replay | T3 `(b) +.001 (.017)`; side **T2 `+.031 (.015/.014)` → `.752`**; T1 `−.080` | `.005–.084` | Asymmetric `to_format` (`1.89×`) booked 284/287 real T3 gains as `D = −1.27` |
| **10 `cbr1`** | All-turn RL (`H=4`) | T3 `(b) +.007 (.011)`, T2 `−.055`, T4 `−.029` | **died u7 `.15`** | 95.6% T3 gains `<.05`, `.02` clip equalized `.02` & `.27`; `adv_mult` `31–47×` |
| **11 `mfr1`** | Causal-turn RL | T3 `(b) −.006 (.011)`, T4 `−.081`, T2 `−.033` | **died u7 `.15`** | Paid offset+mat (`.96`), net-penalized member-set (`.05`); `14×` scale + 41% `u` |
| **12 `cbd1`** | Offline DPO+LUFFY | T4 fin `−.019 (.021)`, **T2 `−.138 (.023)`**, T3 `−.030`, T1 `−.056` | `.018–.111` | Condenser voice rejected (0% `"I commit to"`), bullets `3.5–9×`, neg DPO margin |
| **13 `sgo1`/`L`** | Token OPD (`27B→9B`) | **died u4–5 on `.15` think** (`.076→.217→.189`); eval pending | **died u4–5** | `27B` `<think>` probs pushed `digits`/`=`/`Let`/`So` up, `Hmm`/`Alternatively`/`OK` down; repeats `5×`, forecasts `2×`, same `3.0` moves; spread to anchors |

Four structural causes explain why gains stopped after Stage 6:

1. **Four consecutive RL stages (Stages 8–11) targeted `T3 (b)`, where finished headroom is already saturated and the raw region gap lies outside support.** On held-out `T3`, `fcr1g17` already finishes to `q_40 = .957 (.013/.005)` (`1.043×` best-known median mass), **beating `base 27B` (`.950`)** and sitting within `.016` of the 763B paid teacher (`.973`, `BASELINES_C2.md`). Meanwhile, closing the raw `1.56×` gap requires member deletion (`0–28%` fewer members, `FCR1_CAUSE.md §3`), which neither 9B RL (`mfr1`: `.05` of positive weight, net penalized) nor even `27B` beam search (`CBD1_S1_MOVES.md`: `.059` of winners, member ratio `.997`) consistently wins on. At the same time, **no RL stage after Stage 6 ever led with `T4`**, even though `T4` holds the largest verified gap in the project (`base 27B − fcr1g17 = +.104` raw `S_40`, `+.081 (.029/.011)` finished `q_40`, `.083` vs `.186` refusals), and `T1pub` fell from `.494` (`imp1g17`) to `.377` (`fcr1g17`, `9/12` vs `27B`'s `11/12` feasible).
2. **Every RL stage in Stages 7–11 carried a measured reward, scale, or multi-turn defect that Stages 2, 3, and 6 did not have.** Every working RL stage used **flat `j = 0` (or 2-call) credit**, a **monotone converged signal**, and **small RL-scale advantages (`mean |A| ≈ .024–.05`, `1:1` with `β_KL = .05`)**, staying at `.018–.105` think-budget rate across 18–38 updates. Stages 7–11 introduced: noisy/in-valley operators (`txr1` 59% continuous polish, 63% infeasible ΔV; `exr1` `ρ = .26/.10`), asymmetric `to_format` valuation (`fcr1` `1.89×` → `D = −1.27` on 284/287 raw gains), multi-turn tree dilution (`exr1` return = 1/5 of `|A|`), and huge unclipped/clipped variance amplification (`cbr1` `31–47×`, `mfr1` `14×` + `41%` weight on `u = −σ_ref`), which pushed update magnitudes `5–10×` past the `β_KL = .05` trust region and drove `cbr1` and `mfr1` over `.15` think-budget in 7 updates.
3. **Stages 12 and 13 proved that importing `27B` through `<think>` text or `<think>` token probabilities breaks `9B` and spreads to other families.**
   - *Offline rewritten `<think>` (`cbd1`, Stage 12):* `9B` never adopted the condenser voice (`0%` `"I commit to"`), asymmetric `LUFFY (.11) + DPO (.05)` vs `DPO (−.05)` over `.23` 4-gram overlap drove `S− > S+` (negative DPO margin updates 2–19), bullets exploded `3.5–9×`, and `T2pub` (with diluted anchor KL `≤ .0106`) collapsed `−.138` (`step size .41×`).
   - *On-policy token-level `<think>` OPD (`sgo1`/`sgo1L`, Stage 13, `SGO1_CAUSE.md`):* Even with stop-decoupling (`∂L_OPD/∂ℓ_</think> ≡ 0`), a `3,400×` stop-KL lock (`p_stop` shift `≤ 3.3e-5`), a CRISP length prompt on `27B`, family centering `b_f`, and a PI length controller at ceiling `λ = .5`, **`27B`'s token probabilities on `9B`'s `<think>` tokens (`~96%` of OPD weight) still pushed domain-general calculation tokens (`"."`, digits, `"="`, `"Let"`, `"So"`) UP and deliberation/wrap-up tokens (`"Hmm"`, `"Alternatively"`, `"Options"`, `"If"`, `"could"`, `"OK"`, `"Call"`) DOWN.** Calculation lines rose `23.5→35.0` (T4) and `29.9→42.1` (T1pub), repeated quantities rose `4.5–5×` (`.23→1.05`, `.30→1.56`), solver forecasts rose `1.7–1.8×` (`2.2→4.0`, `7.0→11.7`), while distinct candidate moves stayed flat (`2.95→3.01`, `3.03→3.00`, falling per 1k tokens). Because `p_stop` was pinned conditional on content, adding calculation loops lengthened the hitting time to `</think>` past `.15` in 4–5 updates, and because digits/`=`/`Hmm`/`OK` are shared across all families (with anchor token KL having zero stop leverage against an OPD norm `~10×` RL scale), anchors drifted as much as targets (`KL .0054/.0048` vs `.0058/.0061`).
4. **Pure on-policy RL on `T4` and `T1pub` faces a support ceiling on hard states, while `9B` never received `27B`'s verified moves in `9B`'s own concise voice.** On `T4`, pure RL plateaued at `.687–.709` stage (`t4d1p` 36 upd, `pkb1` 18 upd) — still `~.10` below `27B` (`.782` raw / `.876` fin), with `.186` vs `.083` refusals (`67%` refused before feasibility, `MFR1_CAUSE.md §2`) and fewer sheet-configuration changes (`27B` winners change sheet config in `.44` and class in `.89`, `CBD1_S1_MOVES.md §5`). On `T1pub`, `fcr1` crossing share stayed flat over 17 updates (`FCR1_CAUSE.md §4`) and `Sau_CFCC` stayed `0/3` feasible where `27B` reaches `11/12` feasible.

**What the records support vs. do not separate:**
- **Supported by stored records:** (1) `T3` finished `q_40` is saturated at `.957 > 27B .950`, whereas `T4` (`+.104` raw / `+.081` fin) and `T1pub` (`+.094` raw / `11/12` vs `9/12` feas) carry large verified headroom; (2) the specific signal/loss defects in Stages 7, 8, 9, 10, 11, and 12 are directly measured in their `*_CAUSE.md` files; (3) in Stage 13, `p_stop` did not move (`≤ 3.3e-5`), calculation lines, repeats, and forecasts rose sharply without increasing distinct moves, `sgo1L`'s OPD pushed digits/`=`/`Let` up and `Hmm`/`Alternatively`/`OK` down, longest rows received `g_eff = 0`, and anchors drifted to the same token KL as targets (`SGO1_CAUSE.md`).
- **Not separated by stored records:** (1) Exact causal attribution in Stage 13 between `27B`'s `<think>` token push, the `presence_penalty = 1.5` rollout–loss mismatch, and `sgo1L`'s length term reinforcing closed `4–6k`-token replies (no counterfactual run exists; `SGO1_CAUSE.md` Item 4); (2) the exact mechanism behind the `j ≥ 1` think-budget rise in `cbr1`/`mfr1` despite negative `cov(A, length)` on trained rows (`CBR1_CAUSE.md §3`); (3) how much of `fcr1g17`'s `T1pub` drop (`−.080`, `SE_seed = .082`) and `mfr1`'s `T4` drop (`0108` `0/3` vs `3/3`) was weight drift vs seed variance on single hard episodes (`FCR1_CAUSE.md §4`, `MFR1_CAUSE.md §2`); (4) how `fcr1g17` gained `+.031` on `T2pub` with `0` `T2pub` starts; (5) Stage 13 `sgo1L` update 5's held-out score (currently running).

---

## 2. Seven Distinct Directions Evaluated

1. **Lineage Checkpoint Merging (`imp1g17` + `fcr1g17`, or `+ t4d1p`, via Linear Soup / `TIES-Merging`, `arXiv:2203.05482`, `2306.01708`).**
   Combine `imp1g17` (`T1pub .494`) and `fcr1g17` (`T2pub .752`, `T4 .678`, `T3 .656`), which sit on the same LoRA merge chain (`fcr1g17 = imp1g17 + Δ_pkb1 + Δ_fcr1`), in 2 min on CPU.
   - *Strongest evidence:* Zero GPU cost, zero think-budget risk (both parents sit at `.003–.084` held-out), zero calculation/forecast drift, and directly recovers part of Stage 5's `.494` `T1pub` peak (`+.123` vs `cs3`).
   - *Strongest objection:* Strictly interpolative — cannot lift `T4` above `.678–.709`, leaving the entire `+.081 (.029)` Criterion-2 finished gap to `base 27B` (`.876`) and `teacher` (`.875`) unclosed; against `fcr1g17`, `T4` and `T2pub` are expected flat or slightly negative while half-gap `T1pub` recovery (`~.06`) sits below `SE_seed = .082`.

2. **Pure On-Policy Flat `j = 0` Pass@K RL on `T4` + `T1pub` with `27B`-Tree State Resets (`Go-Explore` / `R3` Reverse Curriculum, `arXiv:2004.12919`, `2402.05808`).**
   Never use any `27B` tokens or probabilities; use the ~455+ stored `27B` trees strictly as intermediate reset states (`1–3` steps from deep basins or crossings) and run clean flat `j = 0` `PKPO` RL at `pkb1` scale with un-diluted `T2pub`/`T3` anchors.
   - *Strongest evidence:* Exact unit of credit that actually won in Stages 3 (`+.052`, line `+.092`) and 6 (`+.031`, think `.024–.083`), 100% pure RL (`12-02`), and completely immune to Stage 12/13 prose or OPD contamination.
   - *Strongest objection:* On hard bottleneck states (`T4` whole-board spacing refusals like `0108`, deep multi-sheet re-layouts, `Sau_CFCC`) where `0/8` unconditioned `9B` siblings succeed, pure on-policy RL gets zero contrast and stays near the lineage's prior pure-RL plateau (`.687–.709` stage on `T4`, flat crossing share in Stage 9 `T1pub|repair`), leaving expected gain near `1× SE_prob`.

3. **Action-Only `27B` Distillation (Post-`</think>` OPD or Verified-Action `LUFFY` Only, Zero Teacher Signal on `<think>`).**
   Apply `27B` log-probs or `LUFFY` strictly to post-`</think>` `PARENT`/`ACTION` tokens while leaving `<think>` untouched or pure-RL only.
   - *Strongest evidence:* Directly targets where `27B`'s measured advantage lives (`.083` vs `.186` refusals, `.44` sheet-config / `.89` class moves) while eliminating `27B`'s `<think>` token push entirely.
   - *Strongest objection:* Decouples `ACTION` from `<think>` — at held-out test time `9B` generates its own unaligned `<think>` first and either contradicts it or learns to ignore `<think>` (violating `11-25` real physical reasoning and harming unseen-problem transfer on EngiBench); on-policy action OPD also yields zero positive lift whenever `9B` fails to sample `27B`'s legal layout.

4. **Privileged-Hindsight On-Policy Self-Distillation (`SDPO` / `OPSD`, `9B` Itself as Teacher Conditioned on Simulator Feedback + `27B` Verified Outcome).**
   Replace `27B` with frozen `fcr1g17` conditioned on a training-only privileged prompt containing the simulator's refusal/violation feedback and `27B`'s verified move, scoring `9B`'s unconditioned rollouts via reverse-KL.
   - *Strongest evidence:* Teacher and student share the exact same `9B` weights, concise voice, and `2,759–3,498`-token length distribution — removing `27B`'s `5,610–8,000`-token length mismatch while retaining dense per-token credit.
   - *Strongest objection:* On unconditioned failed rollouts where `9B` never samples `a_k^*`, reverse-KL only suppresses `9B`'s wrong attempt without placing positive mass on the legal layout; worse, a hindsight teacher that already sees `a_k^*` in its prompt penalizes exploratory deliberation (`"Hmm"`, `"Alternatively"`, `"Options"`) just as `27B` did in `SGO1_CAUSE.md`.

5. **Length-Compressed Fast-Probe RL (Shorter `<think>` Budget Shaping, e.g. `ThinkPrune` / `L1`-Style RL).**
   Actively reward concise `≤ 1,500–2,000`-token winning replies so `9B` stops running mental solver simulations (`SGO1_CAUSE.md` Item 5 showed `1,293–2,554`-token `u1` replies were more accurate than `4,408–6,999`-token `u5/u6` replies) and trains `2×` more updates per wall-hour.
   - *Strongest evidence:* Directly eliminates `.15` think-budget risk and cuts calculation/forecast bloat while speeding up vLLM rollouts.
   - *Strongest objection:* Short thinking alone does not supply missing `T4` sheet layouts or `T1pub` crossings (`cs3` already averaged `1,952` think tokens on `T1pub` yet scored `.371` / `.597`, far below `fcr1g17` and `27B`), and the 40-call budget is fixed, so compressing thought without injecting better moves hits the same support ceiling.

6. **Offline Concise `9B`-Native `STaR` SFT / `ReST^EM` (`arXiv:2203.14465`, `2312.06585`) Followed by Pure RL.**
   Have `fcr1g17` self-rationalize `27B`'s verified actions into concise `9B`-native `<think>` traces (`≤ 3,200` tokens), then run 1 epoch of KL-anchored SFT (`lr = 1e-5`) with zero online rollouts.
   - *Strongest evidence:* Fast (`~2 h` on Orchard), replaces Stage 12's condenser and Stage 13's `27B` token probabilities with `9B`'s own concise voice.
   - *Strongest objection:* Every purely offline supervised round after `cs3` (`lab27` steps 6–8, `scr1/scr2`, `Rationale SFT`, `cbd1`) was null or negative on its target; pure SFT has an unbounded `1/π` gradient pole on low-probability action coordinates (overwriting `T2pub .752` and `T3 .957`) and provides zero live simulator negatives against `9B`'s `.186` refusals and `Ts` loops.

7. **Online Guided-Sibling Mixed-Policy Pass@K RL with `9B`-Native Concise Bridges (`gpk1`, `LUFFY` + `STaR` + `PKPO` + `Go-Explore`) — CHOSEN.**
   Run flat `j = 0` `PKPO` RL on `T4` + `T1pub` (exact working Stage-3/6 credit unit, normalized to `pkb1` scale `σ_target = 0.05` with un-diluted `T2pub`/`T3` anchors). On training states from the ~455+ stored `27B` trees (Stream 1 + Stream 2 from `9B`'s own states), roll out `6` unconditioned `9B` siblings in the real simulator; **whenever none of the `6` unconditioned siblings matches `27B`'s verified return**, inject `1–2` pre-verified, concise **`9B`-native** guided siblings `y_g = (z_g, a_k^*)` (`|z_g| ≤ 3,200`, `forecast_spans` masked, `repeats ≤ 1`, `bullets ≤ 15`, causally verified on unmodified `x`) into the **same advantage group** via peak-normalized bounded `LUFFY` shaping $\phi_{0.1}(\pi) = 4\pi/(\pi + 0.1)$ — automatically turning off and retiring each state into **100% pure on-policy RL** as soon as `9B`'s unconditioned rollouts match `27B`.
   - *Strongest evidence:* Breaks pure RL's zero-contrast support ceiling on `T4` and `T1pub` using `~2,050–2,850` already-stored simulator-verified `27B` winning moves, while training **100% on `9B`'s own concise voice** (`zero 27B token probabilities`, `zero condenser prose`, `zero forecast gradient`), keeping `pkb1`'s exact proven `j = 0` trust-region scale (`0.05`), and enforcing online simulator verification on every update.
   - *Strongest objection:* Relies on `fcr1g17` being able to generate causally forward-entailing concise `z_g` for `27B`'s hardest multi-part moves; if `z_g` exhibits post-hoc rationalization style on exact coordinates or admits `< 50%` of the hardest `27B` turns, held-out transfer shrinks toward pure RL. (Addressed directly by the 6-gate unmodified-prompt causal-entailment + native-likelihood filter in §3.2 and live 6-sibling online simulator verification on every update.)

---

## 3. Full Specification of Stage 14 (`gpk1`)

### 3.1 Start Weights, Adapter, Optimizer, and Fixed Contract

- **Start checkpoint (`π_ref`):** `$R9/merged_fcr1g17` (SHA1-verified on Orchard; held-out think-budget rates `.054 / .005 / .074 / .084`; already clears Criterion 1 on `T4 +.081 (.023/.031)` and `T2pub +.058 (.027/.007)`, and beats `base 27B` on `T3` finished `q_40 = .957` vs `.950`; stored `98q` held-out episodes exist for exact paired reading).
- **Adapter & optimizer:** Fresh LoRA (`r = 64, alpha = 128`, all 248 attention/MLP linear modules) on `merged_fcr1g17`; fresh AdamW (`lr = 1e-5`, betas `[0.9, 0.95]`, `grad_clip = 1.0`, `bypass_mode: true`, strictly **1 optimizer step/update** via `ppo_mini_batch_size = 256` prompts `>> 64 + 32` prompts).
- **Frozen teacher model during RL:** **None.** `base Qwen3.8-27B` is **never loaded** during training; only its already-stored simulator-verified tree actions `(x(s_k), a_k^*, R_T(s_k))` enter the offline bridge builder.
- **Environment & prompt contract:** Unchanged `harness_rs1` (commit `55159df`, format-v2 prompt, `think_budget = 8,000`, `answer_cap = 1,024`, `k_recent = 3`, `B = 40` calls; zero new actions, zero element hints, zero witness reads). All data is strictly `split == "train"`.

### 3.2 Data Construction and Exact Counts (Three Pools, `$0.00` API Cost)

#### A. Raw Extraction of Verified `27B` Causal Winning Moves (CPU, `~5 min`, reusing `sgo1_prep/build_sgo_pools.py`)
Scan all stored `split == "train"` `27B` finisher-valued search trees on **`T4`** and **`T1pub`** already on disk:
- **Stream-1 `T4` (`88` boards: `47` improve + `41` repair):** `~900–1,050` causal winning turns (`~95` repair + `~850` improve).
- **Stream-1 `T1pub` (`27` roots across all `9` training circuits):** `~400–600` causal winning turns.
- **Stream-2 `T4` & `T1pub` (`~340+` roots started from `fcr1g17`'s own training states: `~200` Orchard + `~140` drc, plus any roots finished before build freeze):** `~400–650` `T4` causal turns + `~350–550` `T1pub` causal turns.
- **Total extracted candidate turns:** **`~2,050–2,850` turns** (`~1,300–1,700` `T4` + `~750–1,150` `T1pub`).

**Deterministic turn admission rule (identical across all 4 cells):** Admit state-action pair `(x(s_k), a_k^*, R_T(s_k))` from a stored `27B` winning branch **iff**:
1. Horizon-matched verified return $R_T(s_k) > 0$ and $D_T(s_k) = 0$ within exact cell horizon $H_f$ (`4` calls on `T4|improve`, `T4|repair`, `T1pub|improve` — matching Stream-1's exact `H = 4` T4 horizon so `100%` of `22/22` repair `design0` roots enter; `6` calls on `T1pub|repair`) under the exact same simulator/finisher used in RL:
   - `T4|improve`: `fin_t4d1` (`hw` mode) utility gain above A9 residual with class change `C(root) != C_0`;
   - `T4|repair` & `T1pub|repair`: pure raw-feasibility crossing `fcr1x` ($R_T(s_k) = w(c_{\text{feas}}^T)\,q_{\text{join}} > 0$);
   - `T1pub|improve`: `op1p` (`t1tree.value`, `M` fixed) gain $O(d_{\text{end}}) > O(d_0)$ with raw incumbent gain $F(d_{\text{end}}) > F(d_0)$ **and** structural `j = 0` gate (`M(root) != M(d_0)` or `>= 2` distinct parameters changed in `a_k^*`, strictly excluding single-parameter continuous polish);
2. `s_k` lies on the **DAG-ancestor chain** $\mathcal{A}(d^*)$ or $\mathcal{A}(d_{\text{feas}})$ of the credited node, and `a_k^*` is clean (not refused, not malformed, not revisit). `no_gain` stages and losing branches are never admitted. Store `a_k^*` strictly in canonical `harness_rs1` decision format (`PARENT: #{parent_id}\nACTION: {verb_or_bundle}`), stripping any post-`</think>` `27B` prose.

#### B. Pre-Training `9B`-Native Concise Bridge Library (`gpk1_prep/build_bridges.py`, `~2.0–2.3 h` on Orchard `4×H100` or `~7–8 h` on `drc` GPU 4)
For each extracted `(x(s_k), a_k^*, R_T(s_k))`, **`27B`'s `<think>` prose is discarded completely**. Instead, frozen **`merged_fcr1g17`** generates:
- `1` unguided baseline reply `z_uncond` on unmodified `x(s_k)` (reusing the stored `fcr1g17` reply on Stream-2 roots);
- `m = 4` candidate concise physical traces `z_g^{(1..4)}` (`T = 0.8`, `top_p = 0.95`, `presence_penalty = 0.0`, `max_think = 3,200` tokens) using a temporary training-only generation suffix appended to `x(s_k)` (stripped completely before saving `x(s_k)`!) that supplies **only** the verified `PARENT`/`ACTION` string `a_k^*` and instructs `fcr1g17` to diagnose the active physical bottleneck from the design table (clearances, thermal margins, spreader costs, circuit specs) in under `3,200` tokens without numerical solver forecasts and without referring to any external hint.

Each candidate is assembled as `y_g = "<think>\n" + z_g + "\n</think>\n" + a_k^*` (always pairing `z_g` with the exact simulator-verified `a_k^*`), tokenized with `tokenizer_9B`, scored on the **unmodified, hint-free `harness_rs1` prompt `x(s_k)`** under frozen `merged_fcr1g17` (`π_ref`), and admitted **iff** all six deterministic data filters hold:
1. **Concise length:** `|z_g| <= 3,200` tokens (midpoint of `fcr1g17` held-out medians `(2,759 + 3,498)/2 = 3,129`, strictly shorter than `fcr1g17`'s `3,959` update-1 training mean) and valid `</think>` close;
2. **No Stage-12/13 style bloat:** `repeats(z_g) <= 1` (`sgo1_cause/cause_text.py` repeated-LHS `=` detector), `bullets(z_g) <= 15` (`fcr1g17` holds `4.9–6.4`, blocking `cbd1`'s `44–53`), and `forecast_token_share(z_g) <= 0.15` (`sgo_forecast.forecast_spans`; all remaining matched forecast tokens receive mask `m_fc = 0` in the loss so zero forecast token is ever pushed up);
3. **Zero hint leakage:** deterministic regex rejecting meta-phrases (`"given action"`, `"target action"`, `"hint"`, `"instructed"`, `"specified"`, `"verified move"`, `"as requested"`, `"I commit to"`);
4. **Native `9B` manifold:** $\frac{1}{|z_g|} \log \pi_{\text{ref}}(z_g \mid x(s_k)) \ge q_{25}(\text{uncond } \pi_{\text{ref}}, f)$ (25th percentile of `fcr1g17`'s own unguided thoughts on family $f$);
5. **Causal forward-entailment lift on unmodified `x(s_k)`:**
   $$\Delta_{\text{lift}}(z_g) = \frac{1}{|a_k^*|}\log \pi_{\text{ref}}\!\left(a_k^* \mid x(s_k), z_g\right) - \frac{1}{|a_k^*|}\log \pi_{\text{ref}}\!\left(a_k^* \mid x(s_k), z_{\text{uncond}}\right) > 0;$$
6. **Greedy decision alignment:** greedy post-`</think>` decoding from $\pi_{\text{ref}}(\cdot \mid x(s_k), z_g)$ matches `a_k^*`'s exact `PARENT:` ID and primary action verb class (`REMOVE_SPREADER`/`ADD_SPREADER`/`SET_MATERIAL`/`PLACE`/`ROTATE` on `T4`; `SET_CC`/`SET_BIAS`/`SET_M`/`SET_W`/`BUNDLE` on `T1pub`).

Among passing candidates for state `s_k`, store the **top `n_off ∈ {1, 2}`** distinct traces ranked by span-balanced joint likelihood $J(z) = \frac{1}{2|z|}\log \pi_{\text{ref}}(z \mid x) + \frac{1}{2|a_k^*|}\log \pi_{\text{ref}}(a_k^* \mid x, z)$. States with 0 passing candidates remain in the pure on-policy reset pool (no bridge injected). At expected `60–75%` pass rate across `~2,050–2,850` extracted turns, the bridge pools hold **`~1,250–2,100` verified bridge states**:
- **`bridge_t4_imp`:** `~620–970` states across all `88` training boards;
- **`bridge_t4_rep`:** `~180–280` states across all `41` training repair boards + Stream-2 `9B` repair failures;
- **`bridge_t1_rep`:** `~250–450` states across all `9` training circuits (Stream 1 + Stream 2);
- **`bridge_t1_imp`:** `~200–400` states across all `9` training circuits.

#### C. Stationary Fixed Pool and Held-Family Anchor Pools (Reused Verbatim)
- **Fixed stationary starts (`pool_gpk1_fixed`, never retired, pure `N = 8` on-policy, sole input to `progress.jsonl`):** `50%` from existing `pool_pkb1` (`T4|imp` `5,316`, `T4|rep` `429`, `T1pub|rep` `1,228`, `T1pub|imp` `2,369`) + `50%` held-aside stationary states from the `27B` trees (`20%` of each cell's extracted `27B` tree states held out of `bridge_*` so fixed progress tracks pure unconditioned mastery on both `9B`-native and `27B`-tree states without leaking bridge entries).
- **Held-family anchor pools (zero simulator calls, zero PG, zero `27B`):**
  - **`T2pub|anchor`:** `mfr1_prep/anchor_t2pub/pool.jsonl` (`3,448` prefixes across all `50` training airfoils);
  - **`T3|anchor`:** `pool_pkb1` (`1,416` prefixes = `1,084` improve + `332` repair across `146` training frames).

### 3.3 Rollout Protocol, Conditional Bridge Injection, Reward, and Credit

Only **turn `j = 0`** is trained across all four target cells (eliminating `cbr1`/`mfr1` `j ≥ 1` drift and `txr1`/`exr1` tree weight dilution); turns `1..H_f - 1` execute in the simulator solely as the exact multi-step verifier of `j = 0`.

- **Fixed starts (`32` starts/update):** Roll out **`N = 8`** unconditioned on-policy siblings from unmodified `x(s_k)` for horizon `H_f`. Zero guided siblings ever enter.
- **Bridge starts (`32` starts/update, drawn uniformly over problem IDs then over unretired states in `bridge_<cell>`):**
  1. Roll out **`N_on = 6`** unconditioned on-policy siblings from unmodified `x(s_k)` for horizon `H_f`, scored in the real simulator/finisher to obtain `(G_1^+, D_1), \dots, (G_6^+, D_6)`.
  2. Count clean on-policy matches: on **repair** cells `n_match = |{i ∈ 1..6 : valid_i ∧ G_i^+ > 0}|` (clean crossing); on **improve** cells `n_match = |{i ∈ 1..6 : valid_i ∧ D_i == 0 ∧ G_i^+ >= R_T(s_k)}|` (matched/beat `27B`'s basin gain without regression).
  3. **If `n_match == 0` (student has not solved/matched `27B` on `s_k`):** Inject the `n_off ∈ {1, 2}` pre-verified `9B`-native guided siblings `y_g^{(1..n_off)}` into the **same group** (`n = 6 + n_off ∈ {7, 8}`) with `(G_g^+ = R_T(s_k), D_g = 0, u_g = 0)`. Because `R_T(s_k) > max_{1..6} G_i^+`, every injected guided sibling has strictly positive advantage `A_g > 0`.
  4. **If `n_match >= 1` (student already solved/matched `27B` unconditioned):** Inject **zero** guided siblings; train purely on the `6` on-policy siblings (never competing with a clean unconditioned crossing). If **`n_match >= 2`**, **retire** `s_k` from `bridge_<cell>` (drawing unretired states on future updates).

- **Per-cell returns (all converged / strictly structural, zero continuous-polish payment):**
  - **`T4|improve` (`H = 4`, `K = 3`):** Exact `pkb1` lineage-restricted `fin_t4d1` (`hw` mode) basin discovery $G_i^+ = \sum_{c} \mathbf{1}[n_c \in \mathcal{L}_i]\, w(c)\max(0, B_c^* - B_{c-1}^*)$ (A9 residual, class change `C != C_0`) + non-destruction $D_i = -\mathbf{1}[d_{\text{inc,end}} \in \mathcal{L}_i]\, w(c_{\text{drop}})\max(0, I_{c_0} - I_{c_{\text{end}}}) \le 0$.
  - **`T4|repair` (`H = 4` early-stop, `K = 1`):** Pure crossing `fcr1x`: $G_i^+ = w(c_{\text{feas}})\cdot 0.5$ (`0` if infeasible), $D_i = 0$. `K = 1` (RLOO) maximizes Pass@1 crossing reliability and directly penalizes layout refusals.
  - **`T1pub|repair` (`H = 6` early-stop, `K = 4`):** Pure crossing `fcr1x`: $G_i^+ = w(c_{\text{feas}})\, q_{\text{join}}(d_{\text{feas}})$ (`configs/q_table_fcr1.json`, `0` if infeasible), $D_i = 0$.
  - **`T1pub|improve` (`H = 4`, `K = 3`):** `M`/multi-parameter gated `op1p`: $G_i^+ = w(c_{\text{end}})\max(0, O(d_{\text{end}}) - O(d_0))/s_P$ **iff** `j = 0` changed an integer multiplier `M(root) != M(d_0)` or `>= 2` distinct parameters **and** $F(d_{\text{end}}) > F(d_0)$, else `0`; $D_i = -w(c_{\text{end}})\max(0, O(d_0) - O(d_{\text{end}}))/s_P$ when $F(d_{\text{end}}) > F(d_0)$.

- **Group advantage (`adv.dopt_gpk1_advantages`, exact `pkb1` trust-region scale):**
  - Model-caused failures (`refused`, `malformed`, `unfinished`, `budget_any`) stay as group members with `G_i^+ = 0, D_i = min(0, D_i)` (so T4 refusals are pushed down directly). Infra failures (`not valued`, `fin_missing > 0`) leave the group (`A = 0`).
  - Over the `n >= 2` group members, compute exact `A_ret,i = A_pkpo(G^+, K_eff) + RLOO(D)` (`Walder & Karkhanis, arXiv:2505.15201 §3 Eq. 29`). Drop zero-contrast groups (`max |A_ret| <= 1e-9`).
  - **Bounded `pkb1`-parity RMS standardization (eliminating `cbr1`'s `.02` clip saturation AND `mfr1`'s `14×` scale explosion):**
    $$\sigma_{\text{cell}} = \operatorname{EMA}_{\beta=0.2}\!\left(\operatorname{RMS}(A_{\text{ret}})\right), \qquad x_i = \frac{\beta_{\text{KL}}}{\max(\sigma_{\text{cell}},\, \beta_{\text{KL}})}\, A_{\text{ret}, i}, \qquad \beta_{\text{KL}} = 0.05.$$
    Every active cell enters at exact `RMS(x) <= 0.05` (`mean |x| ≈ 0.035`), matching `pkb1`'s working scale (`0.024–0.04`) and `1:1` parity with `β_KL = 0.05`; small-variance cells are capped at multiplier `<= 1.0` and never amplified `14–47×`. Re-center $x_i$ to exact zero sum over the group.
  - **Mild DAPO Eq. 13 overlong + refusal penalty `u_i`:** `u_i = 0` for clean `L_think <= 6,400`; linear ramp `0 → −0.20 β_KL = −0.010` over `6,400 → 8,000`; `u_i = −0.010` on any `refused`, `malformed`, `unfinished`, or `budget_any` (`0.20` = exact installed `pkb1`/`t4d1` `|U_bad|/σ_T4` ratio, avoiding `mfr1`'s `−1.0 σ_ref`). Group-center $\tilde{u}_i = u_i - \bar{u}$ and set $A_i = x_i + \tilde{u}_i$ (exact zero sum $\sum_i A_i = 0$).

### 3.4 Exact Loss Function and Batch `|Coefficient|` Accounting

Let $\mathcal{B}_{\text{on}}$ be kept on-policy `j = 0` target rows (`|A_i| > 1e-12`), $\mathcal{B}_{\text{off}}$ be injected `9B`-native guided `j = 0` rows (always `A_g > 0`), and $\mathcal{B}_{\text{anc}, f}$ be the `16` on-policy single-turn anchor rows for $f \in \{\text{T2pub}, \text{T3}\}$. For each guided row $g \in \mathcal{B}_{\text{off}}$, define its exact group length-parity factor $\rho_g = \operatorname{clip}\!\left(\bar{L}_{\text{on,group}(g)} / |y_g|,\; 1.0,\; 2.5\right)$, where $\bar{L}_{\text{on,group}(g)}$ is the mean token length of its `6` on-policy siblings (restoring exact algebraic `1:1` positive-to-negative balance before `LUFFY` damping despite `y_g` being shorter than failing replies). With `bypass_mode: true` (`1` step/update):
$$\mathcal{L}_{\text{gpk1}}(\theta) = \mathcal{L}_{\text{PG}}(\theta) + \mathcal{L}_{\text{KL-tgt}}(\theta) + \mathcal{L}_{\text{KL-anc}}(\theta),$$
$$\mathcal{L}_{\text{PG}}(\theta) = -\frac{1}{Z_{\text{PG}}}\!\left[\sum_{i \in \mathcal{B}_{\text{on}}} \sum_{t=1}^{|y_i|} A_i \log \pi_\theta(y_{i,t} \mid x_i, y_{i,<t}) \;+\; \sum_{g \in \mathcal{B}_{\text{off}}} \rho_g \sum_{t=1}^{|y_g|} m^{\text{fc}}_{g,t}\, \frac{4\,\pi_\theta(y_{g,t} \mid x_g, y_{g,<t})}{\pi_\theta(y_{g,t} \mid x_g, y_{g,<t}) + \gamma}\, A_g\right],$$
$$\mathcal{L}_{\text{KL-tgt}}(\theta) = \frac{\beta_{\text{KL}}}{Z_{\text{on}}} \sum_{i \in \mathcal{B}_{\text{on}}} \sum_{t=1}^{|y_i|} D_{\text{KL}}^{\text{low\_var}}\!\bigl(\pi_\theta(\cdot \mid x_i, y_{i,<t}) \,\|\, \pi_{\text{ref}}(\cdot \mid x_i, y_{i,<t})\bigr),$$
$$\mathcal{L}_{\text{KL-anc}}(\theta) = \beta_{\text{anc}} \sum_{f \in \{\text{T2pub}, \text{T3}\}} \frac{1}{Z_f} \sum_{j \in \mathcal{B}_{\text{anc}, f}} \sum_{t=1}^{|y_j|} D_{\text{KL}}^{\text{low\_var}}\!\bigl(\pi_\theta(\cdot \mid x_j, y_{j,<t}) \,\|\, \pi_{\text{ref}}(\cdot \mid x_j, y_{j,<t})\bigr),$$
with $\gamma = 0.1$ (`LUFFY`, `arXiv:2504.14945 §3.2`), peak-derivative normalization `4 = 1 / 0.25` so $\frac{\partial}{\partial \log \pi_\theta}\!\left(\frac{4\pi_\theta}{\pi_\theta + \gamma}\right) = \frac{4\gamma\pi_\theta}{(\pi_\theta + \gamma)^2} \in (0, 1]$ (exact `1.0` parity with on-policy tokens at pivotal decision probability $\pi_\theta = 0.10$, smooth taper to `0.35–0.44` on native boilerplate $\pi_\theta = 0.70–0.95$, zero `1/π` explosion as $\pi_\theta \to 0$), $m^{\text{fc}}_{g,t} \in \{0, 1\}$ (`sgo_forecast.forecast_spans`), $Z_{\text{PG}} = \sum_{i \in \mathcal{B}_{\text{on}}} |y_i| + \sum_{g \in \mathcal{B}_{\text{off}}} \rho_g \sum_t m^{\text{fc}}_{g,t}$, $Z_{\text{on}} = \sum_{i \in \mathcal{B}_{\text{on}}} |y_i|$ (`0` KL on guided rows per `LUFFY §3.2`), and $\beta_{\text{KL}} = \beta_{\text{anc}} = 0.05$ (un-diluted per anchor family).

**Steady-state batch `|coefficient|` share** (`24` active fixed + `6` mastered bridge groups = `228` pure-on-policy rows × `3,500` tok = `798k` tok at `E|A| = 0.035`; `26` active bridge groups = `156` failing on-policy rows × `3,700` tok = `577k` tok at `A_on = −0.0289` + `52` guided rows × `2,300` tok × `ρ = 1.609` = `192.4k` eff tok at `A_g = +0.0866` [exact `RMS = 0.0500`], mean `4γπ/(π+γ)² = 0.55`; `Z_PG = 1,567.4k`; `kl_tgt = .002` → `E|1-r| = .0632`; `kl_anc = .0025` → `E|1-r| = .0707`):

| Signal source | Effective tokens | Per-token `|coeff|` ($\times 10^{-8}$) | Batch total `|coeff|` | Share of total `|coeff|` |
|---|---:|---:|---:|---:|
| **Guided positive `27B`-move lift (`9B`-native `B_off`)** | `192.4k` (`119.6k` raw) | `3.04` (`4.89` raw; `~8.9` pivotal) | `0.00585` | **`13.1%`** |
| **Paired failing on-policy contrast on bridge states** | `577.0k` | `1.84` | `0.01063` | **`23.9%`** |
| ***Subtotal: Bridge-state gap closure (`T4` + `T1pub`)*** | *`769.4k`* | — | *`0.01648`* | ***`37.0%`*** |
| **Pure on-policy `PKPO` RL (fixed + mastered starts)** | `798.0k` | `2.23` | `0.01782` | **`40.0%`** |
| ***Subtotal: All target PG (`T4` `48.1%` + `T1pub` `28.9%`)*** | *`1,567.4k`* | — | *`0.03430`* | ***`77.0%`*** |
| **Target `fcr1g17` reverse-KL (`β_KL = 0.05`)** | `1,375.0k` | `0.23` | `0.00316` | **`7.1%`** |
| **`T2pub` un-diluted reverse-KL anchor (`β_anc = 0.05`)** | `38.0k` | **`9.32`** (`4.2×` RL) | `0.00354` | **`7.9%`** |
| **`T3` un-diluted reverse-KL anchor (`β_anc = 0.05`)** | `56.0k` | **`6.32`** (`2.8×` RL) | `0.00354` | **`7.9%`** |
| **TOTAL** | | | **`0.04454`** | **`100.0%`** |

*(Algebraic parity identity: because $\sum_{g \in \text{off}} A_g = -\sum_{i \in \text{on}} A_i$ on every bridge group, multiplying each guided row by $\rho_g = \bar{L}_{\text{on,group}} / |y_g|$ sets pre-damping positive guided token-advantage mass `16,662` identically equal to negative on-policy mass `16,658` for both `n_off = 1` and `n_off = 2`. Total update norm `0.045` matches `pkb1` — `15×` calmer than `sgo1`'s `0.67` — while un-diluted `T2pub`/`T3` anchors carry `15.9%` already at `kl = .0025`, scaling to `~28%` if `kl` hits `.010`.)*

### 3.5 Batch Composition and Stopping Schedule

| Cell | Total starts | Fixed (`8` pure on-policy) | Bridge (`6` on + `≤2` guided) | Horizon `H` | Credit `K_c` | Trained `j=0` rows/upd |
|---|---:|---:|---:|---:|---|---:|
| **`T4\|improve`** | **24** | `12` (`96` traj) | `12` (`72` on + `≤24` off) | `4` | `K = 3` `sloo` + `D` RLOO | `~168` |
| **`T4\|repair`** | **16** | `8` (`64` traj) | `8` (`48` on + `≤16` off) | `4` (early-stop) | `K = 1` RLOO (`fcr1x`) | `~106` |
| **`T1pub\|repair`** | **16** | `8` (`64` traj) | `8` (`48` on + `≤16` off) | `6` (early-stop) | `K = 4` `sloo` (`fcr1x`) | `~106` |
| **`T1pub\|improve`** | **8** | `4` (`32` traj) | `4` (`24` on + `≤8` off) | `4` | `K = 3` `sloo` (`M`/multi `op1p`) + `D` | `~56` |
| **`T2pub\|anchor`** | **16** (`×1`) | — | — | `1` (`0` sim) | `A = 0`, un-diluted `β_anc = 0.05` | `16` |
| **`T3\|anchor`** | **16** (`×1`) | — | — | `1` (`0` sim) | `A = 0`, un-diluted `β_anc = 0.05` | `16` |
| **Total** | **64 target + 32 anchor** | **32 (`256` traj)** | **32 (`192` on + `≤64` off)** | — | **~448–512 traj/upd** | **`~468` rows** |

- **Stopping rules (both standing):**
  1. **Flat-progress rule (`progress_rule.py`):** Window **`W = 6` updates** (`6 × ~500 ≈ 3,000` target trajectories/window — exact standing `3,072`-trajectory window of Stages 6–11; first decision at **`3W = 18` updates**; stops when two consecutive window Welch $z \le 1.0$). Computed strictly on the `32` **fixed** pure-on-policy starts (`12` `T4|imp`, `8` `T4|rep`, `8` `T1pub|rep`, `4` `T1pub|imp`) using `pkb1`'s exact stratum-balanced scalar objective $\hat{v}_i$ (`STAGE6_GEMINI.md §2.4`).
  2. **Think-budget rule (`PATH.md:24`):** `think_end == "budget" > 0.15` for two consecutive updates on **either** target rollouts (all turns) **or** the `32` anchor replies ends training.

### 3.6 Compute Budget Derived from Stored Orchard & `drc` Rates

| Phase | Workload (`gpk1`) | Stored Orchard / `drc` rate | Derived wall time |
|---|---|---|---|
| **One-time prep: extract + `9B`-native bridges** | `~2,400` turns × `4` guided + `~1,500` Stream-1 uncond = `~11.1k` replies (`~24.4 M` gen tok, high prefix cache) + `~144 M` prefill scoring on `9B` | `4×H100`: `~5–6k` gen tok/s, `56k` fwd tok/s (`drc`: `~1.4k` gen, `15k` fwd) | **`~2.0–2.3 h`** on Orchard `4×H100` (or `~7–8 h` on `drc` GPU 4 while code installs) |
| **Per-update Rollout (`9B` vLLM `DP=4`)** | `~554` (`T4\|imp`) + `~258` (`T4\|rep`) + `~504` (`T1\|rep`) + `~174` (`T1\|imp`) + `32` (`anc`) = **`1,522` reqs** × `3,500` tok = `5.33 M` tok | `3,704–4,153` resp tok/s (`mfr1`/`cbr1`) | **`1,283–1,439 s` (`21.4–24.0 min`)** |
| **Per-update Simulators + Finishers (CPU)** | `~150` `fin_t4d1` (`~8 s`), `~504` `ngspice` (`~185 s`), `~30` `op1p` (`~200 s`) — overlapped | `48` CPU workers (`PATH_STAGE9/11`) | **`< 5 s` exposed wait** |
| **Per-update `9B` Ref forward (`FSDP-4`)** | `~416` on-policy + anchor rows (`~10.0 M` tok; `0` KL on guided rows) | `55.9–57.8 k` tok/s (`mfr1`/`cbr1`) | **`173–179 s` (`2.9 min`)** |
| **Per-update `9B` Actor backward (`FSDP-4`)** | `~468` kept rows (`~11.2 M` tok, `1` AdamW step) | `11,117–12,874` tok/s (`mfr1`/`cbr1`) | **`870–1,007 s` (`14.5–16.8 min`)** |
| **Sync + ckpt + adv** | Stored `cbr1`/`mfr1` rate | `28 s` | **`28 s` (`0.5 min`)** |
| **Total per update (Orchard `4×H100`)** | **Zero `27B` forward pass** | | **`2,359–2,658 s` (`39.3–44.3 min`, mid `41.8 min`)** |
| **Total RL (`18` updates / up to `34` if rising)** | `3W = 18` first decision (`~34` max in one 24-h job) | | **`12.5 h`** (`18` upd) to **`23.7 h`** (`34` upd, **fits in 1 single 24-h Slurm job**) |
| **Held-out 4-family eval (`98z2_evalgpk1_9b`)** | `102` episodes on Orchard `4×H100` (exact `98k`/`98q` form) | `1.5 h` (`EVIDENCE5.md`) | **`1.5 h`** |

### 3.7 Reused Parts vs. New Code (Delta on `impl_mfr1` + `impl_sgo1`)

- **Reused verbatim:** `$R9/merged_fcr1g17`, stored `27B` Stream-1/2 trees, `sgo1_prep/build_sgo_pools.py` extraction logic, `sgo_forecast.forecast_spans`, `sgo1_cause/cause_text.py` repeat detector, `pool_pkb1`, `mfr1_prep/anchor_t2pub/pool.jsonl`, `fin_t4d1` (`t4val.py`), `op1p` (`t1tree.value`), `fcr1x`, `harness_rs1`, `impl_mfr1` FSDP2+vLLM trainer + `agent_loop` single-turn anchor dispatch + `progress_rule.py` + `REF_EARLY_ALL = False` + `FSDP_WARM_ROWS = 4`, `impl_sgo1` un-diluted per-family anchor KL (`losses_sgo.py`), and `98q`/`98w` 4-family eval + `t4d1_score.py`.
- **New code (~320 LOC total):**
  1. `gpk1_prep/build_bridges.py` (~140 LOC): Extracts `T4`/`T1pub` causal turns from Stream-1/2 trees, strips post-`</think>` `27B` prose to canonical `PARENT`/`ACTION`, calls `vLLM` on frozen `merged_fcr1g17` (`m = 4` guided + Stream-1 unguided), applies the 6 deterministic data filters on unmodified `x(s_k)` (`≤ 3,200` tok, `repeats ≤ 1`, `bullets ≤ 15`, `forecast ≤ .15`, regex, native `q25`, `Δ_lift > 0`, greedy `PARENT`+verb), and writes `bridge_<cell>.jsonl` + `pool_gpk1_fixed.jsonl`.
  2. `impl_gpk1/pool_gpk1.py` (~60 LOC): Uniform-over-problem draw from `bridge_<cell>.jsonl` with `n_match >= 2` state retirement, plus `50/50` fixed/bridge batch assembly.
  3. `impl_gpk1/adv_gpk1.py` & `losses_gpk1.py` (~90 LOC): Conditional `n_match == 0` guided-sibling injection into the `N_on = 6` group, `M`/multi-param `j = 0` gate for `T1pub|improve`, `β_KL / max(σ_cell, β_KL)` standardization, `−0.20 β_KL` DAPO `u_i`, peak-normalized `4π/(π + 0.1)` `LUFFY` term with `ρ_g` and `m_fc` masking, and `β_anc = 0.05` un-diluted `T2pub`/`T3` anchors.
  4. `configs/b1_9b_gpk1.yaml`, `stages/98z_gpk1_9b.sh`, `stages/98z2_evalgpk1_9b.sh` (~30 LOC).

### 3.8 Every Number and the Rule It Follows From

| Parameter / constant | Value | Exact rule / stored record it follows from |
|---|---|---|
| Start `π_ref` | `merged_fcr1g17` | Standing `PATH.md:20–23` start rule (last clean checkpoint holding `T4` + `T2pub` Crit. 1 & `think ≤ .084`) |
| Target / anchor families | Target `T4, T1pub`; anchor `T2pub, T3` | Stored `27B − fcr1g17` sign rule (`T4 +.104`, `T1pub +.094`; `T3 −.009` / fin `−.006`, `T2pub −.081`) |
| Target starts / update | `64` (`40` T4 [`24/16`] + `24` T1pub [`16/8`]) | Standing `64`-start RL batch (Stages 6–11); `T4` `24` imp = exact Stage-6 winning `t4_lead` count; `16` rep (`3.2×` Stage 6–11) targets `.186` refusals; `T1pub` `16` rep + `8` imp = `2:1` repair-led split |
| Fixed / bridge split | `32 / 32` (`50% / 50%`) | Standing `50/50` fixed/learner pool split of Stages 2–11 |
| Group layout | `8` fixed; `6` on + `≤2` off on bridge | Standing `N = 8` `PKPO` group size (`STAGE6_GEMINI.md`); `n_off ∈ {1, 2}` yields exact `n ∈ {7, 8}` |
| Horizons `H_f` | `4` (`T4\|imp`, `T4\|rep`, `T1pub\|imp`), `6` (`T1pub\|rep`) | Stored `T4D1_ITEMS:23–26` / Stream-1 exact 4-call `T4` horizon (`22/22` repair `design0` roots cross in `≤4`, `CBD1_S1_MOVES.md §5`) & `EVIDENCE.md:20` (`H=6` `T1pub\|rep`) |
| Trained turns | `j = 0` only | Exact working Stage-3 & Stage-6 rule (`PLAN_t4disc` A6), avoiding `cbr1`/`mfr1` `j ≥ 1` think inflation |
| Per-cell `K_c` | `T4\|imp 3`, `T4\|rep 1`, `T1\|rep 4`, `T1\|imp 3` | Exact Fisher rule $\operatorname{clip}(\operatorname{round}(1/p_c - 1), 1, N/2)$ on stored hit rates (`STAGE6_GEMINI.md §2.2C`) |
| Bridge `<think>` cap | `3,200` tokens | Midpoint of `fcr1g17` held-out medians `(2,759 + 3,498)/2 = 3,129 ≈ 3,200`, strictly below update-1 mean `3,959` |
| Bridge style caps | `repeats ≤ 1`, `bullets ≤ 15`, `forecast ≤ .15` | Stored `fcr1g17` baseline (`SGO1_CAUSE.md`: repeats `.23/.30`; `CBD1_CAUSE.md`: bullets `4.9–6.4`, `cbd1` `44–53`; `SGO1_CAUSE.md`: T1pub forecasts `1.7/1k`) |
| Bridge candidate draw `m` | `4` | Standing `rs1k`/`t4d1` sibling count (`4`, `PATH.md:124`) |
| Bridge retirement rule | `n_match >= 2` of `6` unconditioned | `>= 1/3` unconditioned mastery (`1 - (2/3)^6 = 91%` group mastery), retiring into pure on-policy RL |
| Advantage scale `σ_target` | `β_KL = 0.05` (with floor `σ_cell ≥ 0.05`) | Exact `1:1` parity with standing `β_KL = 0.05` and `pkb1`'s working `mean |A| ≈ .024–.04` |
| Validity/overlong `|U_bad|` | `0.20 × β_KL = 0.010` (`6,400 → 8,000` ramp) | Installed `pkb1`/`t4d1` `|U_bad|/σ_T4 = 0.10/0.50 = 0.20` ratio + DAPO `L_max − L_max/5 = 6,400` |
| `LUFFY` shaping & parity | `4π/(π + 0.1)`, `ρ_g = clip(L_on/|y_g|, 1.0, 2.5)` | Installed `γ = 0.1` (`arXiv:2504.14945 §3.2`), exact peak-derivative normalization `1/0.25 = 4`, exact algebraic `1:1` positive/negative group parity |
| KL & anchor weights | `β_KL = 0.05`, `β_anc = 0.05` (`16` T2 + `16` T3) | Standing lineage KL `0.05` (`PATH.md`), applied un-diluted per held anchor family (`16` distinct prompts/family, `CBD1_CAUSE.md §4`) |
| LoRA / LR / progress / think | `r64/α128`, `lr 1e-5`, `W = 6` (`3W = 18`), `.15` (2 upd) | Standing lineage adapter, RL LR, `3,072`-traj flat-progress window, and `.15` think-budget rule |

### 3.9 Mechanism by Which `gpk1` Reaches Held-Out Problems (Not Only Training States)

1. **Generalizable physical procedures across diverse geometries/netlists:** The `88` `T4` training boards have distinct footprints, keep-out zones, power maps, and spreader regions, and the `9` `T1pub` training circuits (`Leung ×4`, `Ramos`, `Alfio`, `HoiLee`, `Qu2017`, `Yan`) have completely distinct netlists and device names from each other and from the `4` held-out circuits (`Fan_SMC`, `Peng_ACBC`, `Peng_IAC`, `Sau_CFCC`), while sharing the exact same physical failure modes (`1 mm` spacing / keep-out / edge / rail refusals and over-provisioned spreaders on `T4`; `Ts` non-settling, `vos_abs`, `PM_max`, and `PSRR_pos` on `T1pub`, `FCR1_CAUSE.md §4`, `MFR1_CAUSE.md §2`).
2. **Causal forward-entailment forces physical reasoning, not coordinate memorization:** Because every `z_g` is filtered on unmodified `x(s_k)` to strictly raise $\log \pi_{\text{ref}}(a_k^* \mid x, z_g)$ over `z_uncond`, match `PARENT` and primary verb greedily, and sit inside `fcr1g17`'s own physical-reasoning manifold, `gpk1` reinforces the **transferable diagnostic link** (*check component clearance intervals before `PLACE` bundles; remove low-utilization spreaders when thermal margin permits; adjust `SET_CC`/`SET_BIAS` to cure `Ts`/`PM` rather than thrashing `SET_M`/`SET_W`*).
3. **Live online simulator verification + state retirement kills memorization:** On every update, `6` of `8` bridge siblings and `8` of `8` fixed siblings execute **unconditioned** in the real simulator; memorized coordinate shortcuts get immediately refused (`A < 0`) on other states/boards. Once `≥ 2/6` unconditioned rollouts match `27B` on a state, that state's bridge retires permanently so training concentrates on transferable policy improvement rather than memorizing fixed pairs.

---

## 4. Expected Held-Out Effect on Its Own Target vs. Standard Error

- **Own held-out target (`98z2_evalgpk1_9b`, 4-family 40-call eval on Orchard):** Paired **`T4` finished `S_40` total** (`t4d1_score.py`: `(a) + (b)` together, `10` held-out boards × `3` seeds = `30` episodes) of `gpk1` minus its actual start **`fcr1g17`** (stored `98q` episodes). Printed beside it in the same single evaluation: `T4 (a)/(b)` and finished `q_40`, `T1pub` raw `S_40` total / `(a)` / `(b)` / feasible count (`/12`), `T2pub` and `T3` vs `fcr1g17`, all four families vs `cs3`, and held-out think-budget rates.
- **Stored standard errors on `T4` finished `S_40` total:** **`SE_prob = .021`** (`cbd1g19 − fcr1g17`), **`.022`** (`pkb1g18 − imp1g17`), **`.020`** (`fcr1g17 − pkb1g18`); **`SE_seed = .011–.015`** (`PATH_STAGE9_FCR1.md`, `EVIDENCE4.md`). On `(b)` alone: `SE_prob = .012–.013`, `SE_seed = .009`.
- **Stored baseline & verified headroom (`BASELINES_C2.md`, `MFR1_CAUSE.md §2`, `CBD1_S1_MOVES.md §5`):**
  - `fcr1g17`: `T4` raw `S_40 = .678`, finished `S_40 ≈ .698`, finished `q_40 = .794 (.025/.003)`, refused `.186`, pre-feasibility `7.1` decisions (`67%` refused).
  - `base 27B` (one shot): `T4` raw `S_40 = .782` (`+.104`), finished `S_40 ≈ .795` (headroom **`+.095–.100`**), finished `q_40 = .876` (`+.081`, se `.029/.011`), refused `.083`, repair crossing `2.32` calls on training (`22/22` boards).
- **Derivation (split into `(a)` + `(b)`):**
  1. **Repair part `(a)` (5 held-out repair boards):** Crossing `4.8` calls earlier (`7.1 → 2.32`) across half the boards is worth `(0.5)(0.7/40)(0.67) × 4.8 = +.028` full `S_40` headroom by `S_40`'s exact definition. *Assumption A1:* `gpk1` (`16` `T4|repair` starts/upd, `3.2×` Stages 6–11, with `8` bridge starts from `27B` legal layouts) captures **`40–60%`** of that held-out crossing gap → **`(a) = +.011 to +.017`**.
  2. **Post-feasibility part `(b)` (10 boards):** Remaining `27B − fcr1g17` post-feasibility finished `S_40` headroom is **`~.070`**. Stored pure on-policy `PKPO` (`pkb1`, `24` `T4|imp` starts, 18 updates) already delivered `+.031 (.013/.009)` from `.668` to `.687`, while `t4d1p` topped out at `.709` (`+.011` above `fcr1g17`). *Assumption A2:* Adding `9B`-native `27B` bridges across all 88 boards + Stream-2 states (`37.0%` of batch `|coeff|` on bridge-state contrast, `48.1%` total on `T4`) captures **`35–55%`** of the `~.070` remaining `(b)` headroom (matching `LUFFY`'s published `30–50%` off-policy gap capture on Qwen-7B, discounted for cross-board geometric transfer under `LoRA r = 64`) → **`(b) = +.025 to +.039`**.
  3. **Expected `T4` finished `S_40` total vs SE:**
     $$\mathbb{E}[\Delta S_{40}^{\text{T4, fin}}] = \mathbf{+.036\text{ to }+.056} \quad \text{vs.} \quad \text{SE}_{\text{prob}} = \mathbf{.021}\; (\mathbf{1.7\times\text{–}2.7\times\text{ SE}_{\text{prob}}}),\quad \text{SE}_{\text{seed}} = \mathbf{.011\text{–}.015}\; (\mathbf{2.4\times\text{–}5.1\times\text{ SE}_{\text{seed}}}),$$
     with `(b)` alone at `+.025–.039` (`2.0×–3.1× SE_prob = .013`) and terminal finished `q_40` rising from `.794` toward **`.825–.845`**.
  4. **Co-target `T1pub` (`28.9%` of total `|coeff|`):** `27B − fcr1g17 = +.094` raw `S_40` (`.471` vs `.377`; `11/12` vs `9/12` feas; `imp1g17 = .494`). *Assumption A3:* Capturing **`45–65%`** of the `+.094` gap yields **`T1pub = +.042 to +.061`** (`.377 → .419–.438`, `+.048–.067` vs `cs3 .371`) against `SE_prob = .037–.054` (noting that clearing `SE_seed = .067–.082` on 4 circuits depends on `Sau_CFCC` crossing on `≥ 2/3` seeds, which is why `T4` is the primary target).
- **Which parts of this derivation are assumptions:** Every baseline score, `27B` score, `SE`, and `S_40` slope (`+.0059/call`) is a stored record fact. **Assumptions A1 (`40–60%` T4 `(a)` capture), A2 (`35–55%` T4 `(b)` capture), A3 (`45–65%` T1pub capture), and the `60–75%` offline `STaR` bridge admission yield** are assumptions, not derived from prior runs (no prior stage combined `9B`-native concise guided siblings with online `PKPO` on `T4` + `T1pub`).

---

## 5. How `gpk1` Avoids What Ended Stage 13

| What ended Stage 13 (`SGO1_CAUSE.md`) | How `gpk1` eliminates it by construction |
|---|---|
| **`27B` token probabilities on `<think>` (`~96%` of OPD mass) pushed `digits`, `"="`, `"Let"`, `"So"` up and `"Hmm"`, `"Alternatively"`, `"Options"`, `"OK"`, `"Call"` down** | **Zero `27B` token probabilities anywhere.** `27B` is never loaded during RL. Every positive token trained comes from `9B` itself (`fcr1g17`'s own native `<think>` voice, verified to `≥ q25` native likelihood on unmodified `x`), preserving `9B`'s natural deliberation and wrap-up tokens. |
| **Calculation lines (`23.5→35.0`), repeats (`4.5–5×`), and solver forecasts (`2.2→4.0`, `7.0→11.7`) exploded without increasing distinct candidate moves (`2.95→3.01`)** | Every guided bridge `z_g` is deterministically bounded to **`|z_g| <= 3,200` tokens** (shorter than `fcr1g17`'s `3,959` update-1 mean), **`repeats <= 1`**, **`bullets <= 15`**, and **`forecast_spans` masked `m_fc = 0`** (literally zero positive gradient on forecast tokens!). Positive advantage reinforces concise, decisive moves (`a_k^*` actually changes class/sheet/crossing), while looping/refused/budget on-policy siblings receive `A < 0`. |
| **Stop-KL lock (`2.6e-4`) pinned `p_stop` while `0.49`-norm OPD lengthened hitting time; `sgo1L` length term reinforced closed `4–6k` replies** | **No stop-KL lock fighting shorter closes, and `15×` smaller update norm (`0.045` vs `0.67`, matching `pkb1` which held think rate `.024–.083`).** Every guided positive sibling actually **closes `</think>` at `≤ 3,200` tokens** (directly reinforcing `</think>` at concise lengths!), zero-sum advantages remove `sgo1`'s negative-mean sampler bias, and `j = 0`-only training + `σ_floor = 0.05` prevent `cbr1`/`mfr1`'s `j ≥ 1` / `14–47×` drift. |
| **Spread to `T2pub`/`T3` anchors (`KL .0054/.0048 = targets .0058/.0061`) via domain-general `<think>` style tokens under `0.49`-norm OPD** | (1) Zero foreign `27B` `<think>` style enters shared weights; (2) RL-scale total update norm `0.045` (the exact regime where `pkb1` held `T2pub −.001` even with `0` anchors); (3) **Un-diluted per-family reverse-KL anchors at `β_anc = 0.05`** (`16` `T2pub` + `16` `T3`) carry **`15.9%` of total `|coeff|`** already at `kl = .0025` (`2.8–4.2×` stronger per token than RL rows), holding `T2pub .752` and `T3 .957` locked to `fcr1g17`. |

---

## 6. The Stage After It: Stage 15 (`prl15` — Pure Zero-Teacher On-Policy RL)

Because Stage 14 (`gpk1`) uses `27B`-discovered actions inside its guided bridges, the owner's `12-02` rule (*"the claim rests on the RL after it"*) requires a **100% pure zero-teacher on-policy RL stage** immediately after `gpk1` merges onto `merged_fcr1g17` (`merged_gpk1`, accepted iff `T4` finished `S_40` vs `fcr1g17 > SE`, `max_f think[f] <= .15`, and `T2pub` retains Criterion 1 vs `cs3`):

- **Method (`prl15`, zero new trainer code — `impl_gpk1` with `bridge_quota = 0`):** Mount fresh LoRA (`r = 64, α = 128`) and fresh AdamW (`lr = 1e-5`, `KL = 0.05` to `merged_gpk1`) on `merged_gpk1`. Run **100% pure on-policy flat `j = 0` `PKPO` RL** (`64` starts × `8` unconditioned siblings, exact `σ_target = 0.05` floored scale, `0` guided siblings, `0` `27B` data).
- **Role & dynamic family draw (determined by Stage 14's held-out Criterion-1/2 table):**
  - Now that `merged_gpk1` has `27B`-class `T4` sheet layouts and `T1pub` repair strategies inside its **own unconditioned support**, pure on-policy `prl15` optimizes what 1-shot `27B` never optimized: **early `S_40` arrival `w(c)`**, **Pass@1 zero-refusal reliability**, and **converged finished `q_40` surpassing 1-shot `base 27B` (`.876` on `T4`, `.695` on `T1pub`)**.
  - Draw of `64` target starts + un-diluted `β_anc = 0.05` anchors:
    - **`T4` (`32` starts: `20` improve + `12` repair, `H = 4`, `fin_t4d1` / `fcr1x`)** — primary Criterion-2 push past `base 27B` (`.876`) and `teacher` (`.875`);
    - **`T1pub|repair` (`16` starts, `H = 6`, `fcr1x`, `K = 4`)** — pushes `11–12/12` feasibility and clears Criterion 1 (`> cs3` on both `SE_prob` and `SE_seed`);
    - **`T3` (`16` starts: `12` improve on symmetric unrounded `m_cont` seeded from `27B` Stream-1 material+offset states where `CBD1_S1_MOVES.md` measured `.73` material winners and `.877` of `better` + `4` repair, strictly flat `j = 0` with `σ_floor = 0.05` so no `14–47×` think blow-up)** — closes the remaining `~.01` Criterion-1 gap on `T3` raw `S_40` (`fcr1g17 − cs3 = +.024`, `SE_prob = .032`) if still unseparated after Stage 14 (otherwise shifted `12` to `T4|improve` + `4` to `T1pub|repair`, keeping `T3` as an anchor);
    - **`T2pub|anchor` (`16` rows, `β_anc = 0.05` un-diluted)** — locks `T2pub .752` (`+.058` vs `cs3`).
- **Held-out target of Stage 15:** Paired `T4` finished `S_40` total vs `merged_gpk1` (proving pure RL gain beyond the guided stage per `12-02`), plus full Criterion-1 check (`prl15 − cs3 > max(SE_prob, SE_seed)` on all four families). Once all four families clear Criterion 1, the lineage moves directly into Criterion 2 (`DONE_GEMINI.md` Procedure 2: `q_fin` vs `cs3`, `base 9B`, `fin(design0)`, `SCBO`, `CMA-ES`, `base 27B`, `teacher`) and Criterion 3 (`EngiBench Beams2D` + `HeatConduction2D`).

---

# Coordinator's gate (12-23, 03:15): passed with the amendments below; the amendments win over the text above

**Published support, read at source.**
- ExPO (2507.02834v3): the model writes its own explanation given the known answer, and that text is added as a positive term to
  GRPO. MATH, Qwen2.5-3B: 68.7 against GRPO 50.3 and expert chain of thought 61.9 (its Tables 5 and 6 label that number
  differently). This is the core of gpk1: own words, given a verified move, better than the stronger model's words.
- Off-Context GRPO (2607.19313v2): guided replies must be trained on the unguided prompt with a per-token correction; without it
  the objective drifts and the gradient norm spikes. gpk1 trains on the unmodified prompt and its taper 4pi/(pi+.1) removes the
  weight of tokens the unguided policy finds impossible, so the correction's purpose is met.
- HINT (2510.09388v1): argues that answer-level hints can stall at test time; no numbers for the mismatch. Hence amendment 4.

**Amendments**
1. **A guided move is valued like every other sibling.** R_T(s_k) is the return of the 27B's winning branch: the best of three
   branches, continued by the 27B. The siblings are continued by the 9B. Comparing the two credits the move with the 27B's later
   moves. So: execute a_k* in the simulator, let the current 9B continue for the remaining H_f - 1 calls, and use that return
   (same valuer, same early stop). Bridge starts then always hold 8 trajectories: 6 unguided plus 2 guided. With one admitted
   trace, both guided slots carry it, their returns are averaged, and it is one training row. R_T only selects states.
2. **Baselines.** The unguided siblings get their PKPO + RLOO(D) advantage over the 6 unguided siblings alone. A guided row gets
   A_g = (G_g + D_g) - mean over the 6 unguided of (G + D), times the cell's same multiplier beta/max(sigma, beta); it is trained
   only if A_g > 0. Reason: on on-policy samples a common negative offset has zero expected gradient, so the "paired failing
   contrast" row of the share table (23.9 %) would be noise that pushes down the model's own text. A group whose 6 unguided
   returns are equal contributes its guided rows only. The n_match rules then reduce to: guided rows enter when A_g > 0; a state
   retires after n_match >= 2 (improve cells: unguided return >= the guided mean return of that update).
3. **rho_g** = mean unguided length of the group / |y_g|, no clip; amendment 4 bounds it.
4. **One rule for every text filter:** the guided text must lie inside the range of fcr1g17's own unguided replies of the same
   family. Length between q25 and the median; repeats, bullets and forecast share at most q75; native likelihood at least q25;
   **distinct candidate moves at least q25** (`cause_text.py` detector). The last one is new: text written with the move already known
   tends to name only that move, and it would teach the model to stop weighing options. These replace 3,200 / 1 / 15 / .15.
   The lift filter stays, but it is no evidence of reasoning: the text names the move. The forecast mask and the leakage filter stay.
5. **Counts come from the files.** sgo1's admission rule gave 467 states (T4 improve 323, T4 repair 60, T1pub improve 52, T1pub
   repair 32) from the trees at that time. "2,050 to 2,850 turns" above is an estimate. Report the real number of admitted turns,
   bridges and problems per cell. A bridge cell with no unretired state left gives its starts to the fixed half.
6. **Stop on thinking:** one pooled rate over all replies of the update, targets and anchors together, above .15 for two updates
   (the sgo1L form). The 32 anchors alone are too few to decide.
7. **Sampler** as in pkb1's rollouts for training. State the presence penalty found in each of pkb1, fcr1 and sgo1.
8. **Values and overlap** from impl_sgo1b / impl_sgo1L2 (parallel values, overlap with log-prob passes). Rule 8 reading of update 1.
9. **Start** stays merged_fcr1g17. Its path is one variable; bridges are generated with the same weights.
10. The .35-.65 capture shares in section 4 are assumptions; the "30-50 % capture" attributed to LUFFY is not checked and is not
    used. The expected effect is not a result.

**Own target:** T4 finished S_40, paired, against fcr1g17. T1pub is the second target. Stage 15 as in section 6 follows it.

---

# Coordinator's change to the guided replies (12-23, 08:10); it wins over section 3.2 B and gate amendments 1, 3 and 4 where they differ

**What the first bridge build showed** (593 states, 4 candidates each, `gpk1_build/bridge`, `bridge2`).
- Asked to explain a fixed move, the 9B often argues for another one. T4_board_0038, passed every filter: the text works out
  that copper fill is the effective choice and that PGS sheets are poor; the attached action adds eight PGS sheets. T4_board_0005:
  the text settles on 1.0 mm, the attached action is 0.6 mm. Such a row trains a reply whose action contradicts its reasoning.
- About half of the texts mention the given move as given ("the first suggested edit").
- Closed texts are short (median 1,300 to 1,660 tokens), so a length floor at the family's q25 removes three quarters of them.
- 21 states were left, none in T1pub|improve.

**New form: the guided sibling decides for itself.**
1. **Hint, in the generation prompt only.** From the 27B's verified move take the parent design and what it touches: verbs and
   their targets (component, region, member, device), with every value removed. Example: "From design #3 it is worth looking at:
   ADD_SPREADER on C2, D2." No value, no statement that anything is decided, no request to justify. The model reasons and chooses.
2. **The reply is kept whole:** thinking, rationale and its own ACTION and PARENT, exactly as generated. Nothing is attached or
   replaced. The harness executes that action; the current policy continues (amendment 1); the simulator's return decides.
   A_g > 0 against the unguided siblings (amendment 2) is what admits it to training, on the unmodified prompt.
3. **Sampler:** the same as the RL rollouts (T 1, top-p .95, top-k 20, presence 1.5, two requests), so the style is the 9B's own.
   Thinking capped at the family's median unguided length; a reply not closed by then is dropped.
4. **Filters:** closed; parses as a valid answer; no mention of a hint (both leak rules, on thinking and rationale). The length floor,
   the repeat, bullet, forecast-share, move-count, native, lift and greedy rules are removed: the first four came from a style the
   sampler no longer produces, the last three only made sense for an attached action. The forecast mask in the loss stays.
5. **8 candidates per state**, all that pass are stored; each draw of a state takes 2 at random without replacement.
6. **rho_g = 1.** The length parity belonged to the paired contrast that amendment 2 removed.
Unchanged: turns, held-aside 20 %, cells, quotas, retirement, KL, anchors, stopping, start weights, own target.

Published form: privileged information in the rollout prompt only, training on the plain prompt (Off-Context GRPO 2607.19313, HINT
2510.09388, which prefers short pointers to answers for the same reason). The taper 4pi/(pi+.1) bounds the weight of tokens the plain
prompt finds unlikely, which is the failure that paper reports without its correction.

---

# Final form of the guided replies (12-23, after `STAGE14_ATTACK.md`); wins over the section above where they differ

1. **Hint content.** Parent, verbs and targets, plus what makes the move what it is, computed from the stored move against its parent
   design: material and sheet type verbatim; rotation angle verbatim; for every numeric edit its direction (increase / decrease) and a
   range of the ratio, the ranges being the tertiles of the ratios of all admitted 27B moves of that family, written as numbers
   ("by a factor of 1.4 to 2.6"); for a placement or sink move the named board cell the part goes to, and the direction when it stays in
   its cell. No exact value or coordinate.
2. **Weight of a guided token:** the importance ratio r_t = pi_theta(y_t | plain prompt) / pi_ref(y_t | hinted prompt), with the PPO clip:
   gradient weight r_t where r_t <= 1.2, zero above. pi_ref(y_t | hinted prompt) is stored at build time without the presence penalty.
   This replaces the taper 4 pi/(pi + .1), which gives .33 to 1.0 to tokens the plain prompt finds unlikely (p .01 to .20).
   Forecast mask unchanged. (Off-Context GRPO's own correction.)
3. **Admission and advantage.** A guided row trains only if its first decision is clean, D_g = 0, G_g > 0 and G_g is larger than every
   unguided G+ of the group. A_g = (G_g - J_K(unguided G+)) x the cell's multiplier, J_K the pass@K value of the unguided siblings with
   the cell's K. Two admitted rows of one state count one half each. Reason: with a negative mean of D the earlier rule trained refused
   or useless guided rows, and it kept paying on states the model already solves.
4. **Retirement** counts only on updates where a guided sibling has G_g > 0 and D_g = 0.
5. **Text filters on the plain prompt:** closed; valid parse; both leak rules; distinct moves >= q25 of the cell; mean likelihood of the
   thinking >= q25 of the unguided replies; and the greedy answer after this thinking, on the plain prompt, names the reply's OWN parent
   and verb set. The last one removes replies whose action came from the hint and not from the thinking.
6. **First decision checked at build time** on CPU: accepted by the environment (not refused, not a revisit), and for T1pub|improve the
   structural gate holds.
7. **Thinking cap = the median unguided length of the cell**, not of the family. Gemini's q75 is not taken: after stage 13 the guided rows
   must not be a source of longer replies.
