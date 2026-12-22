# Stage 13 Design v2 (`sgo1`): Simulator-Gated, Stop-Decoupled Outcome-Guided On-Policy Distillation on `T4` + `T1pub` with Un-Diluted `T2pub` + `T3` Anchoring

Scope: method and data only. Complete in itself. Starts from `merged_fcr1g17` on 4×H100-80GB (Orchard) plus 1×RTX PRO 6000 96GB (`drc` GPU 4). Reopens and supersedes `STAGE13_GEMINI.md` on facts F1–F6.

---

## 1. Reading of the Whole Record (Stages 0–12 + Facts F1–F6)

Across 12 stages on one lineage, the stages that moved held-out readings beyond their standard error were:
- **Stage 0 (`cs3`, SFT from base 9B):** T3 `.425 → .633`, T4 `.348 → .597` (stage `.616`), T2pub `.612 → .694`, T1pub `.234 → .371`.
- **Stage 2 (`rs1k2`, repair RL, 18 updates):** own target `T1pub (a) +.024 (.009; .014)` vs `lab27 step 8`; side `T4 +.047 (.025; .030)` (bringing line vs `cs3` to `T4 +.080 (.023; .018)`).
- **Stage 3 (`t4d1p`, 36 updates; parallel `t4d1c`, 38 updates from `cs3`):** `t4d1c` vs `cs3` `T4 +.052 (.028)`; `t4d1p` reached the lineage peak **T4 `.709` stage / `.687` raw (`+.092 (.025)` vs `cs3`, `(b) +.050 (.014)`)**.
- **Stage 5 (`imp1`, 18 updates):** reached lineage peak **T1pub `.494` (`+.123 (.045; .012)` vs `cs3`, 4/0 circuits)** and raised T2pub `+.027 (.019)` to `.722`.
- **Stage 6 (`pkb1`, 18 updates):** own target **`T4 (b) +.031 (.013; .009)`** vs `imp1g17`, restoring T4 to `.687` stage while holding T2pub flat (`−.001 (.014)`).
- **Stage 9 (`fcr1g17`) on `T2pub` (side gain, 0 T2pub starts):** **`T2pub +.031 (.015; .014)`** vs `pkb1g18`, reaching lineage peak **`.752` (`+.058 (.027; .007)` vs `cs3`)**.

By contrast, **Stages 7–12 (`txr1`, `exr1`, `fcr1`, `cbr1`, `mfr1`, `cbd1`) all produced null or negative readings on their own held-out targets**: `txr1` T1pub `(b) −.023 (.026)`, `exr1` T3 `(b) −.001 (.017)`, `fcr1` T3 `(b) +.001 (.017)`, `cbr1` T3 `(b) +.007 (.011)`, `mfr1` T3 `(b) −.006 (.011)`, and `cbd1` T4 finished `S_40 −.019 (.021)` (with `T2pub −.138 (.023)`, 0/10 won).

### 1.1 Five-Axis Record Synthesis and What Facts F1–F6 Change

| Axis | Stages that worked (0, 2, 3, 5, 6; `fcr1` on T2pub) | Stages 7–12 (null or regressed on own target) | New constraint from F1–F6 |
|---|---|---|---|
| **What was paid** | Clean, monotone signal (`rs1k2` crossing; `t4d1`/`pkb1` converged `fin_t4d1`). | Five of six had directly measured signal defects (`txr1` 59% in-valley / 63% infeasible repair; `exr1` finish noise `ρ = .26/.10`; `fcr1` `1.89×` write-out inflation booking 284/287 raw gains at `D = −1.27`; `cbr1` `.02` clipping saturation; `cbd1` asymmetric `+.165` vs `−.055` on condenser prose driving negative DPO margin at updates 2–19). | **F2 + F5:** Exact 248,044-token vocab/id/merge identity between `Qwen3.5-9B` and `Qwen3.8-27B` makes **dense per-token reverse-KL OPD** (`arXiv:2505.09388`, `2608.25643`) legally exact — delivering `10×` higher sample/compute efficiency and `1.5–1.8×` RL's gain on Qwen3-8B without condenser prose. |
| **Signal share per update** | Target cell carried `50–100%` of update gradient (`T4` return = 90% of `|A|`). | Target signal diluted to `3–20%` (`exr1` T3 1/5 of `|A|`; `cbr1`/`mfr1` `G+ ≥ .05` only `3.1–5.4%`; `cbd1` T2pub KL `≤ .0026` vs `.165` pair update). | **F1:** Our first Stage-13 draft (`t4m1`) repeated this exact dilution bug — injected `27B` rows carried **`~0.5%`** (`1,200–2,700` of `392,000`) of `|coeff|`, leaving `99.5%` to pure on-policy T4 RL (`+.009–.021 <= SE`). Every claimed effect must be backed by the dominant share of total `|coeff|`. |
| **Think length & updates** | `t4d1c`/`t4d1p` ran `36–38` updates; think-budget stayed `.024–.084`. | `cbr1` and `mfr1` died at update 7 on the `.15` think-budget rule (`88–89%` driven by `T1pub\|repair` + `T3\|improve`). | **F3 + `2609.20511`:** `base 27B` hits the 8,000-token budget on **`.521` T4** (median `8,000`), **`.405` T1pub** (`7,049`), **`.604` T3** (`8,000`), **`.422` T2pub** (`7,233`), vs `fcr1g17` `.086/.054/.074/.005` (`2,759/3,498/3,077/2,080`). Any OPD method must block `</think>` length inflation **by construction**. |
| **Support & headroom** | High headroom vs SE on targeted family. | Stages 8–11 targeted `T3`, where `fcr1g17` finished `q_40 = .957` already beats `27B` (`.950`, `−.006 (.036)`). | **F4:** `27B − fcr1g17` raw `S_40` is **`T4 +.104`** (finished `q_40 +.081 (.029)`, refused `.083` vs `.186`), **`T1pub +.094`** (`11/12` vs `9/12` feas), **`T3 −.009`**, **`T2pub −.081`**. `27B` must score **only `T4` and `T1pub`**, never `T2pub` or `T3`. |
| **Hardware & parts** | Single-cluster Orchard `4×H100` + `drc` GPU 4 eval. | Offline collection / tree rollouts inflated step times (`44–72 min`). | **F6:** Per-token advantages in `verl`, all 4 prefix pools, finisher-valued training trees, and verified `27B` weights (`54 GB` bf16) are already staged on Orchard (`13.5 GB/GPU` under FSDP-4). |

**What stored numbers support vs. do not separate:**
- **Supported:** (1) Reward/loss corruption caused the nulls in Stages 7, 8, 9, 10, and 12; (2) `T3` finished-basin headroom is already saturated (`fcr1g17 .957 > 27B .950`), whereas large realizable headroom sits in **`T4` (`+.104` raw / `+.081 (.029)` finished)** and **`T1pub` (`+.094` raw / `11/12` vs `9/12` feas)**; (3) `t4m1` v1's `0.5%` off-policy share could not produce its claimed `+.040–.059` gain; (4) `27B` and `9B` share exact token IDs (`248,044`) while differing in chat templates and `2.5–3×` thinking length.
- **Not separated:** (1) Whether `fcr1g17`'s `+.031` side gain on `T2pub` came from shared-weight conservatism vs. drift; (2) The micro-mechanism of the `j ≥ 1` think-budget rise in `cbr1`/`mfr1` beyond budget-end group exemption; (3) In `cbd1`, how much of `S−`'s surge came from `0.23` within-pair 4-gram overlap vs. condenser register; (4) Whether LoRA (`r = 64`) matches full-parameter OPD asymptotic gain on this model (all F5 OPD papers leave LoRA unstated; our lineage record shows `LoRA r = 64` moved `base 9B → cs3` by `+.14–.25` across all 4 families).

---

## 2. Reopened Method Selection (Seven Methods & Combinations, with Signal Shares and Expected Effects)

All methods and combinations are reopened under F1–F6. Source status is marked explicitly: `[F5 full text 12-22]`, `[stored file]`, or `[from memory]`.

### 2.1 Candidate Methods Evaluated

1. **Plain Un-Gated Token-Level OPD (`GKD` / `Qwen3 OPD` / `Prefix-Replay OPD`) — DROPPED.**
   The 9B student generates on-policy rollouts on stored prefixes while `base 27B` scores every token via reverse-KL advantage $A_t = \log \pi_{27\text{B}}(y_t) - \log \pi_\theta(y_t)$ (`arXiv:2505.09388` §4.7 Table 21, `arXiv:2607.04763`, `arXiv:2608.25643` `[F5 full text 12-22]`; `arXiv:2306.13649` §2 `[stored file]`). **Dropped despite F2** for three concrete defects: (i) under F3, `27B` hits 8,000 tokens on `52.1%` of T4 and `40.5%` of T1pub (`median 8,000 / 7,049` vs `fcr1g17 2,759 / 3,498`), so teacher–student disagreement on `</think>` drives length inflation straight through the `.15` stop rule (`arXiv:2609.20511` `[F5 full text 12-22]`); (ii) without simulator gating, it copies `27B`'s `8.3%` T4 refusals, `17–30.7%` crossing refusals, and losing basin moves, and degrades on `9B` histories far from `27B`'s own (`arXiv:2607.04763`, `arXiv:2609.35319` `[F5 full text 12-22]`); (iii) applying it to `T2pub` (`−.081`) or `T3` (`−.009`) regresses both held families (F4).

2. **Pure On-Policy Focused `T4` Multi-Turn RL with `27B` Beam-Tree Resets (`Go-Explore` / `R3`) — DROPPED.**
   `100%` on-policy `H = 4` RL on `T4` starting from intermediate states along stored `27B` Stream-1 trees, zero `27B` token signal (`arXiv:2004.12919` Phase 1 `[stored file]`; `arXiv:2402.05808`, `arXiv:2204.02372` `[from memory]`). **Dropped on effect vs. SE:** at `100%` of RL `|coeff|`, pure on-policy T4 RL plateaued at `.687–.709` stage across `t4d1p` (36 updates) and `pkb1` (18 updates) — only **`+.009 to +.021`** above `fcr1g17` (`~.698` stage / `.678` raw), sitting at or below **`SE_prob = .021`**, and leaving `T1pub` untouched (`0`).

3. **Corrected Offline Preference Optimization (`IPO` / Symmetric Length-Normalized `DPO`) — DROPPED.**
   Replaces Stage 12's asymmetric `DPO + LUFFY` with symmetric bounded `IPO` (`arXiv:2310.12036` `[from memory]`; `arXiv:2305.18290` §4 `[stored file]`). **Dropped:** retains Stage 12's unresolvable offline-thought Catch-22 (condenser prose is never adopted by 9B; raw `z_27B` vs `z_9B` hands pairwise DPO a `100%` length shortcut of `8,000` vs `2,759` tokens per F3), carries no online rollout correction, and is strictly dominated by online OPD under F2 + F5. Expected T4 effect: `≤ +.015` (`< SE_prob`).

4. **Filtered Raw-`27B` SFT (`RFT`) + Weight Merging (`WiSE-FT` / `TIES`) — DROPPED.**
   Cross-entropy SFT on clean `<= 6,400`-token `27B` Stream-1 winners merged linearly into `merged_fcr1g17` (`arXiv:2308.01825`, `arXiv:2109.01903`, `arXiv:2306.01708` `[from memory]`). **Dropped:** unbounded $1/\pi_\theta$ forward-KL overwrites RL (`T2pub`, `T3`), discards `26–52%` of the hardest `> 6,400`-token `27B` turns (F3), imports foreign `5,000+`-token style, and forbids held-out tuning of merge weight `α` under the one-run/one-reading rule.

5. **FINALIST 1 — Rebalanced Hybrid On-Policy T4 RL + Off-Policy `LUFFY` Trajectory Injection (`t4m1-rebal`) — DROPPED.**
   Repairs F1's `0.5%` defect in `t4m1` v1 by separating the off-policy `LUFFY` loss term (`arXiv:2504.14945` §§3.1–3.2 `[stored file]`) over clean `<= 6,400`-token `27B` Stream-1 T4 trajectories (`pool_t4_s1` raised to `50%` of starts) with its own normalizer so signal shares become **`40%` off-policy `27B` `LUFFY` + `45%` on-policy `T4` RL + `15%` un-diluted `T2pub`/`T3`/`T1pub` anchor KL**.
   - *Expected effect from stored numbers:* `45%` on-policy T4 RL contributes `0.45 × (.009–.021) = +.004–.009`; `40%` off-policy `27B` `LUFFY` on the `~48–74%` of turns surviving `<= 6,400` filtering captures `~25–40%` of the remaining `+.095` finished `S_40` gap (`+.021–.036`) -> **T4 finished `S_40` total `+.025 to +.045`** (`1.2–2.1× SE_prob = .021`); **`T1pub` `0`**.
   - *Why dropped against Finalist 3:* Scaling off-policy `27B` `<think>` prose (`4,500–6,400` tokens) up `80×` (from `0.5%` to `40%` of `|coeff|`) imports `27B`'s verbose prose/format directly into `9B` (risking Stage 12's `+1,014`-token shift and bullet bloat), discards `26–52%` of the hardest `27B` turns where `L_think > 6,400`, delivers sparse trajectory-scalar credit instead of dense per-token credit, and leaves `T1pub` (`.377` vs `27B .471`) completely unaddressed.

6. **FINALIST 2 — Joint Simulator-Gated Stop-Decoupled OPD + Finisher-Oracle RL (`sgo_rl1`) — DROPPED.**
   Combines Finalist 3's stop-decoupled outcome-gated OPD on `T4` + `T1pub` (`55%` of `|coeff|`: `37%` T4 + `18%` T1pub) with simultaneous trajectory-level finisher-oracle RL advantage (`A_RL` + `u_i`, `28%` of `|coeff|`) and un-diluted `T2pub`/`T3`/target KL anchors (`17%` of `|coeff|`), followed by Stage 14 pure RL (`arXiv:2505.09388`, `2609.35319`, `2608.25643` `[F5 full text 12-22]`; `arXiv:2505.15201`, `2510.15110` `[stored file]`).
   - *Expected effect from stored numbers:* Diverting `28%` of `|coeff|` from dense OPD (`55%` vs Finalist 3's `73%`, a `0.75×` scaling of the primary high-headroom signal) into on-policy RL (`+.009–.021` at `100%` -> `+.002–.006` at `28%`) yields **T4 finished `S_40` total `+.038 to +.056`** (`1.8–2.7× SE_prob`) and **`T1pub` raw `S_40` `+.032 to +.048`**.
   - *Why dropped against Finalist 3:* Strictly lower expected Stage-13 effect than dedicating `73%` of `|coeff|` to dense outcome-gated OPD, introduces competing trajectory-scalar vs. token-level advantage scales (`exr1`/`mfr1` variance risk), and blurs the clean `12-14` / `12-02` / `arXiv:2604.23747` (`[stored file]`) separation between teacher distillation (Stage 13) and pure RL (Stage 14).

7. **FINALIST 3 — Simulator-Gated, Stop-Decoupled Outcome-Guided OPD (`sgo1`) on `T4` + `T1pub` with Un-Diluted `T2pub` + `T3` Reverse-KL Anchoring (Followed by Stage 14 Pure RL `rl14`) — KEPT AND PICKED.**
   Runs **on-policy distillation** strictly on `9B`'s own `j = 0` replies (100% `9B`-native concise voice; zero foreign `27B` prose ever trained on!) started from **simulator-verified winning states of the stored `27B` Stream-1/2 finisher-valued trees** on `T4` and `T1pub` (keeping `27B` on-distribution, `arXiv:2607.04763` `[F5 full text 12-22]`). Multi-step student continuations (`H = 4` on `T4`/`T1pub|improve`, `H = 6` early-stop on `T1pub|repair`) execute in the real simulators/finishers (`fin_t4d1`, `fcr1x`, `op1p`) to compute an exact **leave-one-out outcome gate** $g_{-i}(s_k)$ (`arXiv:2609.35319` + unbiasedness of `arXiv:2608.25643` `[F5 full text 12-22]`) plus a per-rollout simulator veto against copying refused/regressing moves. Inside `<think>`, **exact stop-decoupled conditional reverse-KL** ($\partial \mathcal{L}_{\text{OPD}} / \partial \ell_{\theta,\texttt{</think>}} \equiv 0$ identically), a `6,400`-token OPD cutoff, exact `50/50` answer:think span parity, a per-trajectory `</think>` Bernoulli KL lock to `fcr1g17`, and DAPO Eq. 13 overlong/refusal penalty `u_i` block F3 / `2609.20511` length inflation **by construction**. `T2pub` and `T3` receive **zero** `27B` signal and are locked to `fcr1g17` via **un-diluted per-family reverse-KL (`β_anc = 0.50`)**. Primary sources: `arXiv:2505.09388` §4.7 Table 21, `arXiv:2607.04763`, `arXiv:2609.35319`, `arXiv:2608.25643`, `arXiv:2609.20511` `[F5 full text 12-22]`; `arXiv:2503.14476` §3.4 Eq. 13, `arXiv:2509.04259` §§4–5, `arXiv:2505.24864` §2.3.1, `arXiv:2306.13649` §2, `arXiv:2604.23747` `[stored file]`.

### 2.2 Side-by-Side Finalist Comparison (Signal Shares & Expected Effects)

| Finalist | Share of total `|coeff|` producing effect | Expected `T4` finished `S_40` (`SE_prob = .021`) | Expected `T1pub` raw `S_40` (vs `fcr1g17 .377`) | `T2pub` / `T3` protection | Length / `.15` stop risk | Decision |
|---|---|---|---|---|---|---|
| **1. Rebalanced `t4m1-LUFFY`** | `40%` off-policy `27B` LUFFY + `45%` on-policy T4 RL + `15%` anchor KL | **`+.025 to +.045`** (`1.2–2.1× SE`) | `0` (held only) | `15%` un-diluted KL | **Medium–High** (`40%` weight on `4.5–6.4k` foreign 27B prose; drops `26–52%` hardest turns) | DROPPED |
| **2. Joint `sgo_rl1` (OPD + RL)** | `55%` stop-decoupled OPD (`37%` T4, `18%` T1pub) + `28%` RL (`A_RL + u_i`) + `17%` KL anchors | **`+.038 to +.056`** (`1.8–2.7× SE`) | **`+.032 to +.048`** | `14%` un-diluted `T2pub`/`T3` KL (`β_anc = 0.50`) | **Low** (stop-decoupled + DAPO) | DROPPED |
| **3. `sgo1` (Simulator-Gated Stop-Decoupled OPD)** | **`73.0%`** stop-decoupled OPD (**`48.5%`** T4, **`24.5%`** T1pub) + **`9.5%`** DAPO refusal/length + **`17.5%`** KL anchors (`7.5%` T2pub, `7.5%` T3, `2.5%` target + stop lock) | **`+.048 to +.068`** (**`2.3–3.2× SE`**) | **`+.042 to +.061`** (`.377 → .419–.438`) | **`15.0%`** un-diluted `T2pub`/`T3` KL (`β_anc = 0.50`, pins `kl ≤ .005`) | **Lowest by construction** (`∂L_OPD/∂ℓ_</think> ≡ 0`, `100%` 9B-native tokens, `6,400` cutoff, stop-KL lock, DAPO `u_i`) | **PICKED** |

---

## 3. Full Specification of Stage 13 (`sgo1`)

### 3.1 Start Checkpoint, Frozen Teacher, Adapter, and Environment

- **Start checkpoint (`π_ref`):** `$R9/merged_fcr1g17` (merged and SHA1-verified on Orchard; held-out think-budget rates `.054 / .005 / .074 / .084`; holds Criterion 1 on `T4 +.081 (.023)` and `T2pub +.058 (.027; .007)`, `T3` finished `q_40 = .957`).
- **Frozen teacher (`π_T`):** `base Qwen3.8-27B` rev `1d4bf0f2` (already `32/32` sha256-verified on Orchard `$R9/cbd1_s1/hf`, copied to node-local `/tmp/cbd1_s1_27b` in `20 s`, `PATH_STAGE12_CBD1_S1.md`).
- **Adapter & optimizer:** Fresh LoRA (`r = 64, alpha = 128`, all 248 attention/MLP linear modules, `~220 M` trainable params) on `merged_fcr1g17`; fresh AdamW (`lr = 1e-5`, betas `[0.9, 0.95]`, grad-clip `1.0`, `bypass_mode: true`, strictly **1 optimizer step per update** via `ppo_mini_batch_size = 256` prompts = `1,024` rows `>> 224` trained rows).
  - *Explicit LoRA note (F5):* Published OPD papers (`2505.09388`, `2607.04763` at `lr = 1e-6`) do not state LoRA and use full-parameter updates. Here `LoRA r = 64, alpha = 128` is retained to keep `disable_adapter()` reference passes, `28 s` vLLM weight sync, `440 MB` checkpoints, and stronger retention on `T2pub`/`T3`, with `lr = 1e-5` (`10×` `2607.04763`'s `1e-6` full-FT LR, matching both the standard `10×` LoRA-to-full-FT LR scaling and the lineage's proven RL LR). On this exact 9B model, `LoRA r = 64` moved `base 9B → cs3` by `+.14` to `+.25` across all 4 families, confirming ample capacity.
- **Environment & prompt contract:** Unchanged `harness_rs1` (commit `55159df`, format-v2 prompt, `think_budget = 8,000`, `answer_cap = 1,024`, `k_recent = 3`, `B = 40` calls; zero new actions, zero element hints, zero witness reads). All training data is strictly `split == "train"`.

### 3.2 Which Contexts Are Sampled & How `27B`'s Prompt Is Built (Task 3.1)

Built on CPU (`~3–5 min`, `$0.00` API cost, zero new `27B` rollouts) strictly from assets already on disk (F6):

1. **Verified `T4` and `T1pub` OPD Context Pools (`pool_sgo_t4`, `pool_sgo_t1`, extracted from stored `27B` finisher-valued Stream-1 and Stream-2 trees):**
   - Scan all stored `split == "train"` `27B` beam-search roots on **`T4`** (`88` boards: `47` improve + `41` repair) and **`T1pub`** (`9` circuits × `3` roots = `27` roots), plus any stored verified Stream-2 `T4`/`T1pub` `27B` trees.
   - **Deterministic Horizon-Matched Context Admission (only simulator-verified winning teacher states enter):**
     - For any candidate decision prefix $s_k$ (at episode call $c_k$, with remaining budget $40 - c_k \ge H_f$) along a stored `27B` winning branch, compute the teacher's horizon-matched outcome $R_T(s_k) = G^+(\tau_T[c_k : c_k + H_f])$ and $D_T(s_k) = D(\tau_T[c_k : c_k + H_f])$ over the **exact same horizon $H_f$** (`4` on `T4|improve`, `T4|repair`, `T1pub|improve`; `6` on `T1pub|repair`) and exact same simulator/finisher operator used for the student rollout. Admit $s_k$ **iff**:
       1. **$R_T(s_k) > 0$ and $D_T(s_k) = 0$** within that exact $H_f$-call window:
          - `T4|improve`: `fin_t4d1` (`hw` mode) utility gain above A9 residual, $D = 0$;
          - `T4|repair` & `T1pub|repair`: pure raw-feasibility crossing `fcr1x` ($R_T(s_k) = w(c_{\text{feas}}^T)\, q_{\text{join}} > 0$);
          - `T1pub|improve`: `op1p` (`t1tree.value`, `M` fixed) strict gain $O(d_{\text{end}}) > O(d_{\text{start}})$, $D = 0$.
       2. $s_k$ lies on the **DAG-ancestor causal chain** $\mathcal{A}(d^*)$ (or $\mathcal{A}(d_{\text{feas}})$) of the node credited in $R_T(s_k)$, and `27B`'s own action $a_k^T$ at $s_k$ was **clean** (not refused, not malformed, not revisit, not post-arrival in-class continuous polish).
     - **Explicitly excluded:** all `no_gain` stop stages, all losing branches, all never-feasible roots (e.g. `Yan_AZ r0`), all prefixes more than $H_f$ calls before a gain/crossing (zero horizon mismatch between teacher and student!), and every refused or malformed `27B` turn.
     - **Why this satisfies `arXiv:2607.04763`:** Every Stream-1 prefix $s_k$ is an unbroken `harness_rs1` history produced by `27B` itself (starting from the exact same `design0` that `9B` sees, including `100%` of the `41` `T4|repair` `design0` roots since `27B` crosses `22/22` in `1–4` calls in `CBD1_S1_MOVES.md §5`), so `π_27B(· | x_T(s_k))` is evaluated strictly **on-distribution** (`~900–1,050` verified `T4` turns across 88 boards [`~95` repair + `~850` improve]; `~400–600` verified `T1pub` turns across 27 roots of all 9 circuits).
   - **Fixed-vs-Retirable Split (`50/50` matching Stages 6–11):** Deterministically partition the verified states of each cell `50%` into a stationary **`fixed`** subset (never retired; sole population logged by `progress.jsonl`) and `50%` into a **`retirable`** subset (retires a state once all 4 student siblings match/beat $R_T(s_k)$; if all retirable states in a cell retire, leftover retirable slots draw lowest-attainment unmastered states from the fixed half without altering the fixed-slot progress log).
2. **Held-Family Anchor Pools (reused verbatim, zero `27B` scoring, zero simulator calls):**
   - **`T2pub|anchor`:** `mfr1_prep/anchor_t2pub/pool.jsonl` (`3,448` prefixes across all 50 training airfoils).
   - **`T3|anchor`:** `pool_pkb1` (`1,416` prefixes = `1,084` improve + `332` repair across `146` training frames).
3. **Exact Construction of `27B`'s Prompt `x_T` vs. `9B`'s Prompt `x_S` (handling F2's chat-template difference):**
   - At every target state $s_k$, `harness_rs1` produces one identical `messages = [{"role": "system", ...}, {"role": "user", ...}]` list (same problem spec, design table, `k_recent = 3` recent designs, zero prior `<think>` traces).
   - **`9B` prompt:** `x_S = tokenizer_9B.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, enable_thinking=True)`. `9B` generates response token IDs `y_i = (y_{i,1}, ..., y_{i,L_i})` directly after `x_S`.
   - **`27B` prompt:** `x_T = tokenizer_27B.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, enable_thinking=True)` — matching the exact `done_c2`/`beam_collect.py` chat rendering under which `27B` achieved `.782` (T4) and `.471` / `11/12` (T1pub).
   - **Exact `<think>` boundary alignment:** Deterministically reconcile the `<think>\n` opening token(s) at the end of `x_S` vs `x_T` (if `x_S` ends with `<think>\n` and `x_T` does not, append the shared `<think>\n` IDs to `x_T`; if `x_T` includes `<think>\n` and `y_i` begins with it, strip that prefix from `y_i` when concatenating `x_T + y_i`) so that position `1` of the scored response `y_i` is the **identical first content token inside `<think>`** for both models.
   - **Shared-vocab token mask (F2):** Both models share exact IDs `0..248,043` (identical vocab, merges, pre-tokenizer, normalizer; output dim `248,320`). Any token ID outside the shared `248,044`-token intersection (i.e., `27B`'s 7 extra audio/tts IDs, never emitted by `9B` text) carries OPD mask `0`.

### 3.3 What the Simulator Decides so `27B`'s Wrong Moves Are Not Copied (Task 3.4)

The simulator governs `sgo1` at **three deterministic levels** (`arXiv:2609.35319` + `2608.25643`):

1. **Pre-Training State Veto (from the stored finisher-valued trees, §3.2):**
   Any state where `27B`'s beam search failed, had `no_gain`, was refused, was malformed, or regressed `D < 0` is **never admitted** to `pool_sgo_t4` / `pool_sgo_t1`. Thus `27B`'s losing branches, `no_gain` ends, and crossing refusals (`17–30.7%`) never enter the teacher pool.
2. **Online Multi-Step Student Verification & Leave-One-Out Outcome Gate (`g_{-i}(s_k)`):**
   At each sampled start $s_k$, `9B` generates **`N = 4`** independent multi-step continuations $\tau_1, \dots, \tau_4$ (`H = 4` on `T4|improve` / `T4|repair` / `T1pub|improve`; `H = 6` early-stop on `T1pub|repair`) executed in the exact simulator and converged finisher (`fin_t4d1` `hw` mode, `fcr1x`, `op1p`) to obtain each sibling's true multi-step return $R_i = G^+_i \ge 0$ and displacement $D_i \le 0$ (with **model-failure override** `R_i ← 0` if any turn of $\tau_i$ hits `L_think >= 8,000`, is malformed, or is refused).
   - **Only turn `j = 0` (`y_{i,0}`)** is scored by `27B` and trained (`j = 0` sits directly on `27B`'s verified prefix $s_k$, eliminating `2607.04763` multi-turn history drift, while turns `1..L_i-1` serve as the exact Monte Carlo outcome verifier of `j = 0`!).
   - For each sibling $i \in \{1, 2, 3, 4\}$, compute the **leave-one-out** student mean return over the other 3 siblings and the exact outcome gate:
     $$\bar{R}_{S,-i}(s_k) = \frac{1}{3} \sum_{m \ne i} R_m, \qquad g_{-i}(s_k) = \operatorname{clip}\!\left(\frac{R_T(s_k) - \bar{R}_{S,-i}(s_k)}{R_T(s_k)},\; 0,\; 1\right).$$
     - Where the student fails ($\bar{R}_{S,-i} = 0$) and `27B` succeeded ($R_T > 0$): **`g_{-i} = 1.0`** (maximum dense OPD weight — solving RL's zero-contrast hard-state stall!).
     - Where the student already matches or beats `27B` ($\bar{R}_{S,-i} \ge R_T$): **`g_{-i} = 0.0`** (auto-retires `27B` so `9B` keeps its own concise solution!).
     - Because $\bar{R}_{S,-i}$ is statistically independent of $y_{i,0}$, `2608.25643`'s exact unbiased reverse-KL expectation holds on all valid rollouts.
3. **Per-Rollout Simulator Sign Rule on Rejected & Clean-Winning Moves:**
   Even on a verified state $s_k$, unconditional `π_27B` can still assign nonzero probability to an occasional bad/refused move (`8.3%` on T4). The simulator prevents copying it on `y_{i,0}` by three exact rules:
   - **`budget_any(i)`** (any turn of $\tau_i$ hit `L_think >= 8,000`): set **`g_eff(i) = 0`** (zero OPD; receives pure negative DAPO penalty `u_i < 0`).
   - **`bad_0(i)`** (turn `j = 0` was **refused** by `harness_rs1`/`env.apply`, **malformed**, or caused **`D_i < 0`**): on the answer span $\mathcal{A}_i$, clamp **`Δ_ans ← min(0, Δ_ans)`** (so `27B` can **NEVER** push a simulator-rejected or basin-regressing action UP, while `u_i < 0` pushes it strictly DOWN!).
   - **`win_clean(i)`** (`R_i >= R_T(s_k)`, `D_i == 0`, valid, not refused, `L_think <= 6,400`): on $\mathcal{A}_i$, clamp **`Δ_ans ← max(0, Δ_ans)`** (so `27B` can **NEVER** suppress a clean, concise student move that the simulator proved already matches or beats `27B`!).

### 3.4 Exact Tokens Scored, Length Control by Construction (Task 3.2), and Held-Family Anchoring (Task 3.3)

Partition each trained `j = 0` reply $y_i = (y_{i,1}, \dots, y_{i,L_i})$ at the shared closing token $t_{\text{close}}$ (`</think>`, ID `STOP_ID`) into think span $\mathcal{Z}_i = \{1, \dots, t_{\text{close}} - 1\}$ (capped active subset $\mathcal{Z}_i^{\le 6400} = \{t \in \mathcal{Z}_i : t \le 6{,}400\}$), stop tokens $\{t_{\text{close}}, L_i\}$, and answer span $\mathcal{A}_i = \{t_{\text{close}} + 1, \dots, L_i - 1\}$. Let $m^{\text{fc}}_{i,t} \in \{0, 1\}$ be `impl_cbd1` Amendment 10's deterministic `forecast_spans` sentence mask (`0` on matched solver-forecast sentences, `1` elsewhere).

#### How Thinking Length Stays Under `.15` by Construction Given F3 (Five Mutually Reinforcing Locks)

By the exact Chain Rule of KL Divergence, at any `<think>` position $t$ where $p^{\text{stop}} = \pi(\texttt{</think>} \mid c)$:
$$D_{\text{KL}}\!\left(\pi_\theta \,\|\, \pi_T\right) = \underbrace{D_{\text{KL}}\!\left(\operatorname{Bern}(p_\theta^{\text{stop}}) \,\|\, \operatorname{Bern}(p_T^{\text{stop}})\right)}_{\text{stop-decision KL (F3 / 2609.20511 inflation)}} \;+\; (1 - p_\theta^{\text{stop}})\,\underbrace{D_{\text{KL}}\!\left(\pi_\theta^{\text{cont}} \,\|\, \pi_T^{\text{cont}}\right)}_{\text{conditional content KL (physical reasoning)}}.$$
`sgo1` surgically **splits** these two terms — sending **content** to `27B` and **stopping** to `fcr1g17`:

1. **Exact Stop-Decoupled Conditional Log-Probs on `<think>` ($\partial \mathcal{L}_{\text{OPD}} / \partial \ell_{\theta,\texttt{</think>}} \equiv 0$ identically!):**
   On every token $t \in \mathcal{Z}_i^{\le 6400}$, define the `</think>`-masked conditional log-probabilities over $\mathcal{V} \setminus \{\texttt{</think>}\}$:
   $$\log \pi_\theta^{\text{cont}}(y_{i,t} \mid x_S, y_{i,<t}) = \ell_{\theta, y_{i,t}} - \log \sum_{v \ne \texttt{</think>}} e^{\ell_{\theta, v}}, \qquad \log \pi_T^{\text{cont}}(y_{i,t} \mid x_T, y_{i,<t}) = \ell_{T, y_{i,t}} - \log \sum_{v \ne \texttt{</think>}} e^{\ell_{T, v}},$$
   and set $\Delta_{i,t}^{\text{think}} = \operatorname{sg}\!\bigl(\log \pi_T^{\text{cont}}(y_{i,t}) - \log \pi_\theta^{\text{cont}}(y_{i,t})\bigr)$, differentiating strictly through $\log \pi_\theta^{\text{cont}}(y_{i,t})$ (computed directly by masking `logits[..., STOP_ID] = -inf` over `1,024`-token sequence chunks, using `~1 GB` peak logit memory with zero `log1mexp` cancellation error). Because $\ell_{\theta,\texttt{</think>}}$ does not enter $\log \pi_\theta^{\text{cont}}$, **`27B` exerts literally ZERO gradient on the `</think>` logit at every position inside `<think>`**, while preserving `2608.25643`'s exact reverse-KL gradient $-\nabla_\theta D_{\text{KL}}(\pi_\theta^{\text{cont}} \| \pi_T^{\text{cont}})$ on all physical reasoning tokens!
2. **Hard Exclusion of `</think>`, EOS, Over-`6,400` Tokens, and Budget-Ended Rollouts from OPD:**
   OPD weight is identically `0` at $t = t_{\text{close}}$ (`</think>`), at $t = L_i$ (`<|im_end|>`), at all `<think>` positions $t > 6{,}400$ (`L_max - L_max/5`, DAPO §3.4 Eq. 13), and across the entire trajectory whenever `budget_any(i)` is true (`g_eff = 0`).
3. **Exact Analytic Per-Trajectory Stop-Hazard Bernoulli KL Lock to `fcr1g17` (`\mathcal{L}_{\text{stop}}`):**
   Across all positions $t \in \mathcal{Z}_i \cup \{t_{\text{close}}\}$, minimize exact analytic $\frac{\beta_{\text{KL}}}{|\mathcal{G}_{\text{tgt}}|} \sum_i \sum_t D_{\text{KL}}\bigl(\operatorname{Bern}(p_\theta^{\text{stop}}(t)) \,\|\, \operatorname{Bern}(p_{\text{ref}}^{\text{stop}}(t))\bigr)$ (`β_KL = 0.05`, normalized per trajectory since $\sum_t p^{\text{stop}}(t) \approx 1$). Against `0` opposing OPD gradient on `</think>`, this pins `9B`'s stopping hazard tightly onto `fcr1g17` (`median 2,759` T4 / `3,498` T1pub, budget rate `.086 / .054`).
4. **Length-Invariant 50/50 Span-Balanced OPD Weights (`w_{i,t}^{\text{OPD}}`):**
   Let $a_i = \sum_{t \in \mathcal{A}_i} m^{\text{fc}}_{i,t}$ and $z_i = \sum_{t \in \mathcal{Z}_i^{\le 6400}} m^{\text{fc}}_{i,t}$. Set:
   $$w_{i,t}^{\text{OPD}} = \begin{cases} 1 & t \in \mathcal{A}_i,\ m^{\text{fc}}_{i,t} = 1, \\[3pt] a_i / \max(z_i, 1) & t \in \mathcal{Z}_i^{\le 6400},\ m^{\text{fc}}_{i,t} = 1, \\[3pt] 0 & \text{otherwise}. \end{cases}$$
   Total OPD mass per trajectory is $2 a_i$ — **strictly invariant to `|z_i|`** (long thoughts never gain extra gradient mass) while focusing `50%` of effective weight directly on post-`</think>` verified decision tokens (`a_i`, where `27B` has zero length bias) and `50%` on `<think>` content.
5. **DAPO Eq. 13 Soft Overlong & Refusal Penalty (`u_i`) + Live `.15` Stop Rule:**
   Even indirect continuation creep (e.g., `"Wait, let me check..."` delaying entry into `fcr1g17`'s closing states) is pushed back immediately by the trajectory-level overlong/validity penalty $u_i$ ramping linearly from `0` at `6,400` to `−0.20 σ_OPD` at `8,000` (and `−0.20 σ_OPD` on any budget-end/refusal/`D < 0`), plus the standing `.15` stop rule evaluated on both target rollouts (all turns) and anchor replies.

#### How `T2pub` and `T3` Keep `fcr1g17`'s Behaviour (Task 3.3)

`27B` is behind `fcr1g17` on `T2pub` (`−.081`) and `T3` (`−.009` raw / `−.006` finished) (F4). `sgo1` locks both families via **three exact rules**:
1. **Zero `27B` probability or prompt exposure on `T2pub` and `T3`:** Neither family ever enters $\mathcal{L}_{\text{OPD}}$ or $\mathcal{L}_{\text{val}}$ (`PG = 0`, `OPD = 0`, `0` simulator calls).
2. **Per-family separately-normalized on-policy reverse-KL (`\mathcal{L}_{\text{KL-anc}}`) at `β_anc = 0.50`:** `16` distinct training airfoils (`T2pub`) and `16` distinct training frames (`T3`) generate fresh on-policy replies each update and divide by their **own** token count ($Z_{\text{T2pub}} \approx 40.4\text{k}$, $Z_{\text{T3}} \approx 56.8\text{k}$). Because `sgo1`'s OPD signal norm (`~0.49`) is `~10×` larger than the working RL stages' `|A_RL|` (`~0.05` where `β_KL = 0.05` held `T2pub`), scaling `β_anc = 0.05 × (0.50 / 0.05) = 0.50` preserves exact restoring-force parity — giving `~7.5%` of total `|coeff|` to `T2pub` (`~46×` stronger per token than `cbd1`'s `≤ .0026`!) and `~7.5%` to `T3` already at tiny harmless drift `kl = .005` (rising automatically to `~10%` each if `kl` hits `.010`), pinning `fcr1g17`'s `T2pub .752` (`MOVE_CP` mix, `.428` step size) and `T3 .957` finished policy in place.
3. **100% `9B`-native tokens + `LoRA r = 64`:** Because zero foreign `27B` prose ever enters the loss, `sgo1` avoids the cross-family register/bullet collapse (`3.5–9×` bullets, `.41×` step size) that destroyed `T2pub` in Stage 12.

### 3.5 Exact Loss Function and Per-Token / Batch-Total `|Coefficient|` Share Table

With `bypass_mode: true` (1 optimizer step/update, so $\frac{\pi_\theta}{\operatorname{sg}(\pi_{\text{old}})}$ differentiates identically as $\nabla_\theta \log \pi_\theta$), each update minimizes:
$$\mathcal{L}_{\text{sgo1}}(\theta) = \mathcal{L}_{\text{OPD}}(\theta) + \mathcal{L}_{\text{val}}(\theta) + \mathcal{L}_{\text{KL-tgt}}(\theta) + \mathcal{L}_{\text{stop}}(\theta) + \mathcal{L}_{\text{KL-anc}}(\theta),$$
$$\mathcal{L}_{\text{OPD}}(\theta) = -\frac{1}{Z_{\text{OPD}}} \sum_{i \in \mathcal{G}_{\text{tgt}}} g_{\text{eff}}(i)\!\left[\sum_{t \in \mathcal{Z}_i^{\le 6400}} w_{i,t}^{\text{OPD}}\, \Delta_{i,t}^{\text{think}}\, \log \pi_\theta^{\text{cont}}(y_{i,t}) \;+\; \sum_{t \in \mathcal{A}_i} w_{i,t}^{\text{OPD}}\, \tilde{\Delta}_{i,t}^{\text{ans}}\, \log \pi_\theta(y_{i,t})\right],$$
$$\mathcal{L}_{\text{val}}(\theta) = -\frac{1}{|\mathcal{G}_{\text{tgt}}|} \sum_{i \in \mathcal{G}_{\text{tgt}}} \frac{\tilde{u}_i}{L_i} \sum_{t=1}^{L_i} \log \pi_\theta(y_{i,t}), \qquad \mathcal{L}_{\text{KL-tgt}}(\theta) = \frac{\beta_{\text{KL}}}{Z_{\text{tgt}}} \sum_{i \in \mathcal{G}_{\text{tgt}}} \sum_{t=1}^{L_i} D_{\text{KL}}^{\text{low\_var}}\!\bigl(\pi_\theta(\cdot \mid x_S, y_{i,<t}) \,\|\, \pi_{\text{ref}}(\cdot \mid x_S, y_{i,<t})\bigr),$$
$$\mathcal{L}_{\text{stop}}(\theta) = \frac{\beta_{\text{KL}}}{|\mathcal{G}_{\text{tgt}}|} \sum_{i \in \mathcal{G}_{\text{tgt}}} \sum_{t \in \mathcal{Z}_i \cup \{t_{\text{close}}\}} D_{\text{KL}}\!\bigl(\operatorname{Bern}(p_\theta^{\text{stop}}(t)) \,\|\, \operatorname{Bern}(p_{\text{ref}}^{\text{stop}}(t))\bigr),$$
$$\mathcal{L}_{\text{KL-anc}}(\theta) = \beta_{\text{anc}} \sum_{f \in \{\text{T2pub}, \text{T3}\}} \frac{1}{Z_f} \sum_{j \in \mathcal{A}_f} \sum_{t=1}^{|y_j|} D_{\text{KL}}^{\text{low\_var}}\!\bigl(\pi_\theta(\cdot \mid x_j, y_{j,<t}) \,\|\, \pi_{\text{ref}}(\cdot \mid x_j, y_{j,<t})\bigr),$$
where $\beta_{\text{KL}} = 0.05$, $\beta_{\text{anc}} = 0.50$, $Z_{\text{OPD}} = \sum_{i \in \mathcal{G}_{\text{tgt}}:\,\neg\text{budget\_any}(i)} \sum_t w_{i,t}^{\text{OPD}}$ (all non-budget target effective tokens, `~176 × 300 = 52,800` — intentionally NOT shrinking when states reach $g_{\text{eff}} = 0$, so OPD naturally anneals as `9B` masters states instead of amplifying leftover hard rows!), $Z_{\text{tgt}} = \sum_{i \in \mathcal{G}_{\text{tgt}}} L_i \approx 702.4\text{k}$, $Z_{\text{T2pub}} \approx 40.4\text{k}$, $Z_{\text{T3}} \approx 56.8\text{k}$, and $\tilde{u}_i = u_i - \frac{1}{4}\sum_{m \in \text{group}(i)} u_m$ with $|U_{\text{bad}}| = 0.20\, \sigma_{\text{OPD}}$ ($\sigma_{\text{OPD}} = \operatorname{EMA}_{\beta=0.2}(\operatorname{RMS}_{\text{eff}}(\Delta))$).

#### Exact Per-Token Magnitude and Share of Total `|Coefficient|` (Verified to 100.0%)

Evaluated at representative steady-state values (`176` active non-budget rows of `192` = `117` T4 + `59` T1pub, `a = 150`, `z = 3,100`, `w_think = 150/3100 = 0.0484`, `g_eff = 0.70`, `E|Δ_ans| = 0.90`, `E|Δ_think| = 0.50`, `σ_OPD = 0.85`, `|U_bad| = 0.170`, `p_bad = 0.25` $\implies \mathbb{E}|\tilde{u}| = 0.0638$, `kl_tgt = .010` $\implies \mathbb{E}|1 - r| = 0.141$, `20%` stop-hazard log-odds shift, `kl_anc = .005` $\implies \mathbb{E}|1 - r| = 0.100$):

| Signal source | Exact token coefficient (`−∂L/∂log π` or `−∂L/∂ℓ_stop`) | Tokens / batch | Per-token `|coeff|` ($\times 10^{-6}$) | Batch total `|coeff|` | **Share of total `|coeff|`** |
|---|---|---:|---:|---:|---:|
| **`T4` OPD answer (`a`)** | $+\dfrac{g_{\text{eff}}}{Z_{\text{OPD}}}\, \tilde{\Delta}^{\text{ans}}_{i,t}$ | `17,550` | **`11.93`** | `0.2094` | **`31.2%`** |
| **`T4` OPD `<think>` (`z`, stop-decoupled)** | $+\dfrac{g_{\text{eff}}}{Z_{\text{OPD}}}\, \dfrac{a_i}{z_i}\, \Delta^{\text{think}}_{i,t}$ (on $\log \pi_\theta^{\text{cont}}$) | `362,700` | `0.321` | `0.1163` | **`17.3%`** |
| **`T1pub` OPD answer (`a`)** | $+\dfrac{g_{\text{eff}}}{Z_{\text{OPD}}}\, \tilde{\Delta}^{\text{ans}}_{i,t}$ | `8,850` | **`11.93`** | `0.1056` | **`15.7%`** |
| **`T1pub` OPD `<think>` (`z`, stop-decoupled)** | $+\dfrac{g_{\text{eff}}}{Z_{\text{OPD}}}\, \dfrac{a_i}{z_i}\, \Delta^{\text{think}}_{i,t}$ (on $\log \pi_\theta^{\text{cont}}$) | `182,900` | `0.321` | `0.0587` | **`8.8%`** |
| ***Subtotal: Verified `27B` OPD (`T4` `48.5%` + `T1pub` `24.5%`)*** | *Exact 50/50 effective span mass; `0` on `</think>`* | *`572,000`* | — | **`0.4900`** | **`73.0%`** |
| **Target DAPO overlong + refusal/`D < 0` (`u_i`)** | $+\dfrac{\tilde{u}_i}{192\, L_i}$ (exact zero-sum over 4 siblings) | `702,400` | `0.102` (`−0.205` on bad) | `0.0638` | **`9.5%`** |
| **Target `fcr1g17` trust-region KL (`T4` + `T1pub`)** | $-\dfrac{\beta_{\text{KL}}}{Z_{\text{tgt}}}\!\left(1 - \dfrac{\pi_{\text{ref}}}{\pi_\theta}\right)$ | `702,400` | `0.010` | `0.0071` | **`1.1%`** |
| **Target exact stop-hazard Bernoulli KL (`</think>`)** | $-\dfrac{\beta_{\text{KL}}}{192}\, p_\theta(1-p_\theta)\,\Delta\text{logit}(p^{\text{stop}})$ | `~1–5` active/traj | `~10–50` at close | `0.0100` | **`1.5%`** |
| **`T2pub` un-diluted reverse-KL anchor (`β_anc = 0.50`)** | $-\dfrac{\beta_{\text{anc}}}{Z_{\text{T2pub}}}\!\left(1 - \dfrac{\pi_{\text{ref}}}{\pi_\theta}\right)$ | `40,416` | **`1.237`** | `0.0500` | **`7.5%`** |
| **`T3` un-diluted reverse-KL anchor (`β_anc = 0.50`)** | $-\dfrac{\beta_{\text{anc}}}{Z_{\text{T3}}}\!\left(1 - \dfrac{\pi_{\text{ref}}}{\pi_\theta}\right)$ | `56,800` | **`0.880`** | `0.0500` | **`7.5%`** |
| **TOTAL** | | | | **`0.6709`** | **`100.0%`** |

*(Compare to `t4m1` v1's `0.5%` teacher share: `sgo1` lifts verified `27B` signal share **`146×`** to **`73.0%`**, while lifting `T2pub` anchor per-token strength **`~46×`** above `cbd1` and pinning `T2pub`/`T3` at `15.0%` combined — scaling automatically to `~20%` if `kl_anc` reaches `.010`.)*

### 3.6 Batch Composition and Stopping Schedule

| Cell | Starts × siblings | Student rollout & simulator check | Trained rows / update | Source split (`50% / 50%`) |
|---|---:|---|---:|---|
| **`T4\|improve`** | **20 × 4** (`80` traj) | `H = 4`, converged `fin_t4d1` (`hw`), `j = 0` scored by `27B` | `80` (`j = 0`) | `10` fixed + `10` retirable from `pool_sgo_t4` (88 boards) |
| **`T4\|repair`** | **12 × 4** (`48` traj) | `H = 4` early-stop, `fcr1x` pure crossing, `j = 0` scored by `27B` | `48` (`j = 0`) | `6` fixed + `6` retirable from `pool_sgo_t4` (41 repair boards) |
| **`T1pub\|repair`** | **12 × 4** (`48` traj) | `H = 6` early-stop, `fcr1x` pure crossing, `j = 0` scored by `27B` | `48` (`j = 0`) | `6` fixed + `6` retirable from `pool_sgo_t1` (9 circuits) |
| **`T1pub\|improve`** | **4 × 4** (`16` traj) | `H = 4`, `op1p` (`M` fixed), `j = 0` scored by `27B` | `16` (`j = 0`) | `2` fixed + `2` retirable from `pool_sgo_t1` (9 circuits) |
| **`T2pub\|anchor`** | **16 × 1** (`16` rows) | `1` reply, `0` sim calls, `0` `27B`, un-diluted `β_anc = 0.50` | `16` | `16` distinct airfoils (`anchor_t2pub/pool.jsonl`, `3,448`) |
| **`T3\|anchor`** | **16 × 1** (`16` rows) | `1` reply, `0` sim calls, `0` `27B`, un-diluted `β_anc = 0.50` | `16` | `16` distinct frames (`pool_pkb1`: `12` imp + `4` rep, `1,416`) |
| **Total** | **`48` target (`192` traj) + `32` anchor** | `~690` rollout reqs, **`224` trained rows (`6.16 M` tok)** | **`224`** | Distinct `pid`s on `T4` (`20/88`, `12/41`), `T1pub\|imp` (`4/9`), `T2pub` (`16/50`), `T3` (`16/146`); round-robin distinct `(pid, root_id)` across the `27` roots of `9` circuits on `T1pub\|rep` (`12/27`) |

- **Stopping rules (both standing):**
  1. **Flat-progress rule (`progress_rule.py`):** Window **`W = 16` updates** (`16 × 192 = 3,072` target trajectories/window — exact standing `3,072`-trajectory window of Stages 3, 6, 9–11; first decision at **`3W = 48` updates**; stops when two consecutive window Welch $z$-scores $\le 1.0$). Tracked strictly on the `24` fixed starts (`16` `T4` + `8` `T1pub`) via dimensionless teacher-normalized simulator attainment $v_i = (R_i + D_i) / R_T(s_k)$ (stratum-balanced mean over `T4` and `T1pub`; retirable and anchor starts excluded).
  2. **Think-budget rule (`PATH.md:24`):** `think_end == "budget" > 0.15` for two consecutive updates on **either** the `192` target rollouts (counted over all executed turns) **or** the `32` held-family anchor replies writes `STOP_REQUEST` and ends training.

### 3.7 Compute Per Update and in Total on 4×H100-80GB + `drc` GPU 4 (Task 4)

#### Hardware Placement (Where `base Qwen3.8-27B` Sits)
- **Orchard (`4×H100-80GB`, `320 GB` HBM total) — 4-Phase Time-Sharing Across All 4 H100s (Zero Idle GPUs):**
  `base Qwen3.8-27B` (`54 GB` bf16, already verified at `$R9/cbd1_s1/hf`, staged to node-local `/tmp/cbd1_s1_27b` in `20 s`) sits **on the same Orchard node as the veRL trainer**, sharded **4-way via FSDP `FULL_SHARD`** (`param_offload=True`, frozen: **`13.5 GB/GPU`** weights + `~10 GB/GPU` activations = **`~24 GB/GPU` peak of `80 GB`**, zero KV cache, zero gradients, zero optimizer states). Host RAM holds offloaded weights cleanly (`9B` actor+LoRA+opt + `9B` ref + `27B` teacher `≈ 108 GB` of node RAM):
  1. *Phase 1 (Rollout):* `9B` vLLM `DP = 4` (1 replica/H100, `18.9 GB` weights + `~38 GB` KV pool); FSDP actor/teacher offloaded to host RAM.
  2. *Phase 2 (9B Ref Pass):* vLLM sleeps (`level = 1`); `9B` `merged_fcr1g17` (`disable_adapter()`, FSDP-4 = `4.7 GB/GPU`) scores all `224` rows, emitting `log π_ref(y_t)` and exact `p_ref^stop(t)`.
  3. *Phase 3 (`27B` Teacher Pass):* `27B` wakes into FSDP-4 (`13.5 GB/GPU`, `torch.no_grad()`, `use_cache=False`) and runs **one pure prefill forward pass** over the active OPD target `j = 0` rows (`≤ 192` rows, `x_T + y_i`), extracting exact `log π_T^cont(y_t)` (on `<think>`) and `log π_T(y_t)` (on `answer`) directly from GPU logits with zero approximation and zero `[L, V]` IPC, then offloads back to host RAM.
     *(Alternative using F6's already-tested `2×TP=2` vLLM 27B server layout on GPUs `{0,1}` and `{2,3}` with `sleep(level=1)` takes `27 GB/GPU` and uses `prompt_logprobs=5`; FSDP-4 is chosen because it uses half the VRAM per GPU, eliminates HTTP/JSON serialization, and yields exact machine-precision `p_T^stop(t)`.)*
  4. *Phase 4 (9B Actor Update):* `9B` FSDP-4 + LoRA (`r = 64`) executes 1 backward + AdamW step over all `224` rows and syncs LoRA weights (`~440 MB`) to vLLM.
- **`drc` GPU 4 (`1×RTX PRO 6000 96GB`):** Stays off the Orchard IPC critical path (separate Slurm cluster) and runs zero-idle parallel work: completes pending Criterion-2/3 baselines while Orchard trains `sgo1`, then executes `sgo1`'s full 4-family held-out evaluation (`102` episodes, `~5.5 h`) so Orchard's 4×H100 transition immediately into Stage 14 (`rl14`) with zero eval wait (`PATH.md:25`).

#### Per-Update and Total Compute Derived from Stored Orchard & `drc` Phase Rates

From `PATH_STAGE10_CBR1.md`, `PATH_STAGE11_MFR1.md`, `PATH_STAGE12_CBD1_S1.md`, and `EVIDENCE.md` (`cbr1`/`mfr1` 9B rollout `3,704–4,153` resp tok/s; 9B FSDP-4 forward `55.9–57.8 k` tok/s; 9B FSDP-4 actor `11,117–12,874` tok/s; mean total tokens/row `27.5 k`; `fin_t4d1` `2.6 s/finish`; `drc` eval `91 min / 30 ep`):

| Phase | Workload per update (`sgo1`) | Stored / derived Orchard rate | Derived wall time / update |
|---|---|---|---|
| **Rollout (`9B` vLLM `DP=4`)** | `288` (`T4\|imp`) + `120` (`T4\|rep`) + `192` (`T1\|rep`) + `58` (`T1\|imp`) + `32` (`anc`) = **`690` reqs** × `3,350` resp tok = **`2.31 M` gen tok** | `3,704–4,153` resp tok/s (`mfr1`/`cbr1`) | **`556–624 s` (`9.3–10.4 min`)** |
| **Simulators + `fin_t4d1` / `op1p` (CPU)** | `~120` `fin_t4d1` finishes (`6.5 s` on 48 CPUs) + `~240` `op1p` ngspice calls (`~2 s`); overlapped | `2.4–2.9 s/finish` (`PAGE_t4d1`) | **`< 3 s` exposed wait** |
| **`9B` Reference forward (`FSDP-4`)** | `224` rows × `27.5 k` tok = **`6.16 M` total tok** (`log π_ref` + `p_ref^stop`) | `55.9–57.8 k` tok/s (`mfr1`/`cbr1`) | **`107–110 s` (`1.8 min`)** |
| **`27B` Teacher forward (`FSDP-4`)** | `~180` active OPD `j = 0` rows × `27.5 k` tok = **`4.95 M` total tok** (`log π_T^cont` + `log π_T`) + `6 s` wake/offload | `16.0–19.3 k` tok/s (`9B fwd / 3.0`, allowing `15%` AllGather margin) | **`262–315 s` (`4.4–5.3 min`)** |
| **`9B` Actor backward + step (`FSDP-4`)** | `224` rows × `27.5 k` tok = **`6.16 M` total tok** (1 AdamW step) | `11,117–12,874` tok/s (`mfr1`/`cbr1`) | **`478–554 s` (`8.0–9.2 min`)** |
| **Sync + ckpt + adv + sleep/wake** | `28 s` (`cbr1`/`mfr1`) + `12 s` teacher/vLLM state switch | Stored `28 s` | **`40 s` (`0.7 min`)** |
| **Total per update (Orchard `4×H100`)** | | | **`1,443–1,643 s` (`24.1–27.4 min`, mid `25.7 min`)** |

- **Total Stage 13 compute:**
  - **CPU prep:** `~3–5 min` (`$0.00` API cost).
  - **Orchard `4×H100-80GB` (`3W = 48` updates, first flat-progress decision):** **`19.3–21.9 h`** (midpoint **`20.6 h`**, `~82` H100-hours — **fits inside ONE single 24-hour Orchard Slurm job**). If progress is still rising at update 48, `4W = 64` updates takes **`25.7–29.2 h`** (`1.15` chain jobs).
  - **`drc` GPU 4 (`1×RTX PRO 6000 96GB`):** **`~5.5 h`** for the 4-family held-out evaluation (`102` episodes), zero Orchard wait.

### 3.8 Reused Parts vs. New Code

- **Reused verbatim:** `$R9/merged_fcr1g17`, verified `27B` weights `$R9/cbd1_s1/hf`, stored `27B` Stream-1/2 finisher-valued trees (`T4` 88 boards, `T1pub` 27 roots), `mfr1_prep/anchor_t2pub/pool.jsonl`, `pool_pkb1`, `fin_t4d1` (`t4val.py`), `op1p` (`t1tree.value`), `fcr1x`, `harness_rs1`, `impl_mfr1` FSDP2+vLLM trainer + `agent_loop` single-turn anchor dispatch + `progress_rule.py` + `REF_EARLY_ALL = False` + `FSDP_WARM_ROWS = 4`, `impl_cbd1`'s `forecast_spans` sentence masker, and `98u`/`98w` 4-family eval + `t4d1_score.py`.
- **New code (delta on `impl_mfr1`):**
  1. `sgo1_prep/build_sgo_pools.py`: CPU extractor scanning stored Stream-1/2 `T4` and `T1pub` trees, applying the deterministic winning-stage + DAG-ancestor + clean-turn filter, computing $R_T(s_k)$, and writing `50/50` fixed/retirable pools `pool_sgo_t4` and `pool_sgo_t1`.
  2. `impl_sgo1/teacher_worker.py`: Frozen `FSDP-4` teacher scoring worker (`param_offload=True`, cloned from veRL's `ref` worker) that formats `messages` with `tokenizer_27B.apply_chat_template`, aligns the `<think>` boundary, runs one no-grad prefill forward pass on `x_T + y_i` (chunked `1,024`-token `logits[..., STOP_ID] = -inf` softmax), and returns per-token `log π_T^cont(y_t)` (on `<think>`) and `log π_T(y_t)` (on `answer`).
  3. `impl_sgo1/losses_sgo.py` & `trainer_sgo.py`: Computes leave-one-out outcome gate $g_{-i}(s_k)$ with simulator sign rules (`budget_any`, `bad_0`, `win_clean`), `50/50` span-balanced `w_OPD` masked by `forecast_spans` and `t <= 6,400`, exact stop-decoupled `log π_θ^cont` on `<think>` via chunked `logits[..., STOP_ID] = -inf`, per-trajectory stop-Bernoulli KL `L_stop` (from `p_ref^stop` extracted in the existing 9B ref pass), exact zero-sum `L_val`, and per-family un-diluted `T2pub`/`T3` anchors at `β_anc = 0.50`.
  4. `configs/b1_9b_sgo1.yaml`, `stages/98x_sgo1_9b.sh`, `stages/98y_evalsgo1_9b.sh`.

### 3.9 Every Number Set and the Rule It Follows From (Task 5)

| Parameter / constant | Value | Exact rule / stored record / theorem it follows from |
|---|---|---|
| Start `π_ref` | `merged_fcr1g17` | Standing `PATH.md:20–23` start rule (`cbr1`, `mfr1`, `cbd1` failed own targets/think/T2pub; `fcr1g17` holds `T4 +.081`, `T2pub +.058`, `T3 .957` finished) |
| Target families (`27B` OPD) | `T4`, `T1pub` | F4 exact sign rule: `27B − fcr1g17 > 0` (`T4 +.104`, `T1pub +.094`); `T3 (−.009)` and `T2pub (−.081)` excluded |
| Held anchor families | `T2pub`, `T3` | Complement of target families under F4 (zero `27B` exposure, pure reverse-KL retention to `fcr1g17`) |
| Shared vocab ceiling | `248,044` IDs | F2 exact intersection of `Qwen3.5-9B` and `Qwen3.8-27B` vocabularies (excluding 27B's 7 audio/tts tokens) |
| Sibling count `N` | `4` | Installed `rs1k`/`t4d1` sibling count (`PATH.md:124`); minimum clean leave-one-out `1/(N-1) = 1/3` variance without inflating `H=4..6` rollout cost |
| Rollout horizons `H_f` | `4` (`T4`, `T1pub\|imp`), `6` (`T1pub\|rep`) | Stored `T4D1_ITEMS:23–26` / Stream-1 4-call T4 horizon and `EVIDENCE.md:20` / Stages 7–11 6-call `T1pub\|repair` horizon |
| Target starts / update | `48` (`32` T4 + `16` T1pub) | `2:1` ratio reflecting `T4`'s primary Criterion-2 deficit & finer SE (`P = 10` vs `P = 4`); `T4` `20:12` = exact Stages 8–11 `8:5` `imp:rep` ratio; `T1pub` `12:4` = exact `3:1` repair-dominant ratio (`STAGE13_GEMINI.md §6.2`); `48 × 4 = 192` traj divides `3,072` cleanly (`W = 16`) |
| Anchor starts / update | `32` (`16` T2pub + `16` T3) | Exact Stage 12 `16` distinct prompts/held-family (`CBD1_CAUSE.md §4`); `T3` `12` imp + `4` rep = `pool_pkb1`'s `77%/23%` (`1084:332`) split |
| Fixed / retirable start split | `50% / 50%` | Exact Stages 6–11 fixed/learner pool split (`PATH.md`, `PATH_STAGE11_MFR1.md`) |
| Trained turn index | `j = 0` only | Exact `2607.04763` on-teacher-distribution prefix condition + `GiGPO §4.2` Monte Carlo continuation verifier |
| OPD `<think>` token cutoff | `6,400` | DAPO exact zero-penalty ceiling `L_max − L_max/5 = 8,000 − 1,600 = 6,400` (`arXiv:2503.14476 §3.4 Eq. 13`) |
| OPD span weights (`w_a`, `w_z`) | `1`, `a_i / z_i` | Exact 50/50 effective-mass parity between verified `answer` (`a_i`) and stop-decoupled `<think>` (`z_i`), invariant to `|z_i|` |
| Per-token OPD clip | None (unclipped) | Exact unbiased reverse-KL theorem of `arXiv:2608.25643` (`grad_clip = 1.0` bounds step norm) |
| Outcome gate `g_{-i}(s_k)` | `clip((R_T − R̄_{S,-i})/R_T, 0, 1)` | Exact leave-one-out dimensionless teacher-student gap (`arXiv:2609.35319` + `2608.25643` independence from $y_i$) |
| Validity/overlong amplitude `|U_bad|` | `0.20 × σ_OPD` | Exact installed `|U_BAD| / σ_T4 = 0.10 / 0.50 = 0.20` ratio (`mfr1` update-1 T4 scale `.481/.521`, `impl_rs1k–cbr1` `|U_BAD| = 0.10`, and DAPO `1/5` buffer ratio); `σ_OPD` EMA `β = 0.2` (`adv.py` `SCALE_BETA`) |
| Target KL & stop-KL weight `β_KL` | `0.05` | Standing lineage KL constant (`PATH.md:20–30`), applied per token on `L_KL-tgt` and per trajectory (expected stop count `1`) on `L_stop` |
| Held-family anchor weight `β_anc` | `0.50` | Exact restoring-force parity scaling: `β_KL × (E|A_OPD| / E|A_RL|) = 0.05 × (0.50 / 0.05) = 0.50` (`EXR1_CAUSE.md` / `CBD1_CAUSE.md`), pinning `kl_anc ≤ .005` |
| LoRA rank / alpha / LR | `r = 64`, `α = 128`, `lr = 1e-5` | Standing lineage adapter geometry (`248` modules) and RL LR (`10×` `2607.04763`'s `1e-6` full-FT LR); AdamW betas `[0.9, 0.95]`, `grad_clip = 1.0`, `1` step/update |
| Flat-progress window `W` | `16` updates (`3W = 48`) | Exact standing `3,072` trajectories/window rule (`3,072 / 192 = 16`, `EVIDENCE.md:27`, `STAGE6_GEMINI.md §2.4`); stop when two consecutive Welch `z <= 1.0` |
| Think-budget stop threshold | `.15` (2 consecutive updates) | Standing owner stop rule (`PATH.md:24`), monitored on both target rollouts and held-family anchors |

---

## 4. Expected Size of the Effect on Its Own Held-Out Target

**Own held-out target:** Paired **`T4` finished `S_40` total** (`t4d1_score.py`, `(a) + (b)` together, 10 held-out boards × 3 seeds = 30 episodes) of `sgo1` minus `fcr1g17`.

**Stored standard errors on this target:**
- `T4` paired finished `S_40` total: **`SE_prob = .021`** (`cbd1g19 − fcr1g17`), **`.022`** (`pkb1g18 − imp1g17`), **`.015`** (`t4d1p − rs1k2`).
- `T4` paired `(b)` finished `S_40`: **`SE_prob = .012–.013`**, **`SE_seed = .009`**.
- `T4` paired finished `q_40`: **`SE_prob = .021–.029`**, **`SE_seed = .004–.011`** (`BASELINES_C2.md`).

**Derivation from stored numbers & F1–F5:**
1. **Verified headroom (`base 27B − fcr1g17`, F4 & `BASELINES_C2.md`):**
   - `T4` raw `S_40`: `.782 − .678 = +.104`; finished `q_40`: `.876 − .794 = +.081 (.029/.011)`; finished `S_40` total headroom (`fcr1g17 ~.698 → 27B ~.795`): **`+.095 to +.100`**.
   - `T4` refusal rate: `27B .083` vs `fcr1g17 .186` (`−.103` excess refusals; `67%` on repair starts, `MFR1_CAUSE.md §2`).
2. **Conversion rate anchored to `73.0%` OPD signal share (`48.5%` on `T4`) and F5 benchmarks:**
   - Unlike `t4m1` v1 (where `27B` held `0.5%` of `|coeff|`), `sgo1` puts **`48.5%`** of total `|coeff|` directly onto dense per-token stop-decoupled `27B` OPD on `T4` (plus `~6.3%` of `|coeff|` on `T4` refusal/length suppression `u_i`).
   - In F5, `Qwen3` OPD (`arXiv:2505.09388` Table 21) recovered `1.54–1.79×` the gain of full-scale RL in `1/10` the compute, and outcome-guided OPD (`arXiv:2609.35319`) outperformed plain OPD by `+17.7` on WebShop (`28.0 → 45.7`) and `+9.6` on ALFWorld (`54.6 → 64.2`).
   - Conservatively projecting **50–70% capture** of `27B`'s verified `T4` headroom (discounted from `100%` for `9B` vs `27B` capacity, `LoRA r = 64`, and concise `<think>` length vs `27B`'s `8,000` median):
     - **Part `(a)` (repair crossing & refusal drop, closing `50–70%` of the `4.8`-call gap on the 5 repair boards, each call worth `+.0059` to `S_40`):** **`+.014 to +.020`**.
     - **Part `(b)` (deeper discrete layouts after feasibility, closing `50–70%` of the `~.068` post-feasibility finished `S_40` gap):** **`+.034 to +.048`**.
3. **Total expected effect on `T4` finished `S_40` vs. standard error:**
   $$\mathbb{E}[\Delta S_{40}^{\text{T4, total}}] = \mathbf{+.048 \text{ to } +.068} \quad \text{against } \text{SE}_{\text{prob}} = \mathbf{.021\text{–}.022}\; (\mathbf{2.3\times\text{ to }3.2\times\text{ SE}_{\text{prob}}}),$$
   with part `(b)` `+.034 to +.048` at **`2.7× to 3.8×` `SE_prob` (`.012–.013`)** and terminal finished `q_40` climbing from `.794` toward **`.835–.852`** (`+.041 to +.058` against `SE_prob = .021–.029`, `SE_seed = .004–.011`).
4. **Co-target expected effect on `T1pub` (`24.5%` of `|coeff|`):**
   - Headroom `27B − fcr1g17 = +.094` raw `S_40` (`.471` vs `.377`; `11/12` vs `9/12` feas). Capturing **45–65%** of that gap yields **`+.042 to +.061`** (`T1pub` rising to **`.419–.438`**, clearing `cs3 .371` by `+.048–.067` and positioning Stage 14 RL to beat `imp1`'s `.494`).
5. **Retention on `T2pub` and `T3` (`15.0%` combined un-diluted anchor KL at `β_anc = 0.50`):**
   - Expected drift within noise (`|Δ| < 0.5 SE_prob`), retaining `T2pub ≈ .752` (`+.058` vs `cs3`) and `T3 ≈ .957` finished / `.656` raw.

---

## 5. Agreement with Each Owner Goal Sentence and Standing Condition

- **12-10 (reach optimal basin, hand off to local numerical finisher; no terminal tuning):** Every `T4|improve` and `T1pub|improve` teacher state and student outcome gate passes strictly through converged `fin_t4d1` (`hw` mode) and `op1p` (`M` fixed), dropping all post-arrival in-class continuous polishing turns from the teacher pool and zeroing `T2pub` drag-tuning updates.
- **12-16 (balance topology improvement with stop requirement; bold new method):** Leaves behind both stalled pure on-policy RL (`+.009–.021`) and broken offline condenser DPO, introducing **stop-decoupled, simulator-gated outcome-guided OPD** — a bold method that transfers `27B`'s `+.104`/`+.094` spatial and circuit reasoning at `73%` update share while solving F3's `8,000`-token teacher length barrier analytically (`∂L_OPD/∂ℓ_</think> ≡ 0` + per-trajectory stop-Bernoulli KL lock + `6,400` cutoff + DAPO `u_i`), with zero new reply actions.
- **12-14 (one training lineage; each stage has a role):** Continues directly from `merged_fcr1g17` (`merged_fcr1g17 → sgo1 → rl14`), keeping Stage 13 cleanly focused on simulator-verified on-policy distillation (`T4` + `T1pub`) and Stage 14 cleanly focused on pure on-policy RL, with Orchard `4×H100` at `100%` utilization and `drc` GPU 4 handling eval/baselines in parallel.
- **11-25 (real physical reasoning generalizing across problem types):** Trains `100%` on `9B`'s own concise physical `<think>` reasoning guided token-by-token by `27B`'s physical reasoning on `T4` thermal layouts and `T1pub` analog circuits (zero condenser prose, zero solver forecasts via `forecast_spans`, zero element hints) while anchoring `T2pub` aerodynamics and `T3` 3-D trusses to preserve cross-domain transfer to EngiBench `Beams2D` + `HeatConduction2D`.
- **12-02 (stronger model's verified reasoning as start; claim rests on RL after it):** Uses local `base Qwen3.8-27B`'s simulator-verified states and token probabilities cleanly in Stage 13 (`sgo1`), then immediately runs pure zero-teacher RL in Stage 14 (`rl14`, §6.2) so the final performance claim rests strictly on RL beyond the distilled checkpoint.
- **12-22 ("我要的不是免责声明 我要解决问题"):** Directly resolves F1 (`0.5% → 73.0%` verified teacher share), F2 (exact shared-vocab token alignment with per-model chat templates), F3 (exact stop-logit decoupling + stop-KL lock), F4 (strict `T4`+`T1pub` targeting with `β_anc = 0.50` un-diluted `T2pub`+`T3` locks), and Stage 12's condenser/DPO failures in one clean, single-job (`~20.6 h`) stage.
- **12-18 Completion Criteria & Standing Conditions:** `$0.00` paid API cost, zero held-out/EngiBench leakage, zero forecasting gradient (`forecast_spans` masked), zero element hints, zero new actions, zero model self-judging (all gates/checks deterministic from simulator & finisher outputs), prevents RL overwrite on `T2pub`/`T3` by construction (`β_anc = 0.50` un-diluted reverse-KL + `100%` on-policy tokens), and directly advances Criteria 1 and 2 simultaneously.

---

## 6. Held-Out Target and Follow-Up RL Stage (`rl14`, Task 3.5)

### 6.1 Stage 13's Own Held-Out Target (`98y_evalsgo1_9b`)

One 4-family evaluation (`40` counted calls, `3` seeds, unchanged `harness_rs1`, `102` episodes on `drc` GPU 4):
- **Primary target family:** **`T4`** (`10` held-out v4.2 boards × `3` seeds = `30` episodes).
- **Primary reading:** Paired **finished `S_40` total** (`t4d1_score.py`: `(a) + (b)` together, per `MFR1_CAUSE.md` Amendment 5), reported with `SE_prob` and `SE_seed`.
- **Reference arm:** **`fcr1g17`** (stored `98q` episodes on Orchard).
- **Printed beside the primary target in the same single evaluation:** `T4 (a)` / `(b)` finished & raw `S_40` and terminal finished `q_40` vs `fcr1g17` / `base 27B` / `teacher` / `cs3`; **`T1pub`** `(a)`, `(b)`, total raw `S_40`, feasible count (`/12`), and finished `q_40` vs `fcr1g17` / `27B` / `cs3`; **`T2pub` retention** (`sgo1 − fcr1g17` and `sgo1 − cs3`); **`T3`** raw & finished `q_40`; and held-out think-budget rates across all four families (standing `.15` acceptance line).

### 6.2 Follow-Up Pure RL Stage: Stage 14 (`rl14`, Fulfilling `12-02`)

Because `sgo1` takes signal from `27B`'s token probabilities, the owner's `12-02` claim (*"the claim rests on the RL after it"*) requires a **pure RL stage after `sgo1`** with **zero `27B` teacher probabilities and zero off-policy `27B` tokens**.

If `sgo1` passes acceptance (`T4` finished `S_40` total `− fcr1g17 > max(SE_prob, SE_seed)`, `max_f think[f] <= .15`, and `T2pub` retains Criterion 1 vs `cs3`), **Stage 14 (`rl14`)** merges `sgo1` onto `merged_fcr1g17` (`merged_sgo1`), mounts a fresh LoRA (`r = 64, alpha = 128`) and fresh AdamW (`lr = 1e-5`, `KL = 0.05` `low_var_kl` to `merged_sgo1`), and runs **pure on-policy finisher-oracle RL** (reusing `impl_mfr1` + `sgo1`'s un-diluted anchor loss, zero `27B` worker):

- **Why pure RL works after `sgo1` where Stages 7–11 stalled:** `sgo1` shifts `9B`'s on-policy support onto `27B`'s legal multi-element `T4` layouts and `11/12`-grade `T1pub` circuit repairs at `fcr1g17`'s concise thinking lengths. `rl14` then optimizes **strictly what 1-shot `27B` distillation does not optimize**: early `S_40` arrival speed `w(c)`, converged `fin_t4d1` basin values **beyond 1-shot `27B` (`.876`)**, and Pass@1 crossing reliability on `T1pub`.
- **Active RL cells (`48` starts × `8` siblings = `384` trajectories/update; exact `3:1` / `8:5` ratios rotated to `T4` + `T1pub` per `SFT_GEMINI.md` Amendment 9):**
  - **`T4|improve`** (`20 × 8`, `H = 4`, causal turns `j <= j_end`, converged `fin_t4d1` `hw` mode, `K = 3` `sloo` + `RLOO` on `D <= 0`, `50/50` fixed `pool_pkb1` + frontier-first Go-Explore archive warm-seeded from `sgo1` rollouts + Stream-1 T4 states);
  - **`T4|repair`** (`12 × 8`, `H = 4` early-stop, all turns `j < L_i`, `fcr1x` pure crossing `w(c_feas)·q_join`, `K = 1` RLOO);
  - **`T1pub|repair`** (`16 × 8`, `H = 6` early-stop, `j = 0` only, `fcr1x` pure crossing, `K = 1` RLOO, `vs|pid|names` frontier-first UCB archive — or shifted to `T4` if `sgo1` already lifted `T1pub` past `imp1`'s `.494` and cleared `SE` vs `cs3`).
- **Advantage & length control:** Unclipped batch-wise `RMS` standardization (`impl_mfr1`), budget-closed `vids`, `σ_ref`-scaled DAPO Eq. 13 soft overlong + refusal penalty, `W = 8` flat-progress window (`8 × 384 = 3,072` trajectories/window; first decision at `24` updates), live `.15` think-budget stop rule.
- **Held-family anchors:** Un-diluted per-family `low_var_kl` (`β_anc = 0.05` at RL scale, or scaled `0.05 × (σ_ref / 0.05)` matching `sgo1`'s parity rule) on **`T2pub`** (`16` rows) and **`T3`** (`16` rows) anchored to `merged_sgo1` (holding `fcr1g17`'s `T2pub .752` and `T3 .957` finished).
- **Stage 14's own held-out target:** Paired **`T4` finished `S_40` total** vs **`merged_sgo1`** (with `T1pub` raw `S_40` & feasible `/12` beside it, plus full Criterion-1 vs `cs3` and Criterion-2 `q_fin` vs `base 27B` and `teacher`). Clearing `rl14 − merged_sgo1 > SE` and `rl14 − cs3 > SE` across all four families establishes the `12-02` RL claim cleanly and moves the lineage directly into Criteria 2 and 3 result collection (`DONE_GEMINI.md`).

---

# Coordinator gate, 12-22 17:3x: PASSED with the amendments below (they override the text above)

**Why it passes.** The teacher signal is the main part of the update (73 % by the table in 3.5, against 0.5 % in v1). It
is applied only where the one-shot 27B is ahead of fcr1g17 on held-out problems (T4 +.104, T1pub +.094). Trained tokens
are the 9B's own. Training contexts are training problems. The method is supervised; the project's claim rests on the
RL stage after it (owner, 12-02).

**What the records do not guarantee.** The capture rate of 50-70 % in section 4 is an assumption, not a derivation. The
gate form g is our own; 2609.35319 only raises one turn's weight. Thinking length is controlled at the stop token, but
content tokens can still lengthen the thought, so the .15 rule stays live.

**Amendments**
1. **Uniform token weights.** Every scored token, think or answer, has weight 1, and Z_OPD is the number of scored
   tokens of non-budget target rows. This is the published form (mean over response tokens). The 50/50 split of 3.4 item 4
   is removed: it would give an answer token about 20 times the weight of a think token; in stage 12 that ratio was 6-9
   and the reply form shifted. The sampled per-token KL gradient at a fixed context does not reward length, so the split
   is not needed for length.
2. **Rejected first turns (`bad_0`).** Delta <- min(0, Delta) on all scored tokens of the row, not only on the answer.
   `win_clean` keeps the clamp on the answer only.
3. **Sampler.** Student rollouts use the sampler of the RL stages. log-probs of both models are taken at temperature 1
   without penalties. If the RL sampler carries a presence penalty or a truncation, write it in the run record.
4. **Contexts from the 9B's own histories.** The pools take, besides the Stream-1 winning states, every admitted state of
   27B trees that start from fcr1g17's own training states (the Stream-2 form). Admission rules are the same. Draws are
   uniform over problems, then over states, inside each cell.
5. **Collection now.** While the code is built, the free GPUs collect more Stream-2 roots with the existing beam code: T4
   and T1pub, training problems only, starts = states of stored fcr1g17/fcr1 training rollouts, split evenly between
   the two families' repair and improve cells. No new collection code. Collection stops when sgo1 is ready.
6. **Teacher pass.** Either placement in 3.7 may be used; take the one that already runs. With vLLM prompt log-probs,
   p_stop outside the returned top entries is set to 0 and log pi_T^cont = log pi_T(y) - log(1 - p_stop).
7. **Stored per update:** Delta mean and RMS for think and answer spans per family; KL per family, anchors separately;
   p_stop shift; g per cell; think length per family; and the anchor texts. Stage 12 lacked these and its readout could not
   answer several questions.
8. **Held-out evaluation runs on Orchard** as the next chained stage, in the 98we form with the same harness. drc is not
   used for it.
9. **Checkpoint for the evaluation:** the last one before a stop by either rule.
10. **Own target:** T4 finished S_40 total against fcr1g17. Beside it: T1pub raw total, T2pub and T3 against fcr1g17,
    all four against cs3, think rates.
