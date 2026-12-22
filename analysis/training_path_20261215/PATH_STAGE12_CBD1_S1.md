## Stage 12 (cbd1), Stream 1 only: build of coordinator order 12-21 (spec SFT_GEMINI.md 3.2 Stream 1 with its "Coordinator gate (12-21)")

**Running.** drc GPU 4 (RTX PRO 6000 96 GB), slurm-mcp job j3786 (pid 4143453), started 12-21 15:11:27; vLLM ready
15:22:08 (KV cache 503,195 tokens). Streams 2-3, Gates 2-5, the CBD trainer and mfr2 are not built. Orchard was only
read (pool_pkb1, mfr1's archive seed, the oracle kits; copies in `$R9/cbd1_xfer`, new files only); nothing there was
written beside that directory. drc GPUs 0-3 untouched.

**Files** (branch `claude/rs1k-build-f1f32f`, `analysis/small_base_scout/rl9b_orchard/rl_newsets/rs1k/up_p8/orchard/cbd1_prep/`;
drc `/storage/wxu/cbd1/`):
| what | local | drc |
|---|---|---|
| roots (stored splits, design #0 starts) | `make_roots.py`, `roots.json` (md5 1310d444) | `roots.json`, `starts/episodes/s*/*__pool_initial.jsonl` (147 logs) |
| beam driver | `beam_collect.py` | `code/beam_collect.py` |
| launcher | `run_s1_drc.sh` | `code/run_s1_drc.sh` (md5s `code/MD5SUMS_s1`, checked at start) |
| oracle code | impl_mfr1 `dopt_rl`, `configs` | `impl/` (copy of impl_mfr1, MD5SUMS 79daa9f7...) |
| oracle kits | Orchard `t4d1_prep/kit`, `t4d1_prep/site`, `pkb1_prep/kit_t3` | `kits/` (KIT.md5 / KIT_T3.md5 checked; `kit_t3/fin_bundle/harness` -> drc `harness_rs1`, commit 55159df) |
| output | | `s1/roots/<root>/s<r>_b<k>.jsonl` (branch logs), `stage_<r>.json`, `DONE.json`; `s1/progress.jsonl`; `s1/RUN_LOG.txt`; caches `s1/cache/{fin_t4,fin_t3,op1p}` |

**Roots** (`make_roots.py` on the stored records, every start log's header `split == "train"`): 165 =
T4 88 (every `source: initial` T4 entry of pool_pkb1: 47 improve#sheets + 41 repair), T3 50 (the problems of mfr1's
T3|improve archive warm seed `mfr1_prep/arch_seed/arch_seed.jsonl`, each from its pool_pkb1 initial entry, none
missing), T1pub 27 (9 initial circuits x seeds 0-2). No held-out problem, no EngiBench, `witnesses_private` never read.

**Generation contract** (done_c2's 27B cell unchanged): base Qwen3.8-27B snapshot 1d4bf0f2, vLLM flags of
`done_c2/code/run_base_drc.sh` (bf16, max-model-len 131072, gpu-memory-utilization .90, max-num-seqs 64, prefix
caching), client dopt 55159df `LLMActor` + `run_llm_episode` (think 8000 with forced close, answer cap 1024, T 1.0,
top-p .95, top-k 20, presence 1.5, k_recent 3; the restored header's think budget and context are asserted).

**Method as built** (`beam_collect.py`):
- Root state s_0 = design #0 (the problem's pool_pkb1 initial log). Stage r: W = 3 branches, each
  `Episode.from_log(s_{r-1}, branch=True)` (fresh episode id, so fresh decision seeds) driven for H counted calls
  (H = 4 on T4 and T3, 6 on T1pub, capped by B = 40), written as a harness log. s_r = the winner's log, so the final
  state is one unbroken harness_rs1 episode from design #0.
- Oracle, basin mode (the stage's start holds a raw-feasible design):
  - T4: F = min over the tree's classes of F_class, F_class = min(fin_t4d1 hw finish of the class's first
    raw-feasible design, raw cost of every feasible design of the class) (t4val's caches and child). Gain when
    F_start - F_branch exceeds the A9 residual of the branch's best-class finish.
  - T3: F = min over the tree's raw-feasible designs with a valid unrounded fin_t3f end point (`pkval.t3_cont`) of
    min(raw mass, m_cont). Gain when (F_start - F_branch) / s_P > 2e-4, s_P = design #0's mass.
  - T1pub: `t1tree.value` (op1p: one deterministic pass over all continuous parameters, M fixed) on the start
    incumbent and on the branch's end incumbent when it beats it on raw FOM. Gain when O(d_end) > O(d_start).
- Oracle, crossing mode (no raw-feasible design in the start): w(c_feas) q_join(first feasible design), q_join on
  `q_table_fcr1.json` (Q_FEAS .5 where no levels), 0 when the branch stays infeasible.
- Winner: best oracle value, then the higher raw partial S_40 (per-call q from q_join's record levels), then the least
  violation of the leader, then the lower branch index.
- Stop: 40 calls used (or the episode ended), or a basin-mode stage with no gain on any of the 3 branches (the state
  stays at that stage's start; its 3 branches are kept as losing branches).
- Output per root: the winning trajectory (DONE.json `trajectory`) with its oracle values per stage, and every losing
  branch's log with its oracle value (`stage_<r>.json`).
- Concurrency: 8 roots at a time, 24 branch processes (spawn), round-robin over the families; a rerun resumes after
  the last completed stage of each root.

**Deviations, named:**
1. Crossing-mode stages that cross on no branch do not stop the root; they advance on the tie-break winner. The basin
   stop ("a full stage yields zero basin-oracle improvement across all 3 branches") applies from the first stage whose
   start holds a feasible design. Read literally, every T1pub root (all 9 design #0 are infeasible), the 41 T4 repair
   boards and infeasible T3 frames would end after one stage that fails to cross in H calls.
2. T1pub's "L_full holding M fixed" is the installed one-pass operator `t1tree.value` (op1p, txr1 onward); no other
   L_full exists in the code. It is applied to d_start and the raw-improving d_end, as Gate 2 states.
3. T4 and T1pub have no q_join levels in `q_table_fcr1.json` (it holds T3 154, T2pub 50, T1pub 8: not
   T1pub_Alfio_RAFFC); there q_join = Q_FEAS, so the crossing value is w(c_feas) .5 and the tie-break partial
   S_40 measures feasibility arrival only.
4. T3 values every raw-feasible tree design with its own fin_t3f finish (cbr1's per-design m_cont, cached by design
   key), not only the first design of each class.
5. Oracle caches are fresh on drc (the Orchard caches were not copied); the oracles run on drc's pinned solver bundle.

**First readings (12-21 ~17:35, 2 h 13 min after vLLM ready; `s1/progress.jsonl`, branch logs):**
- No branch or oracle error in 15 stages; the crossing, basin, tie-break and no-gain paths have all run.
- 27B think tokens per decision, measured on the branch logs (210 distinct 27B decisions, prefix decisions counted once):

  | family | decisions | median | mean | q25 / q75 | at the 8,000 budget (forced close) | latency median |
  |---|---|---|---|---|---|---|
  | T4 | 84 | 5,695 | 5,788 | 4,460 / 8,000 | 22 (26%) | 398 s |
  | T3 | 72 | 8,000 | 7,149 | 8,000 / 8,000 | 58 (81%) | 574 s |
  | T1pub | 54 | 5,227 | 5,426 | 3,205 / 8,000 | 18 (33%) | 396 s |
  | all | 210 | 7,613 | 6,161 | | 98 (47%) | |
- Wall time per stage (3 branches in parallel, the slowest branch closes the stage): T4 / T3 (4 calls) 1,282-2,483 s;
  T1pub (6 calls) 3,176-3,235 s. Oracle time per branch 0-9 s.
- Roots finished: T3_bridge_0035 and T3_bridge_0071, both stopped `no_gain` at stage 2 (8 calls), 4,663 s and
  4,680 s. No T4 or T1pub root has finished; T4_board_0003 has gained in each of its 3 stages (F 65.79 -> 0.574 ->
  0.0440 -> 0.0250).
- vLLM: 18-24 running sequences, KV cache 55-95 %, generation 235-480 tok/s, prefix-cache hit 51-64 %.
- For a root stopped `no_gain`, DONE.json `oracle` is the last winning branch's oracle (a crossing value when the last
  win was the crossing stage); the final state's basin value is `stage_<last>.json` `start_value`.

## Orchard part (coordinator 12-21, second order): stage `98v_cbd1s1_27b`

**Split.** drc keeps the first 36 roots of its collector's own order (T4 12, T3 12, T1pub 12; the 14 it had started are
among them); Orchard runs the other 129 (T4 76, T3 38, T1pub 15), split alternately over two collectors (65 / 64).
`cbd1_prep/split_roots.py` writes the lists; `cbd1_prep/write_markers.py` wrote, on drc, a `DONE.json` with
`"stop": "assigned_orchard"` into a new `s1/roots/<root>/` directory for each Orchard root (129 new directories; no file
j3786 had read was touched; the call refuses if a root directory already exists). drc's `run_root` returns at once on
those roots. When the two outputs are joined, drc roots with that stop are the Orchard ones.

**Install** (12-21 19:56–19:59, temp name + mv, no CR):
- Gate `dopt_sft/stages/98v_cbd1s1_27b.sh` (md5 9687e894): waits for `cbd1_s1/GO`, then runs the body; chain USR1
  -> exit 75 (resumable), `cbd1_s1/STOP` -> exit 0.
- Body `dopt_b1_9b/cbd1_s1/run_s1_orch.sh` (md5 efd1b760, `cbd1_prep/run_s1_orch.sh`); `cbd1_prep/install_s1o.sh`;
  code `cbd1_s1/code/beam_collect.py` = drc's (md5 61c8e824); `roots.json` = drc's (md5 1310d444); starts = the same
  `starts.tgz` (147 of 147 logs present); `code/MD5SUMS_s1o`.
- Weights: Qwen/Qwen3.8-27B rev 1d4bf0f2 fetched into `cbd1_s1/hf` (the 12-01 Orchard copy had been wiped);
  sha256 of all 32 files against the hub's LFS metadata: 32 OK (`cbd1_s1/logs/verify_27b.txt`).
- Kits in place on Orchard: `t4d1_prep/kit` + `site`, `pkb1_prep/kit_t3`, `impl_mfr1` (dopt_rl, q_table_fcr1.json,
  s_table_imp1.json), `lab27/t1c/stack/agfeas`, `harness_rs1` (55159df), bundle python `dopt/solvers`. Import check
  passed. Oracle caches are fresh under `cbd1_s1/s1/cache`.
- Server: two vLLM 0.29.0 servers (verl env), tensor parallel 2 on GPUs {0,1} and {2,3}, done_c2's flags otherwise;
  16 roots per collector. A start failure writes `cbd1_s1/ABORTED` and exits 0 (no `.failed` marker).
- GO 19:59:02; body start 19:59:30 in chain job 191888 (24 h limit 12-22 08:46; successor chain 192776 queued).

Output: `dopt_b1_9b/cbd1_s1/s1/roots/<root>/` in the same format as drc; `s1/progress.jsonl`, `s1/RUN_LOG.txt`,
`s1/logs/{vllm_<s>.<job>,collect_<s>,import_check}.log`.

**v1 start failed, v2 runs.** 98v's vLLM workers aborted at 20:16 in FlashInfer's JIT build (`'ninja'` not found: the
server ran without the build environment the installed RL stages set). The body wrote `cbd1_s1/ABORTED` and exited 0,
so the stage is `.done`, no `.failed` marker. No root had started. v2 = stage `98v2_cbd1s1_27b` (gate md5 85a57e59,
body `cbd1_s1/run_s1_orch2.sh` md5 cccb4042, `cbd1_prep/run_s1_orch2.sh`, `cbd1_prep/install_s1o2.sh`,
`code/MD5SUMS_s1o2`): same roots, code and flags; the servers get `envs/kshot/bin` (ninja), CUDA 13.0 and drop the
ROCR/HIP variables, as `impl_mfr1/scripts/b1_stage_9b.sh` does; weights copied to node-local `/tmp/cbd1_s1_27b`
(sizes checked against the verified copy, 20 s); rendezvous and compile caches node-local; ready limit 60 min.
Stage START 20:19:53; both servers ready 20:24:14 (240 s), KV cache 1,397,348 tokens each; 32 roots started at once
(16 per server); first reading: 48 running requests and 2,059 generated tok/s per server, KV 39%, prefix-cache hit 65%.
