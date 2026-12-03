# Target benchmarks (spec_v1 §8, resolution §4) — evaluation paths

Status 2026-12-02. All four are installed on trace with their evaluators run on one sample; no model has been run yet. Each folder's README holds the verified details, commands, paths and open issues.

| benchmark | folder | installed on trace | one sample through the official evaluator | our model's profile | official score | route |
|---|---|---|---|---|---|---|
| (a) EngiBench Beams2D / HeatConduction2D — held-out simulators, primary | `engibench2d/` | EngiBench @ 0a028c0 (the commit EngiOpt's leaderboard specs are frozen against) + EngiOpt @ 9cc4bfa, CPU torch, dolfin-adjoint SIF | 50 + 50 problem records from EngiOpt spec v2 (digest-checked), counted solves of design #0 and of an edit bundle on each simulator, EngiOpt's scorer on 50 designs | `DesignEnv` adapter `engibench2d/env.py`, driven by the project harness | EngiOpt v2 metric suite (`viol`, `iog`, `cog`, `fog`, gap after 1/2/5/10 calls, ...) on returned designs, plus S | labelled published comparison; leaderboard push needs write access to `IDEALLab/engiopt-leaderboard` (no-access route = IDEALLab/EngiOpt#78, open), ranking needs a registered generator adapter |
| (b) SLIC analog sizing | `slic/` | slic-agent @ 6f26623, slic-data @ 55645752, ngspice-41, CPU profile | `slic check` 8 PASS / 2 WARN (no GPU); IID and 22 nm OOD tasks re-simulate to the stored values; one 3-edit turn = one ngspice call | `slic/configs/eval/qwen3.8_27b_*.yaml` (official, in-process vLLM) and `slic/configs/solve/qwen3.8_27b_endpoint.yaml` | 8-turn Pass@1 (n = 3, T 0.7, 2,048 tokens per turn), plus S | published comparison; release cohorts IID 832 / OOD 280 / nodes 408 + 280 (paper: 840 / 240 on an earlier, corrected dataset) |
| (c) AgenticBBO-Bench | `agenticbbo/` | agentic-bbo @ a93ba3f, Codex 0.153.4, agent and DBTune images as SIFs behind a docker→apptainer shim | random search on `bbob_f15_d10` seed 2, official `bbo-score`: composite 0.3242 | `agenticbbo/qwen38_27b_vllm.json` (reasoning_effort xhigh) + `endpoints/reasoning_relay.py` | composite S = 0.7·anytime + 0.3·final vs task-matched GP references, five frozen cases, seed 2 | published comparison (no leaderboard; issues disabled) |
| (d) EngDesign-Open | `engdesign/` | EngDesign @ c8ec338; apptainer image from the repo's Dockerfile recipe (1.08 GB) | all 67 open task evaluators execute; scoring-only pass over the repo's 2,340 saved responses (2,285 scored, 2,210 agree with the saved result); official `evaluate_llm.py` end to end on all 67 with a stub model (66 logs written, 64 match) | `engdesign/engdesign_qwen_vllm.patch` + `run_open67.sh` (OpenAI client, JSON from `content`, thinking on) | average pass rate over 3 trials per task (paper Table 9), average score alongside (Table 10) | published comparison (no leaderboard); the repo's saved logs do not reproduce Tables 9–10 (cause not determined) |

Serving for the base-model runs: `endpoints/` (vLLM 0.29.0 on Orchard, Qwen3.8-27B thinking on, reasoning relay) and the constraints on where clients can run.

What the base-model runs need, per benchmark:
- **Where**: Orchard has no network path to trace, so clients run on the CPUs of the Orchard GPU allocation, or the endpoint moves to a host trace can reach (trace compute nodes reach DRC on port 22; the vLLM port was not tested).
- **Two server configurations**: EngiBench (harness), AgenticBBO (through the relay) and EngDesign use `--reasoning-parser qwen3`; SLIC's official `slic eval` loads the model into its own in-process vLLM (release pin 0.19.1), and its endpoint route `slic solve` needs a server *without* a reasoning parser.
- **Protocol facts that bear on a thinking model**: SLIC caps each turn at 2,048 tokens including thinking (a cut think block is an invalid turn); Qwen3.8-27B's template rejects any `reasoning_effort` other than xhigh/medium/low (AgenticBBO profile set to xhigh); AgenticBBO's Codex path assumes a 65,536-token window.
- **EngiBench** additionally needs the project harness (W3) to drive episodes; this folder supplies the env, records, witnesses and official scorer.

## Rebuilding after a scratch wipe

Scratch and Orchard community are wiped every two weeks. Everything under `dopt_bench/` can be rebuilt from this branch:

| artefact on trace (`/trace/scratch/biosimmlab/wxu2/dopt_bench/`) | size | recipe in this branch | base / source pinned at |
|---|---|---|---|
| `images/pyadjoint_master.sif` (HeatConduction2D solver) | 1.02 GB | `engibench2d/install.sh` (`apptainer pull` by digest) | `quay.io/dolfinadjoint/pyadjoint@sha256:447a2367…793d` (tag `master`); SIF sha256 `6054ad71…50f6f` |
| `images/agentic-bbo-frontier-agent_v2.sif` | 154 MB | `agenticbbo/agent_process_control.def` via `agenticbbo/install.sh` | `python:3.11-slim-bookworm` = `sha256:ef56ae98…62d1` at build (2026-12-02 17:32 EST) |
| `images/agentbbo-surrogate-http-py37_v1.sif` | 129 MB | `agenticbbo/dbtune_surrogate_py37.def` via `agenticbbo/install.sh` | `python:3.7-slim-bullseye` = `sha256:603879ae…3467` |
| `envs/engdesign/engdesign.sif` | 1.08 GB | `engdesign/install.sh` (writes `engdesign.def` from the repo's Dockerfile recipe) | `cyberbotics/webots:R2023b-ubuntu22.04` = `sha256:3ed19524…8159` |
| `envs/{engibench_py310,slic,agenticbbo}` | 6.7 GB with the above | each folder's `install.sh` (pinned commits, lockfiles, revisions) | see each README |
| `data/engibench/*.jsonl`, `*_PRIVATE.npz` (frozen records + witnesses) | 13 MB | `engibench2d/sample.sh` → `problems.py` (EngiOpt spec v2 draws, digest-checked) | EngiBench 0a028c0, EngiOpt 9cc4bfa, dataset revisions in the specs |
| `data/slic` | 17 MB | `slic/install.sh` | slic-data revision `55645752…`, SHA256SUMS |
| `data/agenticbbo` (`SYSBENCH_all.joblib`) | 46 MB | `agenticbbo/install.sh` stage `dbtune_data` | sha256 `19df5bad…128b5a9` |

Durable copy (owner rule 12-02): `dopt_bench/{images,data,runs,repo}` is mirrored to `gdrive:dopt_backup/trace/scratch/dopt_bench/...` (coordinator wave 1, md5-checked; ledger `~/gdrive_ledger.tsv` on trace). Restore with `~/bin/rclone copy gdrive:dopt_backup/<REL> <DEST> -l`; back up new outputs with `~/bin/gbk.sh SRC REL [keep|rm]`. `envs/engdesign/engdesign.sif` lives under `envs/`, outside those four folders, and was backed up on its own:

| date | host | source | gdrive | files | bytes | md5_check | local_copy |
|---|---|---|---|---|---|---|---|
| 2026-12-03 03:13:50 | trace105 | `/trace/scratch/biosimmlab/wxu2/dopt_bench/envs/engdesign/engdesign.sif` | `gdrive:dopt_backup/trace/scratch/dopt_bench/envs/engdesign/engdesign.sif` | 1 | 1077596160 | ok | kept |

(`~/bin/gbk.sh … keep`, trace job 776181; the row is also in `~/gdrive_ledger.tsv` and `gdrive:dopt_backup/LEDGER_trace105.tsv`.) Restore it with `~/bin/rclone copyto gdrive:dopt_backup/trace/scratch/dopt_bench/envs/engdesign/engdesign.sif /trace/scratch/biosimmlab/wxu2/dopt_bench/envs/engdesign/engdesign.sif`.

The base digests were read from each SIF's `org.opencontainers.image.base.digest` label and match the Docker Hub / Quay tags on 2026-12-02. To rebuild a Docker Hub base exactly, write the `From:` line as `<image>@sha256:<digest>`.

Caches: every trace job and install sets `CONDA_PKGS_DIRS`, `PIP_CACHE_DIR`, `XDG_CACHE_HOME`, `APPTAINER_CACHEDIR` and `UV_CACHE_DIR` under `/trace/scratch/biosimmlab/wxu2/dopt_bench/cache` (`DOPT_BENCH_CACHE` moves the root), after any `module load`, because trace's anaconda3 module exports `CONDA_PKGS_DIRS='$HOME/.conda/pkgs/'` unexpanded.

Trace layout: everything heavy is on `/trace/scratch/biosimmlab/wxu2/dopt_bench/{envs,data,images,repo,runs,logs,scripts}` because `/trace/home/wxu2` is at its 25 GB quota; `/trace/home/wxu2/dopt/bench/` holds symlinks to it.
