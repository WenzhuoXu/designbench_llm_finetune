"""B1 prefix pool (data side) and the edge-of-competence prefix sampler (design_v2.md sections 1-2).

Scope: method and data only.

mfr1 (path stage 11, 12-21; STAGE11_GEMINI.md 3.2 and 3.4 with the coordinator gate of 12-21; the ONLY change against
impl_cbr1's pool.py):
  cbd1 (12-22): the quota file's "anchor" may name one unit per family ({"T2pub|anchor": 16, "T4|anchor": 16, ...});
                    the anchor pool then holds stored starts of each family (field family_id), and a draw of unit
                    "<f>|anchor" takes the least recently drawn problem of family f. With anchors only (no RL cell) the
                    schedule is the anchor units alone (trainer dopt.mode cbd).
  dopt_anchor_pool  path of a JSON-lines file of stored T2pub starts (mfr1_prep/anchor_t2pub/pool.jsonl: the fixed T2pub
                    entries of pool_exr1, absolute log paths). The quota file's "anchor" {"T2pub|anchor": n} adds n draws
                    per update to the schedule (train_batch_size = cell counts + n). An anchor draw takes the least
                    recently drawn airfoil (problem), then one of its stored prefixes uniformly; it returns the entry with
                    info["anchor"] = True (agent_loop.py: one reply, no step). Anchor entries are not pool entries: no
                    group statistics, no retirement, no learner admission.
  dopt_arch_frontier [T3|improve, T1pub|repair]: frontier-first archive draws (Go-Explore cell selection): among the
                    candidate archive keys those never drawn (n_draw = arch_picks = 0) come first, by descending popcount
                    of the T3 signature (vs keys: 0), then the least recently drawn problem; when every candidate was drawn
                    the cbr1 path runs (least recently drawn problem, UCB over its keys). n_draw of a key is reset to 0
                    when its archive entry is created or strictly improved (a higher value: lower m_cont / V).
  E_c draws of every flat replay cell: the record with the highest G+(tau*) among the problems not yet replayed in this
                    update (all problems once each was), ties within 2e-4 (pkval.CBR1_TOL) by the lowest mean surprisal
                    of tau* (record "surp", written by the trainer), then at random.

cbr1 (path stage 10, 12-21; STAGE10_GEMINI.md 3.2 item 2 with the coordinator gate of 12-21; the ONLY change against
impl_fcr1d's pool.py): two optional data keys and one admission change.
  dopt_arch_ucb     [T1pub|repair]: an archive draw of these cells takes the least recently drawn problem among the cells'
                    live archive entries (stratified over problems), then within it the archive key by Paprika UCB
                    (arXiv 2502.17543 Alg. 1, exploration coefficient UCB_C, unvisited keys first) on the key's mean group
                    value (adv.learning_potential: 1 when the group's returns differ), kept per archive key across entry
                    replacements (arch_sig / arch_obs / arch_picks, saved with the sampler state).
  dopt_arch_seed    path of a JSON-lines file of archive entries (cbr1_prep/seed_t3_archive.py: the T3|improve 7-regime
                    feas / post slots from stored train-split sessions); added at construction when the pool holds no
                    archive entry (a resumed run restores its own entries from the sampler state instead).
  post records with a value (cbr1's "post|<pid>|<sig>", value -V) replace a live entry of their key when the value is
                    higher (lower V), as feas and vs records do; a post record without a value is still filled once.

fcr1 (path stage 9, 12-20; STAGE9_GEMINI.md 3.2, 3.3 D 2, 3.4; the ONLY change against impl_exr1b's pool.py): flat cells take
the archive and E_c draws that exr1 gave tree cells. Three optional data keys:
  dopt_flat_arch    [T3|improve, T1pub|repair]: cells whose learner slots draw the archive (exr1's archive slots) although
                    they are not in dopt_cell_tree; an archive entry must have the cell's window of calls left (_need: L1 + L2
                    of a tree cell, else data.dopt_cell_window). Records come from flat sessions (harness_worker._fcr1_arch):
                    T3 feas / post as exr1, and T1pub|repair violated-spec-set records "vs|<problem>|<names>" carrying their
                    own prefix (upto, calls, phase repair); a vs key keeps the lowest violation V (its value -V, like a
                    feas key keeps the higher value).
  dopt_flat_replay  [T3|improve, T1pub|repair]: cells with an E_c buffer (exr1's replay slots, ceil(lrn / 2) of a draw key's
                    learner slots, then the archive, then the learner store).
  dopt_cell_value   {T3: {improve: fcr1}}: stamped as extra_info["value_fn"] (harness_worker.py: fcr1 class-basin value).

exr1 (path stage 8, 12-19; STAGE8_GEMINI.md 2.2 items 2-3, 2.3 D 1 with the coordinator's amendments of 12-19 05:45):
  - tree cells come from data.dopt_cell_tree as before (exr1: T1pub improve / repair, T3 improve / repair, T2pub improve);
  - an archive record of a leaf (t1tree.arch_record) is a list: every record of the list is admitted by txr1c's rule,
    a record with "replace" (T2pub 'post|<pid>|latest') replaces a live entry of its key whatever its value; record
    values are 'higher is better' in every family (T1pub F, T3 / T2pub -F, T2pub early -call);
  - experience buffer E_c per tree cell (ExGRPO arXiv 2510.02245 section 3): {start prefix id: record} with the start's
    entry, the file of its best trajectory tau* (trainer.py writes it), G+(tau*), the update of its last replay.
    replay_update() (called by the trainer after the advantages) admits, replaces and retires records;
  - learner slots of a tree cell's draw key (lrn of cell_fix_lrn): the first ceil(lrn / 2) draw from E_c (problem of
    the least recent replay first, then the record of the least recent replay within it, each record at most once per
    update, remaining >= L1 + L2), falling back to the archive, then the learner store; the other floor(lrn / 2) draw
    the archive first (txr1), then the learner store. A replay draw returns the start's entry with info["replay"] =
    {rid, path, G, cell, start}; it is not counted in the arm statistics, the pending list or the draw-source counts
    (the trainer leaves its group out of observe() and its rows out of progress.jsonl).

txr1c (coordinator 12-18 00:00, code review items 2 and 4): an archive cell is (class, circuit, M tuple): feas and post
cells are separate (key "feas|<pid>|<M>" / "post|<pid>|<M>"; entries stored under the txr1 key "<pid>|<M>" get the
class prefix of their own 'cls' when the state is loaded). An end state enters the archive of a tree cell only with
remaining >= L1 + L2 of that cell, and an archive entry is drawn only with remaining >= L1 + L2; a feas cell keeps the
higher operator value, a post cell is filled once.

txr1 (path stage 7, 12-17; STAGE7_GEMINI.md 2.2 item 2, 2.3 A with PATH.md "Stage 7 (txr1), settled 12-17 23:00"; the ONLY
change against impl_pkb1's pool.py): data.dopt_cell_tree {T1pub: {improve: {L1, L2, B1}, repair: ...}} stamps info["tree"]
on every start of those cells (agent_loop.py _tree). Archive of T1pub learner starts (amendment 4): a leaf's end state with
an archive record (dopt_rl/t1tree.py arch_record: cell = (circuit, M tuple), class feas with its operator value F, or
post) enters as a learner entry with "arch" = its cell when the cell holds no entry or (feas) a lower F; the replaced entry
is retired. A learner slot of a tree cell is drawn first from the archive, one start per archive cell within an update;
when the unused cells run out, from the existing learner store (pkb1's admission, unchanged). Archive entries are kept
across the learner store's age and capacity limits; a draw that returns no rows or two groups without contrast retire one.

pkb1 (path stage 6, 12-17): dopt_quota_file = per (cell, class) start counts and fixed / learner split
(scripts/quotas_pkb1.py); an improve entry carries its draw class `cls` (T4 sheets / bare / post, T3 and T1pub feas /
post; scripts/make_pool_pkb1.py); the draw takes a key's class first, then the cell's other classes, then any entry of
the cell; learner entries are admitted with the class of their end state (pkval.end_class).

Two parts:
  build   CPU job on trace (spec_v1 section 9): turns train-split problems and replay-verified
          teacher / base episode logs into compact prefix logs plus pool.jsonl, one line per decision
          prefix, and family_units.json.
            python -m dopt_rl.pool build --problems T1/train.jsonl ... --runs <run roots> \
                --tokenizer <Qwen3.8-27B tokenizer> --out <pool dir> --workers 64
  DoptPrefixDataset
          the veRL train dataset (data.custom_cls, verl/utils/dataset/rl_dataset.py:570-590).
          With data.dataloader_num_workers=0 and data.shuffle=False (SequentialSampler,
          verl/trainer/ppo/utils.py create_rl_sampler; trainer_base.py:744-751) it lives in the
          trainer process, so DoptTrainerSync feeds it each update's group statistics (observe()).
          __getitem__ ignores the index except for the family round robin and draws the next prefix:
            family   = round robin over T1..T4 (32 each per update; S averages families)
            arm      = UCB over the family's (phase, call bin) arms that still hold a live prefix
                       (Paprika 2502.17543 Alg. 1, exploration coefficient 1); arm value = fraction
                       of its finished groups whose siblings' returns differ (scale-free)
            prefix   = least-recently-drawn problem of the arm, then a random live prefix of it
          A prefix retires for RETIRE_UPDATES after two groups in a row without contrast, and for
          good when a draw of it returns no rows (its prompt cannot fit, or its restore failed).
          The dataset is torchdata-Stateful (state_dict + load_state_dict), so veRL's data.pt
          checkpoint (trainer_base.py _save_checkpoint / _load_checkpoint) carries the sampler.

cap1 (coordinator 12-08 20:15 and 20:35, stage 1 of the capability stages; the ONLY change against run2's impl_r2
pool.py da6a4803): four optional data keys change the start-state draw; with all four absent the draw is run2's.
  dopt_fam_counts   {T1: 34, T2: 8, T3: 18, T4: 68}: starts per family and update, in place of the round robin
                    (32 each); the update's family order interleaves the counts (_schedule), index = item % sum.
  dopt_fam_phase    {T1: repair, T2: repair, T3: repair}: a listed family is drawn only from arms (strata) of that
                    phase, fixed and learner alike, in every path of the draw (reserved, UCB, fallbacks), and _admit
                    takes no learner end state of the other phase (a repair window that reached feasibility ends with
                    phase_end "improve", harness_worker.py op_end); the family's other fixed strata stay in the pool
                    and in target_strata but are never drawn.
  dopt_fam_fix_lrn  {T1: [17, 17], T2: [4, 4], T3: [9, 9], T4: [17, 17]}: the family's fixed / learner slot cycle in
                    place of mix1's 16 / 16 (run2's halves); reserved fixed starts (FIX_PER_STRATUM per drawable
                    target stratum) are capped by the fixed slots. T4's 68 draws run a 34-slot cycle twice (run2: 32).
  dopt_fix_min_entries  20: a fixed stratum with fewer fixed entries gets no reserved start and no fixed UCB draw
                    (learner entries of that stratum are drawn as usual). run2 reserved FIX_PER_STRATUM starts for every
                    target stratum whatever its size, and with only two drawable T2 (T3) strata the fixed UCB gives
                    each about half of the family's surplus: T2|repair|c1 (3 entries, 1 problem) and T3|repair|c1
                    (9 entries, 2 problems) would be drawn about 72 and 24 times per entry in 24 updates (cap1_check.py,
                    fixed-only bound, 12-08 20:30).
  dopt_pool/draws/<family>|<phase> (per update, in stats) records the drawn mix.

rs1 (RL stage 1 on the new problem sets, 12-13; the ONLY change against cap1's pool.py 022eed0a): one optional data
key names the family ids the draw runs over; absent, the draw is cap1's.
  dopt_families     [T1pub, T2pub, T3, T4]: the family ids of the pool's entries (dopt.families.family_of of the record's
                    family: "T1pub" / "T2pub" for the published sets, "T4" for v4.2 boards, whose records still carry
                    "T4"). It replaces the module constant FAMILIES in the round robin, in _schedule and in the key
                    asserts. A family with count 0 in dopt_fam_counts is never scheduled.

imp1 (path stage 5, 12-16; the ONLY changes against rs1k's pool.py dcfdafa3):
  draw per CELL (family x phase of the start). Two optional data keys; with both absent the draw is rs1's.
  dopt_cell_counts  {T1pub: {improve: 71, repair: 16}, T2pub: {improve: 16}, T3: {repair: 14}, T4: {repair: 11}}:
                    starts per cell and update (sum = train_batch_size). It replaces dopt_fam_counts, dopt_fam_phase and
                    dopt_fam_fix_lrn (given together with one of them: assert). The unit of the draw is then the cell
                    "<family>|<phase>" wherever rs1 used the family: _schedule interleaves the cells' counts, the slot
                    counter (fam_draws) and the fixed / learner cycle run per cell, and the fixed and learner draws of
                    a slot see only strata "<family>|<phase>|c<bin>" of that cell (the same prefix match rs1 applies
                    to "<family>|"). A cell that is not listed (or has count 0) is never drawn, in any path of the
                    draw, and _admit takes no learner end state into it (T3 / T4 repair windows that reached
                    feasibility); an end state of a listed cell is admitted whatever cell its window started in, so
                    a T1pub repair window that reached feasibility feeds T1pub|improve with the policy's own
                    feasible-incumbent state, beside the end states of the improve windows themselves.
  dopt_cell_fix_lrn {T1pub: {improve: [36, 35], repair: [8, 8]}, T2pub: {improve: [8, 8]}, T3: {repair: [7, 7]},
                    T4: {repair: [6, 5]}}: the cell's fixed / learner slot cycle (rs1: per family).
  dopt_cell_window  {T1pub: {improve: 2, repair: 2}, T2pub: {improve: 2}, T3: {repair: 2}, T4: {repair: 2}}: counted
                    calls of one continuation per cell. __getitem__ stamps extra_info["window"] = min(the cell's value,
                    the entry's `remaining` = calls left in the stored state) on every drawn start, fixed or learner;
                    harness_worker.py runs the session with it (and caps it again by the restored state's own count).
  dopt_cell_reward  {T1pub: {improve: log_ratio, repair: rs1k}, T2pub: {improve: log_ratio}, T3: {repair: rs1k},
                    T4: {repair: rs1k}}: the cell's reward function, a name in dopt_rl.reward.REWARD_FNS; stamped as
                    extra_info["reward_fn"] and looked up by harness_worker.py. With dopt_cell_counts set, every drawn
                    cell must have both values (assert at construction, unknown names included). dopt_k_calls stays
                    the calls an end state needs to be admitted as a learner prefix (2), whatever the windows are.
  dopt_cell_gamma   {T1pub: {improve: 1.0}} (imp1 as installed, coordinator 12-16 01:40 item 3): the cell's gamma, stamped
                    as extra_info["gamma"] on every drawn start of a listed cell (agent_loop.py session returns); the
                    trainer reads the same key for the rows' advantages and group statistics. Unlisted: algorithm.gamma.
  imp1 as installed: dopt_cell_counts {T1pub: {improve: 87, repair: 16}, T3: {repair: 14}, T4: {repair: 11}}, no T2pub
                    cell; dopt_cell_reward lsv1 for T1pub|improve (dopt_rl/reward.py), rs1k for the repair cells.
  s_P               1 on improve entries of the families in dopt_rl.reward.LOG_IMPROVE (T1pub, T2pub), in the build
                    (_add_prefixes) and on learner entries (_admit), through dopt_rl.reward.improve_scale; elsewhere
                    objective_scale's value, None where that rule has none (rs1's builders: make_pool_rs1.py).
  build             DOPT_POOL_CUT=result: the T1pub rule of 12-13 (lab27 t1c_pool2.py, the build of lab27/t1c/pool2):
                    an episode is cut only at a decision whose re-solved RESULT differs from the stored one (feasibility
                    flag, failure, objective, a constraint value, outcome / design key); a difference confined to the
                    rebuilt prompt (the displayed transient diagnostic) does not cut, and a finished episode without a
                    score is kept. dopt.replay.verify returns at most 50 errors: when it found more, prefixes past the
                    last listed error are not taken. Unset = rs1's rule (any difference cuts).
                    DOPT_POOL_PHASE=improve|repair: only prefixes of that phase are written.

Pool entry (pool.jsonl; `log` is relative to the pool dir and resolved at load):
  {prefix_id, source: initial|teacher|base|learner, family, family_id, problem_id, group_id, log,
   upto, calls, remaining, phase: repair|improve, stratum: "<fam>|<phase>|c<bin>", s_P, k_used,
   prompt_len}

Sources, all on split 'train' only (design_v2 section 1):
  1. the initial state of every train problem (upto = 0), one entry per problem;
  2. teacher and base episodes found under run roots with dopt.cli._episode_files
     (DIR/<method>/<pid>__s<seed>.jsonl), admitted only with the learner's measurement settings
     (header think_budget_tokens = 8,000 and k_recent = 3), replay-verified per episode by
     re-solving every call (dopt.replay.verify), rejected on an episode-level error other than a
     ledger or score difference, cut at the first mismatching decision t_m (dopt/rows.py rule);
     prefixes upto = 1 .. t_m. Gate and reference episodes are excluded (no assistant turns).
  3. learner end states, added at run time by observe().
Excluded: done episodes, remaining < k, failed episodes, prompts that cannot fit max_model_len with
the think budget, the close ids and the answer cap even at k_recent = 0.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Dict, List, Optional

import torch
from torch.utils.data import Dataset

from dopt_rl.reward import REWARD_FNS, improve_scale, log_improve   # imp1 (stdlib only): s_P = 1 in the T1pub / T2pub
#                                                         improve cells; the names a cell's reward may carry

FAMILIES = ("T1", "T2", "T3", "T4")
CALL_BIN = 10           # bins of 10 counted calls: c0 (0-9) .. c3 (30-39)
UCB_C = 1.0             # Paprika's exploration coefficient; arm values are fractions in [0, 1]
RETIRE_UPDATES = 10
# mix1 (12-04): per family and update, 16 fixed + 16 learner starts; see DoptPrefixDataset._mix_init
FIX_SLOTS = 16
LRN_SLOTS = 16
FIX_PER_STRATUM = 2      # reserved fixed starts per target stratum (about 16 rows; the metric keeps strata with >= 4)
LRN_PER_STRATUM = 64     # learner entries kept per stratum (2,048 over 32 strata)
LRN_PER_CELL = 4         # ... and per (stratum, problem)
LRN_MAX_AGE = 24         # updates; one progress window
FOREVER = 10 ** 9
ANCHOR_KEY = "T2pub|anchor"   # mfr1: the schedule unit of the KL-only T2pub draws
ANCHOR_SUFFIX = "|anchor"     # cbd1: "<family>|anchor" units, one per family of the anchor pool


def _is_anchor(k) -> bool:
    return str(k).endswith(ANCHOR_SUFFIX)
REPLAY_TIE = 2e-4             # mfr1: = pkval.CBR1_TOL, the valuation's criticality step (coordinator gate 12-21)


def _popcount(key: str) -> int:
    """mfr1: ones in a T3 archive key's signature ("feas|<pid>|101" -> 2); 0 for other keys."""
    s = str(key).rsplit("|", 1)[-1]
    return s.count("1") if len(s) == 3 and set(s) <= {"0", "1"} else 0


def stratum_of(family_id: str, phase: str, calls: int) -> str:
    return f"{family_id}|{phase}|c{min(calls // CALL_BIN, 3)}"


# ═════════════════════════════ build (trace, CPU) ═════════════════════════════

def _strip(records: List[dict]) -> List[dict]:
    """Compact log: drop context messages (Episode.from_log never reads them; replay rebuilds the
    prompt from state and compares hashes, dopt/replay.py verify)."""
    out = []
    for r in records:
        if r.get("type") == "decision" and r.get("context"):
            r = dict(r)
            r["context"] = {k: v for k, v in r["context"].items() if k != "messages"}
        out.append(r)
    return out


_W: dict = {}            # per-process state of the build workers


def _load_problems(paths: List[str]) -> Dict[str, dict]:
    problems: Dict[str, dict] = {}
    for path in paths:
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    p = json.loads(line)
                    problems[p["problem_id"]] = p
    return problems


def _init_worker(problem_paths: List[str], tok_path: str, out_dir: str, k_calls: int, max_model_len: int,
                 answer_cap: int, think_budget: int, k_recent: int):
    from transformers import AutoTokenizer
    from dopt.context import CLOSE_TEXT
    from dopt.families import family_of
    from dopt_rl.reward import family_units, objective_scale
    problems = _load_problems(problem_paths)
    train = {pid for pid, p in problems.items() if p.get("split") == "train"}
    units = family_units([problems[pid] for pid in train], family_of)
    tok = AutoTokenizer.from_pretrained(tok_path)

    def scale(pid):                                # imp1: None where the rule has no value (make_pool_rs1.py's rule)
        try:
            return objective_scale(problems[pid], units.get(family_of(problems[pid]["family"])))
        except ValueError:
            return None

    _W.update(problems=problems, train=train, tok=tok, out_dir=out_dir, k=k_calls, max_len=max_model_len,
              cap=answer_cap, think_budget=think_budget, k_recent=k_recent,
              n_close=len(tok.encode(CLOSE_TEXT, add_special_tokens=False)),
              s_P={pid: scale(pid) for pid in train},
              units=units)


def _add_prefixes(records: List[dict], source: str, t_from: int, t_to: int) -> List[dict]:
    """Entries for the prefixes upto = t_from..t_to (decisions 0..upto-1 replayed from the log)."""
    from dopt.context import fit_messages, render_ids
    from dopt.episode import Episode
    from dopt.families import family_of, make_env
    h = records[0]
    p = h["problem"]
    fam = family_of(p["family"])
    tok = _W["tok"]
    count = lambda m: len(render_ids(tok, m))
    rel = os.path.join("episodes", f"{h['episode_id']}.jsonl")
    with open(os.path.join(_W["out_dir"], rel), "w", encoding="utf-8", newline="\n") as f:
        for r in _strip([r for r in records if r["type"] != "footer"]):
            f.write(json.dumps(r) + "\n")
    only = os.environ.get("DOPT_POOL_PHASE") or None           # imp1: write prefixes of one phase only
    out = []
    for t in range(t_from, t_to + 1):
        ep, mism = Episode.from_log(records, make_env(p["family"]), upto=t, resolve=False)
        if mism or ep.done or ep.remaining < _W["k"]:
            continue
        inc = ep.incumbent()
        if only and only != ("improve" if inc is not None else "repair"):
            continue
        if inc is not None and log_improve(fam, "improve"):    # imp1: the log ratio needs a positive finite objective
            f0 = inc.result.objective
            if f0 is None or not math.isfinite(float(f0)) or not float(f0) > 0.0:
                continue
        # the agent loop's rule (agent_loop.fits = dopt/llm.py LLMActor.reply), with k fitted against
        # think budget + answer cap + close ids (format v2 #4)
        msgs, k_used, n = fit_messages(ep, count, _W["max_len"], ep.think_budget, _W["cap"] + _W["n_close"])
        if n is None or n + ep.think_budget + _W["n_close"] + _W["cap"] > _W["max_len"]:
            continue
        phase = "improve" if inc is not None else "repair"
        pid = hashlib.sha256(f"{h['episode_id']}|{t}".encode()).hexdigest()[:16]
        out.append({"prefix_id": pid, "source": source, "family": p["family"], "family_id": fam,
                    "problem_id": p["problem_id"], "group_id": p.get("group_id"), "log": rel,
                    "upto": t, "calls": ep.calls, "remaining": ep.remaining, "phase": phase,
                    "stratum": stratum_of(fam, phase, ep.calls),
                    "s_P": improve_scale(fam, phase, _W["s_P"][p["problem_id"]]),   # imp1: 1 in the log-ratio cells
                    "k_used": k_used, "prompt_len": n})
    return out


def _initial(pid: str) -> List[dict]:
    """(1) The initial state of a train problem, with no episode needed."""
    from dopt.episode import Episode
    from dopt.families import make_env
    p = _W["problems"][pid]
    ep = Episode(p, make_env(p["family"]), method="pool_initial", think_budget=_W["think_budget"],
                 context_cfg={"k_recent": _W["k_recent"]}, episode_id=f"{pid}__pool_initial")
    return _add_prefixes(ep.log_records()[:-1], "initial", 0, 0)


PROMPT_ONLY = "stored request differs from the prompt rebuilt from the state"   # dopt/replay.py verify


def _episodes_of_file(path: str) -> dict:
    """(2) Teacher / base episodes of one file: replay-verified (re-solving every call), cut at the
    first mismatch, the rule of dopt/rows.py episode_rows. Prefixes start at upto = 1: upto = 0 is
    the initial state, already in the pool once per problem."""
    from dopt.context import DEFAULT_CFG                      # k_recent 3
    from dopt.families import make_env
    from dopt.replay import read_log, verify
    stats: Dict[str, int] = defaultdict(int)
    out: List[dict] = []
    for recs in read_log(path):
        h = recs[0]
        p = h["problem"]
        if p["problem_id"] not in _W["train"] or p.get("split") != "train":
            stats["not_train"] += 1
            continue
        unfinished = recs[-1].get("type") != "footer"
        # v3 (12-03): DOPT_POOL_ALLOW_UNFINISHED=1 admits a still-running episode's snapshot (header + its
        # complete decision lines): every decision it holds is a real state of the start policy. Failed stays out.
        if (unfinished and os.environ.get("DOPT_POOL_ALLOW_UNFINISHED") != "1") or recs[-1].get("failed"):
            stats["failed_or_unfinished"] += 1
            continue
        if unfinished:
            stats["unfinished_snapshot"] += 1
        kind = (h.get("actor") or {}).get("kind")
        if kind not in ("teacher", "llm"):
            stats["no_assistant_turns"] += 1   # gate / reference episodes show no assistant turns (context.py)
            continue
        # the learner's measurement settings (Episode.from_log takes both from the header; runs can
        # override them, dopt/cli.py --think-budget / --k-recent)
        k_rec = int({**DEFAULT_CFG, **(h.get("context_cfg") or {})}["k_recent"])
        if int(h.get("think_budget_tokens") or -1) != _W["think_budget"] or k_rec != _W["k_recent"]:
            stats["other_settings"] += 1
            continue
        rep = verify(recs, make_env, _W["problems"])          # resolve=True: every call re-solved
        result_cut = os.environ.get("DOPT_POOL_CUT") == "result"   # imp1: the T1pub rule of 12-13 (t1c_pool2.py)
        ep_level = [e for e in rep["errors"] if e["t"] is None and not str(e["what"]).startswith("ledger")
                    and not str(e["what"]).startswith("score")
                    and not (result_cut and str(e["what"]) == "finished episode without a score")
                    and not (unfinished and "footer" in str(e["what"]).lower())]
        if ep_level:
            stats["episode_level_mismatch"] += 1
            continue
        n_dec = sum(1 for r in recs if r["type"] == "decision")
        ts = [e["t"] for e in rep["errors"] if e["t"] is not None]
        if result_cut:
            # cut only where a re-solved result differs (feasibility flag, failure, objective, a constraint value; or
            # the outcome / design key); a difference confined to the rebuilt prompt (the displayed transient
            # diagnostic line) does not cut: states are restored from the stored results
            ts = [e["t"] for e in rep["errors"] if e["t"] is not None and e["what"] != PROMPT_ONLY]
            stats["prompt_only_differences"] += sum(1 for e in rep["errors"] if e["what"] == PROMPT_ONLY)
            if int(rep.get("n_errors", 0)) > len(rep["errors"]):
                # verify lists the first 50 errors only: decisions past the last listed one were not all seen
                seen_to = max([e["t"] for e in rep["errors"] if e["t"] is not None], default=0)
                ts.append(seen_to)
                stats["error_list_truncated"] += 1
        t_cut = min(ts) if ts else n_dec                       # decisions 0..t_cut-1 replay exactly
        stats["truncated" if ts else "clean"] += 1
        out += _add_prefixes(recs, "teacher" if kind == "teacher" else "base", 1, t_cut)
    return {"entries": out, "stats": dict(stats)}


def build(problem_paths: List[str], run_roots: List[str], tok_path: str, out_dir: str, k_calls: int,
          max_model_len: int, answer_cap: int, think_budget: int, k_recent: int, workers: int) -> dict:
    from dopt.cli import _episode_files                         # DIR/<method>/<pid>__s<seed>.jsonl
    from dopt.fmt import require_format_v2
    require_format_v2()
    os.makedirs(os.path.join(out_dir, "episodes"), exist_ok=True)
    init = (list(problem_paths), tok_path, out_dir, k_calls, max_model_len, answer_cap, think_budget, k_recent)
    _init_worker(*init)
    entries: List[dict] = []
    for pid in sorted(_W["train"]):
        entries += _initial(pid)
    files = [f for root in run_roots for f in _episode_files(root)]
    stats: Dict[str, int] = defaultdict(int)
    with ProcessPoolExecutor(max(1, workers), initializer=_init_worker, initargs=init) as ex:
        futs = [ex.submit(_episodes_of_file, f) for f in files]
        for fu in as_completed(futs):
            res = fu.result()
            entries += res["entries"]
            for k, v in res["stats"].items():
                stats[k] += v
    entries.sort(key=lambda e: (e["family_id"], e["problem_id"], e["source"], e["upto"], e["prefix_id"]))
    tmp = os.path.join(out_dir, "pool.jsonl.tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        for e in entries:
            f.write(json.dumps(e) + "\n")
    with open(os.path.join(out_dir, "family_units.json"), "w", encoding="utf-8") as f:
        json.dump(_W["units"], f, indent=1)
    by = defaultdict(int)
    for e in entries:
        by[e["stratum"]] += 1
    report = {"n_prefixes": len(entries), "n_files": len(files), "episodes": dict(stats),
              "family_units": _W["units"], "by_stratum": dict(sorted(by.items())),
              "by_source": {s: sum(1 for e in entries if e["source"] == s) for s in ("initial", "teacher", "base")},
              "prompt_len_median": (sorted(e["prompt_len"] for e in entries)[len(entries) // 2] if entries else None),
              "settings": {"k_calls": k_calls, "max_model_len": max_model_len, "answer_cap": answer_cap,
                           "think_budget": think_budget, "k_recent": k_recent},
              "problems": list(problem_paths), "runs": list(run_roots)}
    with open(os.path.join(out_dir, "pool_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1)
    os.replace(tmp, os.path.join(out_dir, "pool.jsonl"))       # pool.jsonl last: its presence means done
    return report


# ═══════════════════════════ dataset + sampler (trainer) ═══════════════════════

def _cfg_get(cfg, key, default):
    try:
        v = cfg.get(key, default)
    except AttributeError:
        v = default
    return default if v is None else v


def _key_cell_of_entry(e: dict) -> str:
    """cbr1: the cell (family | phase) of a pool entry."""
    return f"{e['family_id']}|{e['phase']}"


def _key_cell(key: str) -> str:
    """pkb1 (impl_t4d1's cap3): the cell of a draw key ("T4|improve#bare" -> "T4|improve")."""
    return str(key).partition("#")[0]


def _key_cls(key: str) -> Optional[str]:
    return str(key).partition("#")[2] or None


def _schedule(counts: Dict[str, int], families=FAMILIES) -> List[str]:
    """cap1: one update's family order; family f's k-th start sits at (k + 0.5) / n_f of the update."""
    keys = []
    for fi, f in enumerate(families):
        n = int(counts.get(f, 0))
        keys += [((k + 0.5) / n, fi, f) for k in range(n)]
    return [f for _, _, f in sorted(keys)]


class DoptPrefixDataset(Dataset):
    """data.custom_cls for veRL: constructor signature of verl/trainer/ppo/utils.py create_rl_dataset."""

    def __init__(self, data_files, tokenizer=None, processor=None, config=None, max_samples: int = -1):
        if isinstance(data_files, str):
            files = [data_files]
        else:
            files = [str(f) for f in data_files]       # list / tuple / ListConfig
        self.entries: List[dict] = []
        for fp in files:
            root = os.path.dirname(os.path.abspath(fp))
            with open(fp, encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        e = json.loads(line)
                        if not os.path.isabs(e["log"]):
                            e["log"] = os.path.join(root, e["log"])
                        self.entries.append(e)
        cfg = config if config is not None else {}
        self.n_items = int(_cfg_get(cfg, "dopt_virtual_len", 10 ** 7))
        self.k_calls = int(_cfg_get(cfg, "dopt_k_calls", 2))
        self.rng = random.Random(int(_cfg_get(cfg, "seed", 0)))
        fams = _cfg_get(cfg, "dopt_families", None)            # rs1: family ids of the pool (absent = cap1's four)
        self.families = tuple(str(f) for f in fams) if fams else FAMILIES
        assert len(set(self.families)) == len(self.families) and self.families, self.families
        # cap1: per-family counts, phase filter and fixed / learner cycle (module docstring); absent = run2's draw
        fc = _cfg_get(cfg, "dopt_fam_counts", None)
        self.fam_counts = {str(k): int(v) for k, v in dict(fc).items()} if fc else None
        fp = _cfg_get(cfg, "dopt_fam_phase", None)
        self.fam_phase = {str(k): str(v) for k, v in dict(fp).items()} if fp else {}
        self.fix_min = int(_cfg_get(cfg, "dopt_fix_min_entries", 0) or 0)
        fl = _cfg_get(cfg, "dopt_fam_fix_lrn", None)
        self.fam_fix_lrn = {str(k): (int(v[0]), int(v[1])) for k, v in dict(fl).items()} if fl else {}
        for f in list(self.fam_counts or {}) + list(self.fam_phase) + list(self.fam_fix_lrn):
            assert f in self.families, f"cap1 keys name unknown family {f} (dopt_families {self.families})"
        assert all(p in ("repair", "improve") for p in self.fam_phase.values()), self.fam_phase
        assert all(a >= 0 and b >= 0 and a + b > 0 for a, b in self.fam_fix_lrn.values()), self.fam_fix_lrn
        if self.fam_counts:
            tb = int(_cfg_get(cfg, "train_batch_size", 0))
            assert tb in (0, sum(self.fam_counts.values())), \
                f"dopt_fam_counts sum {sum(self.fam_counts.values())} != train_batch_size {tb}"
        self.sched = _schedule(self.fam_counts, self.families) if self.fam_counts else None
        # imp1: per-cell counts and fixed / learner cycle (module docstring); absent = rs1's draw
        cc = _cfg_get(cfg, "dopt_cell_counts", None)
        self.cells = None                                      # the drawn cells "<family>|<phase>", None = rs1's rules
        self.cls_keys: Dict[str, List[str]] = defaultdict(list)   # pkb1: cell -> its draw keys with a class
        self._cls: Optional[str] = None                        # pkb1: class filter of the draw in progress
        qf = str(_cfg_get(cfg, "dopt_quota_file", "") or "")
        if qf:                                                 # pkb1: the stage's quotas (scripts/quotas_pkb1.py)
            assert not cc, "dopt_quota_file replaces dopt_cell_counts / dopt_cell_fix_lrn"
            with open(qf, encoding="utf-8") as f:
                q = json.load(f)
            cell_counts = {str(k): int(v) for k, v in dict(q["cell_counts"]).items()}
            cell_fl = {str(k): (int(v[0]), int(v[1])) for k, v in dict(q["cell_fix_lrn"]).items()}
            anchor_q = {str(k): int(v) for k, v in dict(q.get("anchor") or {}).items() if int(v) > 0}   # cbd1
            assert all(_is_anchor(k) for k in anchor_q), anchor_q
            anchor_n = sum(anchor_q.values())                  # mfr1: {"T2pub|anchor": n}; cbd1: one key per family
        elif cc:
            cell_counts = {f"{f}|{p}": int(n) for f, d in dict(cc).items() for p, n in dict(d).items()}
            cl = _cfg_get(cfg, "dopt_cell_fix_lrn", None)
            cell_fl = ({f"{f}|{p}": (int(v[0]), int(v[1])) for f, d in dict(cl).items() for p, v in dict(d).items()}
                       if cl else {})
        if not qf:
            anchor_n, anchor_q = 0, {}
        self.anchor_q = anchor_q                                # cbd1
        self.anchor_n = anchor_n                                # mfr1
        if qf or cc:
            assert not (self.fam_counts or self.fam_phase or self.fam_fix_lrn), \
                "dopt_cell_counts replaces dopt_fam_counts, dopt_fam_phase and dopt_fam_fix_lrn"
            for k in sorted(cell_counts):
                if _key_cls(k):
                    assert _key_cell(k).endswith("|improve"), f"only improve cells take a draw class, got {k}"
                    self.cls_keys[_key_cell(k)].append(k)
            for c in list(cell_counts) + list(cell_fl):
                f, p = _key_cell(c).split("|")
                assert f in self.families and p in ("repair", "improve"), \
                    f"cell keys name unknown cell {c} (dopt_families {self.families})"
            assert all(n >= 0 for n in cell_counts.values()) and sum(cell_counts.values()) + anchor_n > 0, cell_counts
            assert all(a >= 0 and b >= 0 and a + b > 0 for a, b in cell_fl.values()), cell_fl
            tb = int(_cfg_get(cfg, "train_batch_size", 0))
            assert tb in (0, sum(cell_counts.values()) + anchor_n), \
                f"dopt_cell_counts sum {sum(cell_counts.values())} + anchor {anchor_n} != train_batch_size {tb}"
            order = tuple(k for f in self.families for p in ("repair", "improve") for k in sorted(cell_counts)
                          if _key_cell(k) == f"{f}|{p}")
            self.cells = frozenset(_key_cell(c) for c in order if cell_counts[c] > 0)
            self.fam_fix_lrn = cell_fl                         # _cycle is asked per unit of the draw = per cell
            if anchor_n:                                       # mfr1: the anchor draws take their place in the schedule
                self.sched = _schedule({**cell_counts, **anchor_q}, order + tuple(sorted(anchor_q)))
            else:
                self.sched = _schedule(cell_counts, order)     # units of the draw: cells in place of families
        # imp1: per-cell window (counted calls of a continuation) and reward function name, stamped on every draw
        cw = _cfg_get(cfg, "dopt_cell_window", None)
        self.cell_window = {f"{f}|{p}": int(n) for f, d in dict(cw).items() for p, n in dict(d).items()} if cw else {}
        cr = _cfg_get(cfg, "dopt_cell_reward", None)
        self.cell_reward = {f"{f}|{p}": str(n) for f, d in dict(cr).items() for p, n in dict(d).items()} if cr else {}
        cg = _cfg_get(cfg, "dopt_cell_gamma", None)      # imp1: gamma per cell
        self.cell_gamma = {f"{f}|{p}": float(g) for f, d in dict(cg).items() for p, g in dict(d).items()} if cg else {}
        assert all(0.0 < g <= 1.0 for g in self.cell_gamma.values()), self.cell_gamma
        assert all(n >= 1 for n in self.cell_window.values()), self.cell_window
        assert all(n in REWARD_FNS for n in self.cell_reward.values()), \
            f"dopt_cell_reward {self.cell_reward}: names must be in dopt_rl.reward.REWARD_FNS {sorted(REWARD_FNS)}"
        if self.cells is not None:
            miss = sorted(c for c in self.cells if c not in self.cell_window or c not in self.cell_reward)
            assert not miss, f"drawn cells without dopt_cell_window / dopt_cell_reward: {miss}"
        ct = _cfg_get(cfg, "dopt_cell_tree", None)       # txr1: search-tree cells and their shape
        self.cell_tree = ({f"{f}|{p}": {k: int(v) for k, v in dict(t).items()} for f, d in dict(ct).items()
                           for p, t in dict(d).items()} if ct else {})
        # fcr1: flat cells with an archive / an E_c buffer, and the cells' value function (module docstring)
        self.flat_arch = frozenset(str(c) for c in (_cfg_get(cfg, "dopt_flat_arch", None) or []))
        self.flat_replay = frozenset(str(c) for c in (_cfg_get(cfg, "dopt_flat_replay", None) or []))
        cv = _cfg_get(cfg, "dopt_cell_value", None)
        self.cell_value = {f"{f}|{p}": str(n) for f, d in dict(cv).items() for p, n in dict(d).items()} if cv else {}
        assert not ((self.flat_arch | self.flat_replay) & set(self.cell_tree)), "a flat cell is also a tree cell"
        # exr1b (coordinator 12-19 07:50): T2pub records valued by the capped fin_t2cd are moved aside at the switch
        self.exr1b_aside = [str(x) for x in (_cfg_get(cfg, "dopt_exr1b_aside", None) or [])]
        self.arch_ucb = frozenset(str(c) for c in (_cfg_get(cfg, "dopt_arch_ucb", None) or []))   # cbr1
        self.arch_seed = str(_cfg_get(cfg, "dopt_arch_seed", "") or "")                           # cbr1
        self.arch_frontier = frozenset(str(c) for c in (_cfg_get(cfg, "dopt_arch_frontier", None) or []))   # mfr1
        self.anchor_entries: List[dict] = []                   # mfr1: stored T2pub starts (KL-only draws)
        self.anchor_by_pid: Dict[str, List[int]] = defaultdict(list)
        self.anchor_last: Dict[str, int] = {}
        self.anchor_by_fp: Dict[str, Dict[str, List[int]]] = defaultdict(lambda: defaultdict(list))   # cbd1
        ap = str(_cfg_get(cfg, "dopt_anchor_pool", "") or "")
        if self.anchor_n:
            assert ap and os.path.exists(ap), f"quota anchor {self.anchor_n} needs data.dopt_anchor_pool ({ap!r})"
            root = os.path.dirname(os.path.abspath(ap))
            with open(ap, encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        e = json.loads(line)
                        if not os.path.isabs(e["log"]):
                            e["log"] = os.path.join(root, e["log"])
                        self.anchor_by_pid[e["problem_id"]].append(len(self.anchor_entries))
                        self.anchor_by_fp[str(e["family_id"])][e["problem_id"]].append(len(self.anchor_entries))
                        self.anchor_entries.append(e)
            assert self.anchor_entries, f"{ap} holds no entry"
            for k in self.anchor_q:                            # cbd1: every anchor unit has entries of its family
                assert self.anchor_by_fp.get(k[: -len(ANCHOR_SUFFIX)]), f"{ap} holds no {k} entry"
        self.arch_sig: Dict[str, float] = {}           # cbr1: UCB statistics per archive key
        self.arch_obs: Dict[str, int] = {}
        self.arch_picks: Dict[str, int] = {}
        self.arch: Dict[str, str] = {}                 # txr1: archive cell -> prefix id of its entry
        self.arch_val: Dict[str, Optional[float]] = {}
        self.arch_used: set = set()                    # txr1: archive cells drawn in this update
        self._arch_mode = False
        self.replay: Dict[str, Dict[str, dict]] = {}   # exr1: E_c, cell -> {start prefix id: record}
        self.replay_used: set = set()                  # exr1: (cell, start) drawn from E_c in this update
        self.replay_problem_last: Dict[str, int] = {}  # exr1: "cell|problem" -> update of its last replay draw
        self.draw_cell: Dict[str, int] = {}
        self.prev_draw_cell: Dict[str, int] = {}
        self.update = 0
        self.arm_sig: Dict[str, float] = {}       # sum of group values (contrast 0/1) per arm
        self.arm_obs: Dict[str, int] = {}         # finished groups per arm
        self.arm_picks: Dict[str, int] = {}       # draws per arm (UCB n_a)
        self.problem_last: Dict[str, int] = {}
        self.zero_streak: Dict[str, int] = {}
        self.retired_until: Dict[str, int] = {}
        self.pending: List[str] = []              # prefix ids drawn since the last observe()
        self._index()
        self._mix_init()
        self._seed_arch()                          # cbr1
        # P7 fallback: the pair run starts from the sampler state after GPG update 1 (written by the
        # trainer at the trigger); veRL's own data.pt restore overrides it on a pair-run resume.
        init_state = str(_cfg_get(cfg, "dopt_init_state", "") or "")
        if init_state and os.path.exists(init_state):
            self.load_state_dict(torch.load(init_state, weights_only=False))

    def _seed_arch(self) -> None:
        """cbr1: archive entries of data.dopt_arch_seed (module docstring), when the pool holds none."""
        if not self.arch_seed or any(e.get("arch") for e in self.entries):
            return
        if not os.path.exists(self.arch_seed):
            raise FileNotFoundError(f"dopt_arch_seed {self.arch_seed} missing")
        n = 0
        with open(self.arch_seed, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                e = json.loads(line)
                cell = f"{e['family_id']}|{e['phase']}"
                if e["prefix_id"] in self.by_id or cell not in self.flat_arch or (self.cells is not None
                                                                                   and cell not in self.cells):
                    continue
                self.seq += 1
                e.update({"source": "learner", "created": 0, "seq": self.seq})
                self.by_id[e["prefix_id"]] = len(self.entries)
                self.entries.append(e)
                n += 1
        self._index()
        self._arch_rebuild()
        print(f"[pool] cbr1: {n} archive entries seeded from {self.arch_seed}", flush=True)

    def _index(self):
        self.fix_count: Dict[str, int] = defaultdict(int)       # cap1: fixed entries per stratum
        for e in self.entries:
            if not self._is_learner(e):
                self.fix_count[e["stratum"]] += 1
        self.by_id = {e["prefix_id"]: i for i, e in enumerate(self.entries)}
        self.by_arm: Dict[str, Dict[str, List[int]]] = {}
        for i, e in enumerate(self.entries):
            self.by_arm.setdefault(e["stratum"], {}).setdefault(e["problem_id"], []).append(i)

    def __len__(self):
        return self.n_items

    # ── mix1 (12-04, roundtable 20261204-095633-b1e1 P9): explicit fixed / learner allocation ──────────
    # Per update and family: FIX_SLOTS fixed starts + LRN_SLOTS learner starts (64 + 64 of 128 in all).
    # Fixed: two starts reserved for every target stratum (strata that held a fixed prefix at migration), so the
    #   progress metric sees every stratum each update; reserved draws ignore the timed no-contrast retirement.
    #   Surplus fixed slots: UCB over the fixed arms. Fixed entries are never evicted.
    # Learner: one start per occupied call bin, the rest by UCB over the learner arms. One end state is admitted
    #   per draw (uniform over its eligible siblings); at most LRN_PER_STRATUM per stratum and LRN_PER_CELL per
    #   (stratum, problem), oldest out first; out for good after LRN_MAX_AGE updates, after two groups in a row
    #   without contrast, or when a draw of it returns no rows.
    # Arm statistics are kept per source ("F:<stratum>", "L:<stratum>") and start empty at the switch.
    def _mix_init(self):
        self.mix_version = 1
        self.mix_sig: Dict[str, float] = {}
        self.mix_obs: Dict[str, int] = {}
        self.mix_picks: Dict[str, int] = {}
        self.fam_draws: Dict[str, int] = {}       # draws per family since the last observe()
        self.draw_src: Dict[str, int] = {"F": 0, "L": 0}
        self.prev_draw_src: Dict[str, int] = {"F": 0, "L": 0}
        self.seq = 0                              # insertion order of learner entries
        self.legacy: dict = {}
        self.target_strata = self._fixed_strata()

    @staticmethod
    def _is_learner(e: dict) -> bool:
        return e.get("source") == "learner"

    def _fixed_strata(self) -> List[str]:
        out = set()
        for e in self.entries:
            if not self._is_learner(e) and self.retired_until.get(e["prefix_id"], 0) < FOREVER:
                out.add(e["stratum"])
        return sorted(out)

    # ── sampling ───────────────────────────────────────────────────────────────
    def _live(self, i: int) -> bool:
        return self.retired_until.get(self.entries[i]["prefix_id"], 0) <= self.update

    def _usable(self, i: int, src: str, allow_timed: bool = False) -> bool:
        e = self.entries[i]
        if (src == "L") != self._is_learner(e):
            return False
        if src == "L" and bool(e.get("arch")) != self._arch_mode:   # txr1: archive entries only in an archive draw
            return False
        if self._cls is not None and e.get("cls") != self._cls:   # pkb1: the draw key's class, every draw path
            return False
        until = self.retired_until.get(e["prefix_id"], 0)
        return until < FOREVER if allow_timed else until <= self.update

    def _arm_ok(self, arm: str, src: str = "L") -> bool:
        """cap1: a family listed in dopt_fam_phase is drawn only from strata of that phase; a fixed stratum with
        fewer than dopt_fix_min_entries fixed entries is not drawn from its fixed entries."""
        if src == "F" and self.fix_min and self.fix_count.get(arm, 0) < self.fix_min:
            return False
        parts = arm.split("|")
        if self.cells is not None:                 # imp1: only strata of a drawn cell (family x phase)
            return "|".join(parts[:2]) in self.cells
        want = self.fam_phase.get(parts[0])
        return want is None or (len(parts) > 1 and parts[1] == want)

    def _cycle(self, fam: str):
        return self.fam_fix_lrn.get(fam, (FIX_SLOTS, LRN_SLOTS))

    def _arms(self, fam: Optional[str], src: str, allow_timed: bool = False) -> List[str]:
        return [a for a, probs in self.by_arm.items()
                if (fam is None or a.startswith(fam + "|")) and self._arm_ok(a, src)
                and any(self._usable(i, src, allow_timed) for v in probs.values() for i in v)]

    def _ucb_value(self, arm: str, src: str, N: int) -> float:
        key = f"{src}:{arm}"
        n = self.mix_picks.get(key, 0)
        if n == 0:
            return math.inf                        # unvisited arms first (Paprika Alg. 1)
        mean = self.mix_sig.get(key, 0.0) / max(1, self.mix_obs.get(key, 0))
        return mean + UCB_C * math.sqrt(2.0 * math.log(max(N, 1)) / n)

    def _ucb_arm(self, fam: Optional[str], src: str, arms: Optional[List[str]] = None) -> Optional[str]:
        live = self._arms(fam, src)
        if arms is not None:
            live = [a for a in live if a in set(arms)]
        if not live:
            return None
        N = sum(self.mix_picks.get(f"{src}:{a}", 0) for a in self._arms(fam, src))
        best, best_v = None, -math.inf
        for a in sorted(live):
            v = self._ucb_value(a, src, N)
            if v > best_v:
                best, best_v = a, v
        return best

    def _pick(self, arm: str, src: str, allow_timed: bool = False) -> Optional[int]:
        probs = sorted(self.by_arm.get(arm, {}), key=lambda pid: (self.problem_last.get(pid, -1), self.rng.random()))
        for pid in probs:
            cand = [i for i in self.by_arm[arm][pid] if self._usable(i, src, allow_timed)]
            if cand:
                self.problem_last[pid] = self.update
                return self.rng.choice(cand)
        return None

    def _draw_fixed(self, key: str, slot: int) -> Optional[int]:
        fam = _key_cell(key)                       # pkb1: strata by the cell, slots by the draw key
        targets = [s for s in self.target_strata if s.startswith(fam + "|") and self._arm_ok(s, "F")]
        targets = [s for s in targets if any(self._usable(i, "F", True) for v in self.by_arm.get(s, {}).values()
                                             for i in v)] if self._cls is not None else targets
        reserve = [s for s in targets for _ in range(FIX_PER_STRATUM)][:self._cycle(key)[0]]
        if slot < len(reserve):                    # reserved start: timed retirement does not apply
            i = self._pick(reserve[slot], "F", allow_timed=True)
            if i is not None:
                return i
        arm = self._ucb_arm(fam, "F")              # surplus slots, and slots of an exhausted stratum
        if arm is not None:
            return self._pick(arm, "F")
        for k in range(len(targets)):              # only timed-retired fixed entries left: rotate the strata
            i = self._pick(targets[(slot + k) % len(targets)], "F", allow_timed=True)
            if i is not None:
                return i
        return None

    def _draw_learner(self, key: str, slot: int) -> Optional[int]:
        fam = _key_cell(key)
        arms = self._arms(fam, "L")
        if not arms:
            return None
        bins = sorted({a.rsplit("|", 1)[1] for a in arms})     # occupied call bins: one reserved start each
        if slot < len(bins):
            arm = self._ucb_arm(fam, "L", [a for a in arms if a.endswith("|" + bins[slot])])
        else:
            arm = self._ucb_arm(fam, "L")
        return None if arm is None else self._pick(arm, "L")

    def _draw_arch(self, key: str) -> Optional[int]:
        """txr1: one start from an archive cell not drawn yet in this update (least recently drawn circuit first)."""
        cell = _key_cell(key)
        if cell not in self.cell_tree and cell not in self.flat_arch:      # fcr1: flat archive cells too
            return None
        self._arch_mode = True
        try:
            need = self._need(cell)
            cand = [i for i, e in enumerate(self.entries)
                    if e.get("arch") and e["arch"] not in self.arch_used and f"{e['family_id']}|{e['phase']}" == cell
                    and int(e["remaining"]) >= need
                    and self._usable(i, "L") and self._arm_ok(e["stratum"], "L")]
        finally:
            self._arch_mode = False
        if not cand:
            return None
        cand.sort(key=lambda i: (self.problem_last.get(self.entries[i]["problem_id"], -1), self.rng.random()))
        i = cand[0]
        fresh = ([j for j in cand if self.arch_picks.get(self.entries[j]["arch"], 0) == 0]
                 if cell in self.arch_frontier else [])
        if fresh:                                  # mfr1: never-drawn keys first, most signature axes first
            fresh.sort(key=lambda j: (-_popcount(self.entries[j]["arch"]),
                                      self.problem_last.get(self.entries[j]["problem_id"], -1), self.rng.random()))
            i = fresh[0]
            k_ = self.entries[i]["arch"]
            self.arch_picks[k_] = self.arch_picks.get(k_, 0) + 1
            self.draw_cell[f"arch_fresh:{cell}"] = self.draw_cell.get(f"arch_fresh:{cell}", 0) + 1
        elif cell in self.arch_ucb:                # cbr1: within the problem, the archive key by UCB
            pid0 = self.entries[i]["problem_id"]
            sub = [j for j in cand if self.entries[j]["problem_id"] == pid0]
            N = sum(self.arch_picks.get(self.entries[j]["arch"], 0) for j in cand)

            def ucb(j):
                k = self.entries[j]["arch"]
                n = self.arch_picks.get(k, 0)
                if n == 0:
                    return math.inf
                mean = self.arch_sig.get(k, 0.0) / max(1, self.arch_obs.get(k, 0))
                return mean + UCB_C * math.sqrt(2.0 * math.log(max(N, 1)) / n)
            vals = {j: ucb(j) for j in sub}
            top = max(vals.values())
            i = self.rng.choice(sorted(j for j in sub if vals[j] == top))
            k_ = self.entries[i]["arch"]
            self.arch_picks[k_] = self.arch_picks.get(k_, 0) + 1
        self.arch_used.add(self.entries[i]["arch"])
        self.problem_last[self.entries[i]["problem_id"]] = self.update
        k_ = f"arch:{cell}"
        self.draw_cell[k_] = self.draw_cell.get(k_, 0) + 1
        return i

    def _draw_replay(self, key: str) -> Optional[dict]:
        """exr1: one record of E_c of the key's cell (module docstring), or None."""
        cell = _key_cell(key)
        if cell not in self.cell_tree and cell not in self.flat_replay:    # fcr1: flat E_c cells too
            return None
        need = self._need(cell)
        cand = [(st, r) for st, r in (self.replay.get(cell) or {}).items()
                if (cell, st) not in self.replay_used and int(r["entry"].get("remaining", 0)) >= need]
        if not cand:
            return None
        # mfr1: the highest G+(tau*) among the problems not replayed in this update; ties within REPLAY_TIE by the lowest
        # mean surprisal of tau*, then at random
        fresh = [(st, r) for st, r in cand
                 if self.replay_problem_last.get(f"{cell}|{r['entry']['problem_id']}", -1) != self.update]
        pool_ = fresh or cand
        gmax = max(float(r["G"]) for _st, r in pool_)
        ties = [(st, r) for st, r in pool_ if float(r["G"]) >= gmax - REPLAY_TIE]
        st, r = min(ties, key=lambda x: (float(x[1]["surp"]) if x[1].get("surp") is not None else math.inf,
                                         self.rng.random()))
        pid = r["entry"]["problem_id"]
        self.replay_used.add((cell, st))
        self.replay_problem_last[f"{cell}|{pid}"] = self.update
        r["last"] = self.update
        k_ = f"replay:{cell}"
        self.draw_cell[k_] = self.draw_cell.get(k_, 0) + 1
        return {"start": st, "rec": r, "cell": cell}

    def _item(self, e: dict, extra: Optional[dict] = None) -> dict:
        cell = f"{e['family_id']}|{e['phase']}"
        info = dict(e)
        if cell in self.cell_window:               # imp1: the cell's window, capped by the calls left in the state
            info["window"] = max(1, min(self.cell_window[cell], int(e["remaining"])))
        if cell in self.cell_reward:               # imp1: the cell's reward function (dopt_rl.reward.REWARD_FNS)
            info["reward_fn"] = self.cell_reward[cell]
        if cell in self.cell_gamma:                # imp1: the cell's gamma (agent_loop.py session returns)
            info["gamma"] = self.cell_gamma[cell]
        if cell in self.cell_tree:                 # txr1: a search tree (agent_loop.py _tree)
            info["tree"] = dict(self.cell_tree[cell])
        if cell in self.cell_value:                # fcr1: the cell's value function (harness_worker.py)
            info["value_fn"] = self.cell_value[cell]
        if extra:
            info.update(extra)
        return {   # the fields of RLHFDataset.__getitem__ (verl/utils/dataset/rl_dataset.py:386-412)
            "raw_prompt": [{"role": "user", "content": f"dopt prefix {e['prefix_id']}"}],   # placeholder
            "dummy_tensor": torch.tensor([0], dtype=torch.uint8),
            "index": int(self.by_id.get(e["prefix_id"], 0)),
            "data_source": e["family"],
            "agent_name": "dopt_b1",
            "extra_info": info,
            "tools_kwargs": {},
            "interaction_kwargs": {},
        }

    def __getitem__(self, item):
        if self.sched is not None:                 # cap1: per-family counts; imp1: per-cell counts, and `fam` below
            # is then the cell "<family>|<phase>": slot counter, cycle and both draws work on it as on a family
            # (their stratum match is the prefix "<unit>|")
            fam = self.sched[int(item) % len(self.sched)]
        else:
            fam = self.families[int(item) % len(self.families)]
        if _is_anchor(fam):                        # mfr1: KL-only T2pub start; cbd1: any family's anchor unit
            return self._draw_anchor(fam)
        fix, lrn = self._cycle(fam)
        slot = self.fam_draws.get(fam, 0) % (fix + lrn)
        self.fam_draws[fam] = self.fam_draws.get(fam, 0) + 1
        order = ("F", "L") if slot < fix else ("L", "F")   # a source with no entry hands its slot over
        if slot >= fix and self.replay and (slot - fix) < (lrn + 1) // 2:   # exr1: replay slots of the key
            got = self._draw_replay(fam)
            if got is not None:
                r = got["rec"]
                return self._item(dict(r["entry"]), {"replay": {"rid": r["rid"], "path": r["path"], "G": float(r["G"]),
                                                               "cell": got["cell"], "start": got["start"]}})
        i = src = None
        req_key, cell_k = fam, _key_cell(fam)
        cls = _key_cls(fam)
        # pkb1 (impl_t4d1 cap3): the key's class first, then the other classes of the cell, then the cell unfiltered
        classes = ([cls] + [_key_cls(k2) for k2 in self.cls_keys.get(cell_k, []) if _key_cls(k2) != cls] + [None]
                   if cls else [None])
        for ci, c_ in enumerate(classes):
            self._cls = c_
            try:
                for src in order:
                    sub = slot if src == "F" else max(0, slot - fix)
                    if src == "F":
                        i = self._draw_fixed(fam, sub)
                    else:                          # txr1: the archive first, then the learner store
                        i = self._draw_arch(fam)
                        if i is None:
                            i = self._draw_learner(fam, sub)
                    if i is not None:
                        break
            finally:
                self._cls = None
            if i is not None:
                if ci > 0:
                    k_ = f"key:{req_key}->{c_}"
                    self.draw_cell[k_] = self.draw_cell.get(k_, 0) + 1
                break
        if i is None:                              # the family has nothing left: any family, then lift timed retirements
            for src in ("F", "L"):
                arm = self._ucb_arm(None, src)
                i = None if arm is None else self._pick(arm, src)
                if i is not None:
                    break
        if i is None:
            self.retired_until = {k: v for k, v in self.retired_until.items() if v >= FOREVER}
            for src in ("F", "L"):
                arm = self._ucb_arm(None, src)
                i = None if arm is None else self._pick(arm, src)
                if i is not None:
                    break
        if i is None:
            raise RuntimeError("no live prefix left in the pool")
        e = self.entries[i]
        key = f"{src}:{e['stratum']}"
        self.mix_picks[key] = self.mix_picks.get(key, 0) + 1
        self.draw_src[src] = self.draw_src.get(src, 0) + 1
        cell = f"{e['family_id']}|{e['phase']}"
        self.draw_cell[cell] = self.draw_cell.get(cell, 0) + 1
        if self.cls_keys.get(cell):                # pkb1: realised class and source of a classed cell
            k_ = f"{cell}#{e.get('cls')}|{src}"
            self.draw_cell[k_] = self.draw_cell.get(k_, 0) + 1
        self.pending.append(e["prefix_id"])
        return self._item(e)

    def _draw_anchor(self, key: str = ANCHOR_KEY) -> dict:
        """mfr1: the least recently drawn airfoil, one of its stored prefixes uniformly (module docstring). cbd1: the same
        rule within the unit's family (key "<family>|anchor"): the least recently drawn problem of the family, one of
        its stored prefixes uniformly."""
        fam = key[: -len(ANCHOR_SUFFIX)]
        by = self.anchor_by_fp[fam]
        pids = sorted(by, key=lambda p: (self.anchor_last.get(f"{fam}|{p}", -1), self.rng.random()))
        pid = pids[0]
        self.anchor_last[f"{fam}|{pid}"] = self.update
        e = self.anchor_entries[self.rng.choice(by[pid])]
        self.draw_cell[key] = self.draw_cell.get(key, 0) + 1
        return self._item(e, {"anchor": True})

    # ── feedback from DoptTrainerSync ──────────────────────────────────────────
    @staticmethod
    def _draw_uid(log: str) -> str:
        """Draw identity of a session: the uid in its log basename (<uid>__s<sess>.jsonl)."""
        return os.path.basename(str(log)).split("__s")[0]

    def _tree_need(self, cell: str) -> int:
        """txr1c: calls a start of a tree cell needs for a full tree (L1 + L2)."""
        t = self.cell_tree.get(cell) or {}
        return int(t.get("L1", 0)) + int(t.get("L2", 0))

    def _need(self, cell: str) -> int:
        """fcr1: calls an archive / E_c start of a cell needs: a tree cell's L1 + L2, a flat cell's window."""
        if cell in self.cell_tree:
            return self._tree_need(cell)
        return int(self.cell_window.get(cell, self.k_calls))

    def _admit_arch(self, sessions: List[dict]) -> None:
        """txr1: archive admission of leaf end states (module docstring)."""
        for s0 in sorted(sessions, key=lambda x: str(x.get("log"))):
            arecs = s0.get("arch")
            if isinstance(arecs, dict):
                arecs = [arecs]
            for a in (arecs or []):
                self._admit_arch1(s0, a)

    def _admit_arch1(self, s: dict, a: dict) -> None:
        """txr1 / txr1c archive admission of one record (exr1: one of a leaf's records). fcr1: flat archive cells too,
        and a record with its own prefix (upto, calls, phase: a T1pub|repair violated-spec-set state inside the window)."""
        if True:
            own = a is not None and a.get("upto") is not None          # fcr1: a state inside the window
            if not a or not s.get("log") or (not own and (s.get("done") or not s.get("end_fit"))):
                return
            fam = s["family_id"]
            ph = str(a.get("phase") or s["phase_end"]) if own else s["phase_end"]
            calls = int(a["calls"]) if own else int(s["end_calls"])
            upto = int(a["upto"]) if own else int(s["decisions_end"])
            cell = f"{fam}|{ph}"
            if s["B"] - calls < max(self.k_calls, self._need(cell)):   # txr1c; fcr1: a flat cell's window
                return
            if (cell not in self.cell_tree and cell not in self.flat_arch) or (self.cells is not None
                                                                               and cell not in self.cells):
                return
            if not self._arm_ok(stratum_of(fam, ph, calls)):
                return
            key = str(a["key"])
            old = self.arch.get(key)
            live = old is not None and old in self.by_id and self.retired_until.get(old, 0) < FOREVER
            if live and not a.get("replace") and (a["cls"] not in ("feas", "vs", "post") or a.get("val") is None
                                                  or self.arch_val.get(key) is None
                                                  or float(a["val"]) <= float(self.arch_val[key])):
                return
            pid = hashlib.sha256(f"{s['log']}|{upto}|arch|{key}".encode()).hexdigest()[:16]
            if pid in self.by_id:
                return
            self.seq += 1
            fit = s.get("end_fit") if not own else None
            e = {"prefix_id": pid, "source": "learner", "family": s["family"], "family_id": fam,
                 "problem_id": s["problem_id"], "group_id": s.get("group_id"), "log": s["log"],
                 "upto": upto, "calls": calls, "remaining": s["B"] - calls,
                 "phase": ph, "stratum": stratum_of(fam, ph, calls),
                 "s_P": improve_scale(fam, ph, s["s_P"]),
                 "k_used": fit["k_used"] if fit else None, "prompt_len": fit["prompt_len"] if fit else None,
                 "created": self.update, "seq": self.seq, "cls": str(a["cls"]), "arch": key,
                 "arch_val": None if a.get("val") is None else float(a["val"])}
            if live:
                self.retired_until[old] = FOREVER
            self.by_id[pid] = len(self.entries)
            self.entries.append(e)
            self.arch[key], self.arch_val[key] = pid, e["arch_val"]
            if cell in self.arch_frontier:         # mfr1: a created or strictly improved key is a fresh frontier
                self.arch_picks[key] = 0

    def replay_update(self, ops: List[dict]) -> Dict[str, int]:
        """exr1: E_c changes decided by the trainer from this update's trees (trainer.py _exr1_observe):
        {"op": "admit" | "replace", "cell", "start", "entry", "path", "G", "rid"} (admit: a new record or a higher G+ for
        the start; replace: the replay start's own fresh leaf beat tau*) and {"op": "retire", "cell", "start"}."""
        n = defaultdict(int)
        for o in ops:
            d = self.replay.setdefault(str(o["cell"]), {})
            st = str(o["start"])
            if o["op"] == "retire":
                if d.pop(st, None) is not None:
                    n["retire"] += 1
                continue
            old = d.get(st)
            if old is not None and o["op"] == "admit" and float(o["G"]) <= float(old["G"]):
                continue
            if old is None and not o.get("entry"):
                continue
            rec = {"entry": dict(o["entry"]) if o.get("entry") else dict(old["entry"]), "path": str(o["path"]),
                   "G": float(o["G"]), "rid": str(o["rid"]), "created": self.update, "surp": o.get("surp"),
                   "last": int(old.get("last", -1)) if old else -1}
            d[st] = rec
            n[o["op"] if old is None or o["op"] == "replace" else "update"] += 1
        return dict(n)

    def _arch_rebuild(self) -> None:
        self.arch, self.arch_val = {}, {}
        for e in self.entries:
            if e.get("arch") and not str(e["arch"]).startswith(("feas|", "post|", "vs|")):   # txr1c; fcr1: vs keys
                e["arch"] = f"{e.get('cls') or 'feas'}|{e['arch']}"
            if e.get("arch") and self.retired_until.get(e["prefix_id"], 0) < FOREVER:
                self.arch[e["arch"]] = e["prefix_id"]
                self.arch_val[e["arch"]] = e.get("arch_val")

    def _admit(self, sessions: List[dict]) -> None:
        if self.cell_tree or self.flat_arch:                # fcr1: flat archive cells too
            self._admit_arch(sessions)
        by_uid: Dict[str, List[dict]] = defaultdict(list)
        for s in sessions:
            if not s.get("log") or s.get("done") or not s.get("end_fit"):
                continue
            if s["B"] - s["end_calls"] < self.k_calls:
                continue
            if self.cls_keys.get(f"{s['family_id']}|{s['phase_end']}") and not s.get("cls_end"):
                continue                           # pkb1: an end state outside the cell's draw classes
            by_uid[self._draw_uid(s["log"])].append(s)
        for uid in sorted(by_uid):
            s = self.rng.choice(sorted(by_uid[uid], key=lambda x: str(x["log"])))   # one end state per draw
            pid = hashlib.sha256(f"{s['log']}|{s['decisions_end']}".encode()).hexdigest()[:16]
            if pid in self.by_id:
                continue
            fam = s["family_id"]
            if not self._arm_ok(stratum_of(fam, s["phase_end"], s["end_calls"])):   # cap1: phase filter
                continue
            self.seq += 1
            e = {"prefix_id": pid, "source": "learner", "family": s["family"], "family_id": fam,
                 "problem_id": s["problem_id"], "group_id": s.get("group_id"), "log": s["log"],
                 "upto": s["decisions_end"], "calls": s["end_calls"], "remaining": s["B"] - s["end_calls"],
                 "phase": s["phase_end"], "stratum": stratum_of(fam, s["phase_end"], s["end_calls"]),
                 "s_P": improve_scale(fam, s["phase_end"], s["s_P"]),      # imp1: 1 in the log-ratio improve cells
                 "k_used": s["end_fit"]["k_used"], "prompt_len": s["end_fit"]["prompt_len"],
                 "created": self.update, "seq": self.seq}
            if s.get("cls_end") and self.cls_keys.get(f"{fam}|{s['phase_end']}"):
                e["cls"] = str(s["cls_end"])       # pkb1: the end state's draw class (pkval.end_class)
            self.by_id[pid] = len(self.entries)
            self.entries.append(e)

    def _compact(self) -> None:
        """Drop learner entries that are out for good, too old, or over the caps (oldest first); rebuild indexes."""
        keep, per_st, per_cell = [], defaultdict(int), defaultdict(int)
        learners = [e for e in self.entries if self._is_learner(e)]
        learners.sort(key=lambda e: (-int(e.get("created", 0)), -int(e.get("seq", 0))))     # newest first
        kept_ids = set()
        for e in learners:
            pid = e["prefix_id"]
            if self.retired_until.get(pid, 0) >= FOREVER:
                continue
            if e.get("arch"):                      # txr1: archive entries outside the age and capacity limits
                kept_ids.add(pid)
                continue
            if self.update - int(e.get("created", 0)) > LRN_MAX_AGE:
                continue
            cell = (e["stratum"], e["problem_id"])
            if per_st[e["stratum"]] >= LRN_PER_STRATUM or per_cell[cell] >= LRN_PER_CELL:
                continue
            per_st[e["stratum"]] += 1
            per_cell[cell] += 1
            kept_ids.add(pid)
        dropped = set()
        for e in self.entries:
            if self._is_learner(e) and e["prefix_id"] not in kept_ids:
                dropped.add(e["prefix_id"])
            else:
                keep.append(e)
        if dropped:
            self.entries = keep
            for d in (self.zero_streak, self.retired_until):
                for pid in dropped:
                    d.pop(pid, None)
        self._index()
        self._arch_rebuild()

    def observe(self, groups: List[dict], sessions: List[dict]):
        """groups: one record per prefix group that returned rows ({prefix_id, stratum, value, signal});
        sessions: finished-session records (agent_loop.py extra_fields["dopt_session"])."""
        self.update += 1
        seen = set()
        for g in groups:
            a, pid = g["stratum"], g["prefix_id"]
            seen.add(pid)
            i = self.by_id.get(pid)
            learner = i is not None and self._is_learner(self.entries[i])
            key = f"{'L' if learner else 'F'}:{a}"
            self.mix_sig[key] = self.mix_sig.get(key, 0.0) + float(g["value"])
            self.mix_obs[key] = self.mix_obs.get(key, 0) + 1
            if i is None:                          # an entry evicted since it was drawn (cached replay)
                continue
            ak = self.entries[i].get("arch")
            if ak and _key_cell_of_entry(self.entries[i]) in self.arch_ucb:   # cbr1: UCB statistics per archive key
                self.arch_sig[ak] = self.arch_sig.get(ak, 0.0) + float(g["value"])
                self.arch_obs[ak] = self.arch_obs.get(ak, 0) + 1
            self.zero_streak[pid] = 0 if g["signal"] else self.zero_streak.get(pid, 0) + 1
            if self.zero_streak[pid] >= 2:
                self.retired_until[pid] = FOREVER if learner else self.update + RETIRE_UPDATES
                self.zero_streak[pid] = 0
        # In sync mode one dataloader batch is drawn per update, in prepare_step (trainer_base.py
        # prepare_step / _next_train_batch; no refill), so `pending` holds exactly this update's draws.
        for pid in self.pending:
            if pid not in seen and pid in self.by_id:
                self.retired_until[pid] = FOREVER
        self.pending = []
        self.arch_used = set()                     # txr1: archive cells are distinct within an update
        self.replay_used = set()                   # exr1: E_c records are drawn at most once per update
        self.prev_draw_src, self.draw_src = dict(self.draw_src), {"F": 0, "L": 0}
        self.prev_draw_cell, self.draw_cell = dict(self.draw_cell), {}
        self.fam_draws = {}
        self._admit(sessions)
        self._compact()

    def stats(self) -> dict:
        live = sum(1 for i in range(len(self.entries)) if self._live(i))
        n_draw = max(1, self.prev_draw_src.get("F", 0) + self.prev_draw_src.get("L", 0))
        return {"dopt_pool/entries": len(self.entries), "dopt_pool/live": live,
                "dopt_pool/learner": sum(1 for e in self.entries if self._is_learner(e)),
                "dopt_pool/retired_forever": sum(1 for v in self.retired_until.values() if v >= FOREVER),
                "dopt_pool/fixed_draw_frac": self.prev_draw_src.get("F", 0) / n_draw,
                "dopt_pool/target_strata": len(self.target_strata),
                "dopt_pool/archive_cells": float(len(self.arch)),
                **{f"dopt_pool/replay/{c}": float(len(d)) for c, d in sorted(self.replay.items())},
                **{f"dopt_pool/draws/{k}": float(v) for k, v in sorted(self.prev_draw_cell.items())}}

    # ── torchdata Stateful: saved in data.pt with the dataloader ───────────────
    def state_dict(self) -> dict:
        return {"update": self.update, "arm_sig": dict(self.legacy.get("arm_sig", {})),
                "arm_obs": dict(self.legacy.get("arm_obs", {})), "arm_picks": dict(self.legacy.get("arm_picks", {})),
                "problem_last": dict(self.problem_last),
                "zero_streak": dict(self.zero_streak), "retired_until": dict(self.retired_until),
                "pending": list(self.pending), "rng": self.rng.getstate(),
                "learner": [e for e in self.entries if self._is_learner(e)],
                "mix_version": 1, "mix_sig": dict(self.mix_sig), "mix_obs": dict(self.mix_obs),
                "mix_picks": dict(self.mix_picks), "fam_draws": dict(self.fam_draws),
                "draw_src": dict(self.draw_src), "prev_draw_src": dict(self.prev_draw_src), "seq": int(self.seq),
                "target_strata": list(self.target_strata),
                "draw_cell": dict(self.draw_cell), "prev_draw_cell": dict(self.prev_draw_cell),
                "arch_used": sorted(self.arch_used),
                "replay": self.replay, "replay_used": sorted(self.replay_used),
                "replay_problem_last": dict(self.replay_problem_last),
                "arch_sig": dict(self.arch_sig), "arch_obs": dict(self.arch_obs), "arch_picks": dict(self.arch_picks),
                "anchor_last": dict(self.anchor_last)}

    def load_state_dict(self, state: dict) -> None:
        self.entries = [e for e in self.entries if not self._is_learner(e)] + [dict(e) for e in state.get("learner", [])]
        self._index()
        self.update = int(state["update"])
        self.legacy = {"arm_sig": dict(state.get("arm_sig", {})), "arm_obs": dict(state.get("arm_obs", {})),
                       "arm_picks": dict(state.get("arm_picks", {}))}
        self.problem_last = dict(state["problem_last"])
        self.zero_streak = dict(state["zero_streak"])
        self.retired_until = dict(state["retired_until"])
        self.pending = list(state.get("pending", []))
        self.rng.setstate(state["rng"])
        if int(state.get("mix_version", 0)) >= 1:
            self.mix_sig = dict(state["mix_sig"])
            self.mix_obs = dict(state["mix_obs"])
            self.mix_picks = dict(state["mix_picks"])
            self.fam_draws = dict(state.get("fam_draws", {}))
            self.draw_src = dict(state.get("draw_src", {"F": 0, "L": 0}))
            self.prev_draw_src = dict(state.get("prev_draw_src", {"F": 0, "L": 0}))
            self.seq = int(state.get("seq", 0))
            self.target_strata = list(state["target_strata"])
            self.draw_cell = dict(state.get("draw_cell", {}))
            self.prev_draw_cell = dict(state.get("prev_draw_cell", {}))
            self._arch_rebuild()
            self.replay = {c: {st: dict(r) for st, r in d.items()} for c, d in dict(state.get("replay", {})).items()}
            self.replay_used = {tuple(x) for x in state.get("replay_used", [])}
            self.replay_problem_last = dict(state.get("replay_problem_last", {}))
            self.arch_sig = dict(state.get("arch_sig", {}))       # cbr1
            self.arch_obs = dict(state.get("arch_obs", {}))
            self.arch_picks = dict(state.get("arch_picks", {}))
            self.anchor_last = dict(state.get("anchor_last", {}))   # mfr1
            cls_of = {}
            for e in self.entries:
                if e.get("arch"):
                    cls_of[e["arch"].split("|", 1)[1]] = e["arch"]
            self.arch_used = {a if str(a).startswith(("feas|", "post|", "vs|")) else cls_of.get(a, a)
                              for a in state.get("arch_used", [])}
            if self.exr1b_aside:
                self._exr1b_aside()
            return
        self._migrate_legacy()

    def _exr1b_aside(self) -> None:
        """exr1b (coordinator 12-19 07:50): the replay records (E_c) and the live archive entries of the families in
        data.dopt_exr1b_aside (T2pub) were valued by the capped fin_t2cd; at the switch they are moved out of the pool
        state into <run>/exr1b_aside.json (kept, not deleted), so both refill under the uncapped operator. Applied when
        the loaded state is the pre-switch one: no marker yet, or the marker's update equals the state's (a rerun from
        the same checkpoint). A later checkpoint (update above the marker's) is left as it is."""
        import time
        run = os.environ.get("DOPT_B1_RUN")
        if not run:
            raise RuntimeError("dopt_exr1b_aside needs DOPT_B1_RUN (the run directory)")
        mark = os.path.join(run, "exr1b_aside.json")
        if os.path.exists(mark):
            with open(mark, encoding="utf-8") as f:
                if int(json.load(f).get("update", -1)) != int(self.update):
                    return
        fams = set(self.exr1b_aside)
        fam_of = lambda key: str(key).split("|", 1)[0]
        rep_out = {c: d for c, d in self.replay.items() if fam_of(c) in fams}
        arch_out = [e for e in self.entries if self._is_learner(e) and e.get("arch") and e.get("family_id") in fams]
        ids = {e["prefix_id"] for e in arch_out}
        pids = {e["problem_id"] for e in arch_out} | {(r.get("entry") or {}).get("problem_id") for d in rep_out.values()
                                                       for r in d.values() if isinstance(r, dict)}
        self.replay = {c: d for c, d in self.replay.items() if fam_of(c) not in fams}
        self.replay_used = {x for x in self.replay_used if fam_of(x[0] if isinstance(x, (tuple, list)) else x) not in fams}
        self.entries = [e for e in self.entries if e.get("prefix_id") not in ids]
        self._index()
        self._arch_rebuild()
        self.arch_used = {a for a in self.arch_used if a in self.arch}
        out = {"update": int(self.update), "families": sorted(fams), "time": time.time(),
               "replay": rep_out, "archive_entries": arch_out,
               "counts": {"replay_records": sum(len(d) for d in rep_out.values()), "archive_entries": len(arch_out)},
               "problems": sorted(p for p in pids if p)}
        tmp = mark + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=1, default=str)
        os.replace(tmp, mark)
        print(f"[pool] exr1b: moved aside {out['counts']} of {sorted(fams)} into {mark}", flush=True)

    def _migrate_legacy(self) -> None:
        """A checkpoint written before mix1: thin the learner entries to one per draw, stamp their age from the
        step in the log path, apply the age and capacity limits, and start the per-source arm statistics empty."""
        import re
        self.mix_sig, self.mix_obs, self.mix_picks = {}, {}, {}
        self.fam_draws, self.draw_src, self.prev_draw_src = {}, {"F": 0, "L": 0}, {"F": 0, "L": 0}
        by_uid: Dict[str, List[dict]] = defaultdict(list)
        order = 0
        for e in self.entries:
            if not self._is_learner(e):
                continue
            order += 1
            e["seq"] = order                       # saved append order
            m = re.search(r"step(\d+)", str(e.get("log", "")))
            step = int(m.group(1)) if m else 0
            e["created"] = step if step > 0 else self.update
            if self.retired_until.get(e["prefix_id"], 0) > self.update:
                e["_drop"] = True                  # out for good, or in a timed retirement at the switch
            by_uid[self._draw_uid(e.get("log", ""))].append(e)
        self.seq = order
        for uid in sorted(by_uid):
            cand = [e for e in by_uid[uid] if not e.get("_drop")]
            chosen = self.rng.choice(sorted(cand, key=lambda x: x["seq"])) if cand else None
            for e in by_uid[uid]:
                if e is not chosen:
                    e["_drop"] = True
        dropped = {e["prefix_id"] for e in self.entries if e.get("_drop")}
        self.entries = [e for e in self.entries if not e.get("_drop")]
        for d in (self.zero_streak, self.retired_until):
            for pid in dropped:
                d.pop(pid, None)
        self._index()
        self.target_strata = self._fixed_strata()
        self._compact()


def _cli():
    ap = argparse.ArgumentParser(description="Build the B1 prefix pool (CPU, trace).")
    sp = ap.add_subparsers(dest="cmd", required=True)
    b = sp.add_parser("build")
    b.add_argument("--problems", nargs="+", required=True, help="problem JSONL files (train split rows are used)")
    b.add_argument("--runs", nargs="*", default=[], help="run roots holding <method>/<pid>__s<seed>.jsonl")
    b.add_argument("--tokenizer", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--k-calls", type=int, default=2)
    b.add_argument("--max-model-len", type=int, default=None,
                   help="default: dopt.context.MAX_MODEL_LEN, the length the harness worker fits against")
    b.add_argument("--answer-cap", type=int, default=1024)
    b.add_argument("--think-budget", type=int, default=8000, help="the learner's measured thinking budget")
    b.add_argument("--k-recent", type=int, default=3, help="the learner's measured context window")
    b.add_argument("--workers", type=int, default=32)
    a = ap.parse_args()
    if a.max_model_len is None:
        from dopt.context import MAX_MODEL_LEN       # format v2 #4: one serving length (131072 since cd22e3f)
        a.max_model_len = MAX_MODEL_LEN
    print(json.dumps(build(a.problems, a.runs, a.tokenizer, a.out, a.k_calls, a.max_model_len,
                           a.answer_cap, a.think_budget, a.k_recent, a.workers), indent=1))


if __name__ == "__main__":
    _cli()
