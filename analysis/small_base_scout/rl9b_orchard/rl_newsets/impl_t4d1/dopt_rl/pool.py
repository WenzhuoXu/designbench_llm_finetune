"""B1 prefix pool (data side) and the edge-of-competence prefix sampler (design_v2.md sections 1-2).

Scope: method and data only.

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

t4d1 (12-14, PLAN_t4disc_20261214.md A4 / A7; r2 4.2): this file = impl_cap5fv's pool.py with three changes.
  quota file        dopt_quota_file names a JSON {"cell_counts": {...}, "cell_fix_lrn": {...}} written by the stage from
                    scripts/quotas_t4d1.py (the recomputed quotas); it fills dopt_cell_counts / dopt_cell_fix_lrn, which
                    must then be absent from the yaml.
  entry classes     the class of a T4 improve entry is the entry's own field `cls` ('sheets' | 'bare' | 'post': the state's
                    class, scripts/make_pool_t4d1.py and dopt_rl/t4val.py end_class), not its problem's; "T4|improve#post"
                    is a third draw key of the cell T4|improve (the pay path sees the cell, plan A4).
  admission         a learner end state of a T4 session takes `cls` from its session record (cls_end); an improve end
                    state without a class (infeasible current design without a configuration change, or diverged) is
                    not admitted. Online ends of class 'post' fill that key's learner store.

cap2 (coordinator 12-08 21:35, stage 2 of the capability stages; PLAN_capstage_20261208.md "Stage 2 (cap2)"): this file =
impl_cap1's pool.py with three keys that make the CELL (family | phase) the unit of the draw; cap1's keys must then be absent.
  dopt_cell_counts  {T1|repair: 8, T2|improve: 96, T2|repair: 2, T3|repair: 4, T4|repair: 6, T4|improve: 12}: starts
                    per cell and update (sum = train_batch_size); the update's cell order interleaves the counts
                    (_schedule); a cell not listed is never drawn and takes no learner state.
  dopt_cell_fix_lrn {cell: [fixed, learner]}: the cell's slot cycle (cap2: half / half); a source with no eligible
                    entry hands the slot to the other source of the SAME cell; reserved fixed starts are capped by the
                    cell's fixed slots. Only when the cell has no eligible entry in either source, also among timed
                    retirements, does a draw leave the cell (cap1's any-family path; counted in dopt_pool/cross_cell).
  dopt_cell_min_remaining {cell: calls}: an entry is eligible only with remaining >= this (T2|improve 5; cells not
                    listed: dopt_k_calls = 2). Applied in every draw path (_usable), in the 20-entry minimum of
                    dopt_fix_min_entries (fix_count counts eligible fixed entries), and to the DESTINATION cell at learner
                    admission (_admit: family | phase_end of the end state, remaining = B - end_calls). _admit draws one end
                    state uniformly among a draw's ELIGIBLE sibling ends (cap1 drew first, then filtered).
  cap1's call bins, problem rotation, UCB, reserved fixed starts, retirement and learner caps are unchanged.
  dopt_pool/draws_src/<cell>|F and |L (per update, in stats) record the fixed / learner split per cell.

cap4 (coordinator 12-09, PLAN_cap4_20261209.md amendment 1): reserved fixed starts are taken round robin over the target
  strata of the key's cell (c0, c1, c2, c3, c0, ...) and cut at the key's fixed slots; cap3 took them stratum by stratum
  (c0, c0, c1, c1, ...). Nothing else changes.

cap3 (coordinator 12-09 08:20, stage 3; PLAN_capstage_20261208.md "Stage 3 (cap3) as fixed 12-09 08:15" items (1), (6)): this
file = impl_cap2's pool.py with three additions; with none of the new keys set the draw is cap2's.
  draw keys         a key of dopt_cell_counts / dopt_cell_fix_lrn may carry a class after '#': "T4|improve#sheets" and
                    "T4|improve#bare" draw T4 improve entries of problems whose design0 carries spreader sheets (20) or none
                    (bare boards, after feasibility). The class is the problem's (design0 in the log header). The cell of a
                    key is the part before '#'; eligibility, the remaining-calls rule, the 20-entry minimum, admission and
                    the cell statistics use the cell. A key's draw keeps its class in every path (F / L, then the same
                    class with timed retirements); an unfilled quota then falls to the other class of the same cell, then
                    to cap2's any-cell path.
  T3|anchor         the reverted-anchor cell, drawn from the bank file dopt_anchor_bank (cap3_prep/build_anchor_bank.py), not
                    from pool.jsonl. Each bank entry is a fresh episode (upto 0, calls 0, remaining 40) of a T3 train problem
                    with phase "anchor" and stratum T3|anchor|b0 / b1 / b2 (partial resets by rho band .10-.25 / .25-.50 /
                    .50-1.0) or T3|anchor|nat (literal native design0, feasible and heavier than the anchor). The band follows
                    the pool's update counter: band = (update - dopt_anchor_start) // dopt_anchor_band_len, clipped to
                    [0, 2] (update = 44 at cap2's step-44 resume, so steps 45-52 draw b0, 53-60 b1, 61-68 b2). In the last
                    band the cell's last dopt_anchor_native_slots slots of the update (8 of 40) draw nat, the others b2; an
                    empty nat falls to b2. An empty band falls to the nearest filled band (lower first on a tie), then to
                    T4 improve. Within a band: the problem with the fewest draws in that band first (problems rotate before
                    a start is reused), then its start with the fewest draws; ties uniform. Bank entries are kept apart from
                    the pool's entries: no UCB, no retirement, no admission; their counts are in the sampler state.
  admission         a session that started from a bank entry (from_prefix) is never admitted, so learner ends of T3|anchor
                    episodes enter no stratum; only native-rooted learner episodes enter native strata.
  phase "anchor"    allowed in the cell names (asserts below).
  stats             dopt_pool/draws_key/<key>, dopt_pool/anchor_band, dopt_pool/anchor_draws/<stratum>.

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
    _W.update(problems=problems, train=train, tok=tok, out_dir=out_dir, k=k_calls, max_len=max_model_len,
              cap=answer_cap, think_budget=think_budget, k_recent=k_recent,
              n_close=len(tok.encode(CLOSE_TEXT, add_special_tokens=False)),
              s_P={pid: objective_scale(problems[pid], units.get(family_of(problems[pid]["family"])))
                   for pid in train},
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
    out = []
    for t in range(t_from, t_to + 1):
        ep, mism = Episode.from_log(records, make_env(p["family"]), upto=t, resolve=False)
        if mism or ep.done or ep.remaining < _W["k"]:
            continue
        # the agent loop's rule (agent_loop.fits = dopt/llm.py LLMActor.reply), with k fitted against
        # think budget + answer cap + close ids (format v2 #4)
        msgs, k_used, n = fit_messages(ep, count, _W["max_len"], ep.think_budget, _W["cap"] + _W["n_close"])
        if n is None or n + ep.think_budget + _W["n_close"] + _W["cap"] > _W["max_len"]:
            continue
        phase = "improve" if ep.incumbent() is not None else "repair"
        pid = hashlib.sha256(f"{h['episode_id']}|{t}".encode()).hexdigest()[:16]
        out.append({"prefix_id": pid, "source": source, "family": p["family"], "family_id": fam,
                    "problem_id": p["problem_id"], "group_id": p.get("group_id"), "log": rel,
                    "upto": t, "calls": ep.calls, "remaining": ep.remaining, "phase": phase,
                    "stratum": stratum_of(fam, phase, ep.calls), "s_P": _W["s_P"][p["problem_id"]],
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
        ep_level = [e for e in rep["errors"] if e["t"] is None and not str(e["what"]).startswith("ledger")
                    and not str(e["what"]).startswith("score")
                    and not (unfinished and "footer" in str(e["what"]).lower())]
        if ep_level:
            stats["episode_level_mismatch"] += 1
            continue
        n_dec = sum(1 for r in recs if r["type"] == "decision")
        ts = [e["t"] for e in rep["errors"] if e["t"] is not None]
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


def _schedule(counts: Dict[str, int]) -> List[str]:
    """cap1: one update's family order; family f's k-th start sits at (k + 0.5) / n_f of the update.
    cap2: the same for cells (keys in sorted order)."""
    keys = []
    for fi, f in enumerate(sorted(counts)):
        n = int(counts.get(f, 0))
        keys += [((k + 0.5) / n, fi, f) for k in range(n)]
    return [f for _, _, f in sorted(keys)]


def _cell(e: dict) -> str:
    return f"{e['family_id']}|{e['phase']}"


PHASES = ("repair", "improve", "anchor")      # cap3: "anchor" = the reverted-anchor cell's starts
ANCHOR = "T3|anchor"


def _key_cell(key: str) -> str:
    """cap3: the cell of a draw key ("T4|improve#bare" -> "T4|improve")."""
    return str(key).partition("#")[0]


def _key_cls(key: str) -> Optional[str]:
    return str(key).partition("#")[2] or None


def _sheets0_of_log(path: str) -> Optional[int]:
    """cap3: spreader sheets in the problem's design0 (header of an episode log); None if it cannot be read."""
    try:
        with open(path, encoding="utf-8") as f:
            h = json.loads(f.readline())
        d0 = (h.get("problem") or {}).get("design0") or {}
        sp = d0.get("spreader") or {}           # {region: [material, thickness] | None}
        return sum(1 for s in (sp.values() if isinstance(sp, dict) else sp) if s)
    except (OSError, ValueError, AttributeError):
        return None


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
        # cap1: per-family counts, phase filter and fixed / learner cycle (module docstring); absent = run2's draw
        fc = _cfg_get(cfg, "dopt_fam_counts", None)
        self.fam_counts = {str(k): int(v) for k, v in dict(fc).items()} if fc else None
        fp = _cfg_get(cfg, "dopt_fam_phase", None)
        self.fam_phase = {str(k): str(v) for k, v in dict(fp).items()} if fp else {}
        self.fix_min = int(_cfg_get(cfg, "dopt_fix_min_entries", 0) or 0)
        # cap4v (stage 64, roundtable 20261209-152850-77db P3 (C), from impl_r3h): reserved fixed starts per target stratum
        self.fix_per_stratum = int(_cfg_get(cfg, "dopt_fix_per_stratum", FIX_PER_STRATUM))
        fl = _cfg_get(cfg, "dopt_fam_fix_lrn", None)
        self.fam_fix_lrn = {str(k): (int(v[0]), int(v[1])) for k, v in dict(fl).items()} if fl else {}
        for f in list(self.fam_counts or {}) + list(self.fam_phase) + list(self.fam_fix_lrn):
            assert f in FAMILIES, f"cap1 keys name unknown family {f}"
        assert all(p in PHASES for p in self.fam_phase.values()), self.fam_phase
        assert all(a >= 0 and b >= 0 and a + b > 0 for a, b in self.fam_fix_lrn.values()), self.fam_fix_lrn
        if self.fam_counts:
            tb = int(_cfg_get(cfg, "train_batch_size", 0))
            assert tb in (0, sum(self.fam_counts.values())), \
                f"dopt_fam_counts sum {sum(self.fam_counts.values())} != train_batch_size {tb}"
        self.sched = _schedule(self.fam_counts) if self.fam_counts else None
        # cap2: the cell is the unit of the draw (module docstring)
        cc = _cfg_get(cfg, "dopt_cell_counts", None)
        cf = _cfg_get(cfg, "dopt_cell_fix_lrn", None)
        qf = str(_cfg_get(cfg, "dopt_quota_file", "") or "")
        if qf:                                     # t4d1: the stage's recomputed quotas (scripts/quotas_t4d1.py)
            assert not cc and not cf, "dopt_quota_file replaces dopt_cell_counts / dopt_cell_fix_lrn"
            with open(qf, encoding="utf-8") as f:
                q = json.load(f)
            cc, cf = q["cell_counts"], q["cell_fix_lrn"]
        self.cell_counts = {str(k): int(v) for k, v in dict(cc).items()} if cc else None
        self.cell_fix_lrn = {str(k): (int(v[0]), int(v[1])) for k, v in dict(cf).items()} if cf else {}
        cm = _cfg_get(cfg, "dopt_cell_min_remaining", None)
        self.cell_min_rem = {str(k): int(v) for k, v in dict(cm).items()} if cm else {}
        self.cross_cell = 0
        # cap3: the cells behind the draw keys (a key may carry a class after '#')
        self.cells = frozenset(_key_cell(k) for k in (self.cell_counts or {}))
        self.cls_keys: Dict[str, List[str]] = defaultdict(list)
        for k in sorted(self.cell_counts or {}):
            if _key_cls(k):
                self.cls_keys[_key_cell(k)].append(k)
        self._cls: Optional[str] = None           # class filter of the draw in progress (cap3)
        self.sheets0: Dict[str, Optional[int]] = {}
        if self.cell_counts:
            assert not (self.fam_counts or self.fam_phase or self.fam_fix_lrn), "cap2 cell keys replace cap1's family keys"
            for c in list(self.cell_counts) + list(self.cell_fix_lrn) + list(self.cell_min_rem):
                f, _, p = _key_cell(c).partition("|")
                assert f in FAMILIES and p in PHASES, f"unknown cell {c}"
            for k in self.cell_counts:
                assert _key_cls(k) in (None, "sheets", "bare", "post") and (_key_cls(k) is None or _key_cell(k) == "T4|improve"), \
                    f"only T4|improve takes a class (sheets / bare / post), got {k}"
            for c in self.cell_min_rem:
                assert "#" not in c, f"dopt_cell_min_remaining is per cell, got {c}"
            assert set(self.cell_fix_lrn) <= set(self.cell_counts), self.cell_fix_lrn
            assert all(a >= 0 and b >= 0 and a + b > 0 for a, b in self.cell_fix_lrn.values()), self.cell_fix_lrn
            tb = int(_cfg_get(cfg, "train_batch_size", 0))
            assert tb in (0, sum(self.cell_counts.values())), \
                f"dopt_cell_counts sum {sum(self.cell_counts.values())} != train_batch_size {tb}"
            self.sched = _schedule(self.cell_counts)
            if self.cls_keys:                      # cap3: class of every T4 problem from its fixed entries' log header
                for e in self.entries:
                    if e["family_id"] == "T4" and self.sheets0.get(e["problem_id"]) is None:
                        self.sheets0[e["problem_id"]] = _sheets0_of_log(e["log"])
        # cap3: the reverted-anchor bank (cell T3|anchor), kept apart from self.entries (module docstring)
        self.anchor_entries: List[dict] = []
        self.anchor_by_band: Dict[str, List[int]] = {}
        self.anchor_ids = frozenset()
        self.anchor_start = int(_cfg_get(cfg, "dopt_anchor_start", 44))
        self.anchor_band_len = int(_cfg_get(cfg, "dopt_anchor_band_len", 8))
        self.anchor_native = int(_cfg_get(cfg, "dopt_anchor_native_slots", 8))
        self.anchor_draws: Dict[str, int] = {}       # draws per bank prefix id (sampler state)
        self.anchor_pdraws: Dict[str, int] = {}      # draws per "<stratum>|<problem_id>" (sampler state)
        self.draw_key: Dict[str, int] = {}
        self.prev_draw_key: Dict[str, int] = {}
        self.draw_anchor: Dict[str, int] = {}
        self.prev_draw_anchor: Dict[str, int] = {}
        bank = str(_cfg_get(cfg, "dopt_anchor_bank", "") or "")
        if ANCHOR in self.cells:
            assert bank and os.path.exists(bank), f"cap3: {ANCHOR} is drawn but dopt_anchor_bank {bank!r} does not exist"
            root = os.path.dirname(os.path.abspath(bank))
            with open(bank, encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    e = json.loads(line)
                    if not os.path.isabs(e["log"]):
                        e["log"] = os.path.join(root, e["log"])
                    assert e["family_id"] == "T3" and e["phase"] == "anchor" and e["stratum"].startswith(ANCHOR + "|"), e
                    self.anchor_entries.append(e)
            for k, e in enumerate(self.anchor_entries):
                self.anchor_by_band.setdefault(e["stratum"].rsplit("|", 1)[1], []).append(k)
            self.anchor_ids = frozenset(e["prefix_id"] for e in self.anchor_entries)
            assert len(self.anchor_ids) == len(self.anchor_entries), "duplicate prefix ids in the anchor bank"
        self.draw_cell_src: Dict[str, int] = {}
        self.prev_draw_cell_src: Dict[str, int] = {}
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
        # P7 fallback: the pair run starts from the sampler state after GPG update 1 (written by the
        # trainer at the trigger); veRL's own data.pt restore overrides it on a pair-run resume.
        init_state = str(_cfg_get(cfg, "dopt_init_state", "") or "")
        if init_state and os.path.exists(init_state):
            self.load_state_dict(torch.load(init_state, weights_only=False))

    def _need(self, cell: str) -> int:
        """cap2: remaining calls an entry of `cell` needs (dopt_cell_min_remaining, else dopt_k_calls)."""
        return int(self.cell_min_rem.get(cell, self.k_calls))

    def _eligible(self, e: dict) -> bool:
        """cap2: the entry's cell is drawn and it holds the cell's remaining calls; always true without cell keys.
        cap3: the cell is that of a draw key (self.cells)."""
        if not getattr(self, "cell_counts", None):
            return True
        c = _cell(e)
        return c in self.cells and int(e.get("remaining", 0)) >= self._need(c)

    def _cls_of(self, e: dict) -> Optional[str]:
        """cap3: class of a T4 entry by its problem's design0 ("sheets" if it carries spreader sheets, else "bare")."""
        if e.get("cls") is not None:               # t4d1: the entry's own class (state-level)
            return str(e["cls"])
        pid = e["problem_id"]
        if pid not in self.sheets0:
            self.sheets0[pid] = _sheets0_of_log(e["log"])
        n = self.sheets0[pid]
        return None if n is None else ("sheets" if n > 0 else "bare")

    def _index(self):
        self.fix_count: Dict[str, int] = defaultdict(int)       # cap1: fixed entries per stratum; cap2: eligible ones
        for e in self.entries:
            if not self._is_learner(e) and self._eligible(e):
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
        if not self._eligible(e):                  # cap2: remaining-calls rule of the entry's cell, every draw path
            return False
        if self._cls is not None and self._cls_of(e) != self._cls:   # cap3: the draw key's class, every draw path
            return False
        until = self.retired_until.get(e["prefix_id"], 0)
        return until < FOREVER if allow_timed else until <= self.update

    def _arm_ok(self, arm: str, src: str = "L") -> bool:
        """cap1: a family listed in dopt_fam_phase is drawn only from strata of that phase; a fixed stratum with
        fewer than dopt_fix_min_entries fixed entries is not drawn from its fixed entries.
        cap2: only strata of the drawn cells; the 20-entry minimum counts eligible fixed entries (_index)."""
        if src == "F" and self.fix_min and self.fix_count.get(arm, 0) < self.fix_min:
            return False
        parts = arm.split("|")
        if self.cell_counts:
            return len(parts) > 1 and f"{parts[0]}|{parts[1]}" in self.cells     # cap3: cells of the draw keys
        want = self.fam_phase.get(parts[0])
        return want is None or (len(parts) > 1 and parts[1] == want)

    def _cycle(self, fam: str):
        if self.cell_counts:                       # cap2: fam is a cell
            return self.cell_fix_lrn.get(fam, (FIX_SLOTS, LRN_SLOTS))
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
        fam = _key_cell(key) if self.cell_counts else key     # cap3: strata by the key's cell, slots by the key
        targets = [s for s in self.target_strata if s.startswith(fam + "|") and self._arm_ok(s, "F")]
        # cap4 (PLAN_cap4_20261209.md amendment 1): round robin over the target strata (c0, c1, c2, c3, c0, c1, ...), cut at the
        # key's fixed slots, so a cell with fewer fixed slots than 2 x strata still reserves a start in every stratum it can
        # (cap3's stratum-by-stratum list c0, c0, c1, c1, ... gave a 6-slot cell no c3 start)
        reserve = [s for _ in range(self.fix_per_stratum) for s in targets][:self._cycle(key)[0]]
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
        fam = _key_cell(key) if self.cell_counts else key     # cap3: strata by the key's cell
        arms = self._arms(fam, "L")
        if not arms:
            return None
        bins = sorted({a.rsplit("|", 1)[1] for a in arms})     # occupied call bins: one reserved start each
        if slot < len(bins):
            arm = self._ucb_arm(fam, "L", [a for a in arms if a.endswith("|" + bins[slot])])
        else:
            arm = self._ucb_arm(fam, "L")
        return None if arm is None else self._pick(arm, "L")

    # ── cap3: the reverted-anchor cell (module docstring) ───────────────────────
    def anchor_band(self) -> int:
        return min(max((int(self.update) - self.anchor_start) // max(1, self.anchor_band_len), 0), 2)

    def _draw_anchor(self, slot: int) -> Optional[int]:
        """Index into anchor_entries for the cell's slot-th start of this update, or None when the bank is empty."""
        band = self.anchor_band()
        want = f"b{band}"
        if band == 2 and slot >= int(self.cell_counts.get(ANCHOR, 0)) - self.anchor_native and self.anchor_by_band.get("nat"):
            want = "nat"                           # the last native slots of the final band; empty nat -> b2
        if not self.anchor_by_band.get(want):      # empty band: nearest filled band, lower first on a tie
            want = next((f"b{b}" for b in sorted(range(3), key=lambda b: (abs(b - band), b))
                         if self.anchor_by_band.get(f"b{b}")), None)
            if want is None:
                return None
        st = f"{ANCHOR}|{want}"
        by_p: Dict[str, List[int]] = defaultdict(list)
        for k in self.anchor_by_band[want]:
            by_p[self.anchor_entries[k]["problem_id"]].append(k)
        pmin = min(self.anchor_pdraws.get(f"{st}|{p}", 0) for p in by_p)      # problems rotate before a start is reused
        p = self.rng.choice(sorted(q for q in by_p if self.anchor_pdraws.get(f"{st}|{q}", 0) == pmin))
        kmin = min(self.anchor_draws.get(self.anchor_entries[k]["prefix_id"], 0) for k in by_p[p])
        return self.rng.choice(sorted(k for k in by_p[p] if self.anchor_draws.get(self.anchor_entries[k]["prefix_id"], 0) == kmin))

    def _anchor_item(self, key: str, k: int) -> dict:
        e = self.anchor_entries[k]
        pid, st = e["prefix_id"], e["stratum"]
        self.anchor_draws[pid] = self.anchor_draws.get(pid, 0) + 1
        self.anchor_pdraws[f"{st}|{e['problem_id']}"] = self.anchor_pdraws.get(f"{st}|{e['problem_id']}", 0) + 1
        self.draw_src["F"] = self.draw_src.get("F", 0) + 1
        self.draw_cell[ANCHOR] = self.draw_cell.get(ANCHOR, 0) + 1
        self.draw_cell_src[f"{ANCHOR}|F"] = self.draw_cell_src.get(f"{ANCHOR}|F", 0) + 1
        self.draw_key[key] = self.draw_key.get(key, 0) + 1
        self.draw_anchor[st] = self.draw_anchor.get(st, 0) + 1
        return {   # the fields of RLHFDataset.__getitem__ (verl/utils/dataset/rl_dataset.py:386-412)
            "raw_prompt": [{"role": "user", "content": f"dopt prefix {pid}"}],   # placeholder
            "dummy_tensor": torch.tensor([0], dtype=torch.uint8),
            "index": 1000000 + int(k),
            "data_source": e["family"],
            "agent_name": "dopt_b1",
            "extra_info": dict(e),
            "tools_kwargs": {},
            "interaction_kwargs": {},
        }

    def __getitem__(self, item):
        if self.sched is not None:                 # cap1: per-family counts; cap2: cells; cap3: draw keys
            fam = self.sched[int(item) % len(self.sched)]
        else:
            fam = FAMILIES[int(item) % len(FAMILIES)]
        n_key = self.fam_draws.get(fam, 0)
        self.fam_draws[fam] = n_key + 1
        if self.cell_counts and _key_cell(fam) == ANCHOR:
            k = self._draw_anchor(n_key % max(1, int(self.cell_counts[fam])))
            if k is not None:
                return self._anchor_item(fam, k)
            self.draw_key[f"{fam}->T4|improve"] = self.draw_key.get(f"{fam}->T4|improve", 0) + 1
            fam = "T4|improve"                     # empty bank: the slot goes to T4 improve (either class)
        req_key = fam
        cls = _key_cls(fam) if self.cell_counts else None
        fix, lrn = self._cycle(fam)
        slot = n_key % (fix + lrn)
        key, fam = fam, (_key_cell(fam) if self.cell_counts else fam)   # cap3: slots by the key, strata by the cell
        order = ("F", "L") if slot < fix else ("L", "F")   # a source with no entry hands its slot over
        i = src = None
        classes = [cls] + [_key_cls(k2) for k2 in self.cls_keys.get(fam, []) if _key_cls(k2) != cls] if cls else [None]
        for ci, c_ in enumerate(classes):          # cap3: the key's class first, then the other class of the cell
            self._cls = c_
            try:
                for src in order:
                    sub = slot if src == "F" else max(0, slot - fix)
                    i = self._draw_fixed(key, sub) if src == "F" else self._draw_learner(key, sub)
                    if i is not None:
                        break
                if i is None and self.cell_counts:  # cap2: same cell, timed retirements allowed, before leaving the cell
                    for src in order:
                        arms = sorted(self._arms(fam, src, allow_timed=True),
                                      key=lambda a: (self.mix_picks.get(f"{src}:{a}", 0), a))
                        for arm in arms:
                            i = self._pick(arm, src, allow_timed=True)
                            if i is not None:
                                break
                        if i is not None:
                            break
            finally:
                self._cls = None
            if i is not None:
                if ci > 0:
                    self.draw_key[f"{req_key}->{c_}"] = self.draw_key.get(f"{req_key}->{c_}", 0) + 1
                break
        if i is None and self.cell_counts:
            self.cross_cell += 1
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
        self.draw_cell_src[f"{cell}|{src}"] = self.draw_cell_src.get(f"{cell}|{src}", 0) + 1
        self.draw_key[req_key] = self.draw_key.get(req_key, 0) + 1          # cap3: per draw key
        if self.cell_counts and e.get("family_id") == "T4" and e.get("phase") == "improve":
            ck = f"T4|improve#{self._cls_of(e)}|{src}"
            self.draw_key[ck] = self.draw_key.get(ck, 0) + 1                 # cap3: realised class and source
        self.pending.append(e["prefix_id"])
        return {   # the fields of RLHFDataset.__getitem__ (verl/utils/dataset/rl_dataset.py:386-412)
            "raw_prompt": [{"role": "user", "content": f"dopt prefix {e['prefix_id']}"}],   # placeholder
            "dummy_tensor": torch.tensor([0], dtype=torch.uint8),
            "index": int(self.by_id[e["prefix_id"]]),
            "data_source": e["family"],
            "agent_name": "dopt_b1",
            "extra_info": dict(e),
            "tools_kwargs": {},
            "interaction_kwargs": {},
        }

    # ── feedback from DoptTrainerSync ──────────────────────────────────────────
    @staticmethod
    def _draw_uid(log: str) -> str:
        """Draw identity of a session: the uid in its log basename (<uid>__s<sess>.jsonl)."""
        return os.path.basename(str(log)).split("__s")[0]

    def _admit(self, sessions: List[dict]) -> None:
        by_uid: Dict[str, List[dict]] = defaultdict(list)
        for s in sessions:
            if not s.get("log") or s.get("done") or not s.get("end_fit"):
                continue
            if s.get("from_prefix") in self.anchor_ids:
                continue                           # cap3: learner ends of T3|anchor episodes enter no stratum
            if self.cell_counts:
                # cap2: eligibility of the DESTINATION cell (family | phase_end): drawn, and its remaining calls
                dest = f"{s['family_id']}|{s['phase_end']}"
                if dest not in self.cells or s["B"] - s["end_calls"] < self._need(dest):
                    continue
            elif s["B"] - s["end_calls"] < self.k_calls:
                continue
            if self.cls_keys.get(f"{s['family_id']}|{s['phase_end']}") and not s.get("cls_end"):
                continue                           # t4d1: an end state outside the cell's draw classes
            by_uid[self._draw_uid(s["log"])].append(s)
        for uid in sorted(by_uid):
            # one end state per draw, uniform over the draw's eligible sibling ends (cap2: filtered before the choice)
            s = self.rng.choice(sorted(by_uid[uid], key=lambda x: str(x["log"])))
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
                 "s_P": s["s_P"], "k_used": s["end_fit"]["k_used"], "prompt_len": s["end_fit"]["prompt_len"],
                 "created": self.update, "seq": self.seq}
            if s.get("cls_end") and self.cls_keys.get(f"{fam}|{s['phase_end']}"):
                e["cls"] = str(s["cls_end"])       # t4d1: the end state's draw class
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
        self.prev_draw_src, self.draw_src = dict(self.draw_src), {"F": 0, "L": 0}
        self.prev_draw_cell, self.draw_cell = dict(self.draw_cell), {}
        self.prev_draw_cell_src, self.draw_cell_src = dict(self.draw_cell_src), {}
        self.prev_cross_cell, self.cross_cell = self.cross_cell, 0
        self.prev_draw_key, self.draw_key = dict(self.draw_key), {}             # cap3
        self.prev_draw_anchor, self.draw_anchor = dict(self.draw_anchor), {}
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
                "dopt_pool/cross_cell": float(getattr(self, "prev_cross_cell", 0)),
                **{f"dopt_pool/draws/{k}": float(v) for k, v in sorted(self.prev_draw_cell.items())},
                **{f"dopt_pool/draws_src/{k}": float(v) for k, v in sorted(self.prev_draw_cell_src.items())},
                **{f"dopt_pool/draws_key/{k}": float(v) for k, v in sorted(self.prev_draw_key.items())},
                **{f"dopt_pool/anchor_draws/{k}": float(v) for k, v in sorted(self.prev_draw_anchor.items())},
                **({"dopt_pool/anchor_band": float(self.anchor_band()),
                    "dopt_pool/anchor_bank": float(len(self.anchor_entries))} if self.anchor_entries else {})}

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
                "draw_cell_src": dict(self.draw_cell_src), "prev_draw_cell_src": dict(self.prev_draw_cell_src),
                "anchor_draws": dict(self.anchor_draws), "anchor_pdraws": dict(self.anchor_pdraws),   # cap3
                "draw_key": dict(self.draw_key), "prev_draw_key": dict(self.prev_draw_key),
                "draw_anchor": dict(self.draw_anchor), "prev_draw_anchor": dict(self.prev_draw_anchor)}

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
            self.draw_cell_src = dict(state.get("draw_cell_src", {}))          # cap2 (absent in cap1's state)
            self.prev_draw_cell_src = dict(state.get("prev_draw_cell_src", {}))
            self.anchor_draws = dict(state.get("anchor_draws", {}))           # cap3 (absent in cap2's state)
            self.anchor_pdraws = dict(state.get("anchor_pdraws", {}))
            self.draw_key = dict(state.get("draw_key", {}))
            self.prev_draw_key = dict(state.get("prev_draw_key", {}))
            self.draw_anchor = dict(state.get("draw_anchor", {}))
            self.prev_draw_anchor = dict(state.get("prev_draw_anchor", {}))
            return
        self._migrate_legacy()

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
