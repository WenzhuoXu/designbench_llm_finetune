"""Cold-start SFT rows from teacher episodes (coldstart_format_v1 §4-9).

Row (one per kept, eligible teacher decision), for the `supervise: token_ids`
path of llm_finetune/rl_dataxp/sft_rows.py (branch claude/con1-2m-rows-e5f775):
  problem_id, family, split ('train'), group_id, source_group, episode_id, j,
  phase ('repair' before any feasible design is held, else 'improve'),
  teacher_model, provider, chat_template_kwargs {preserve_thinking: false},
  messages: the stored request messages_j + [{role: assistant,
            reasoning_content: teacher reasoning (trimmed, verbatim),
            content: rationale verbatim + canonical ACTION + PARENT lines}],
  supervise 'token_ids', prompt_ids (shared render of the stored messages),
  completion_ids = encode(reasoning.strip()+'\\n</think>\\n\\n'+content.strip()+'<|im_end|>'),
  mask all 1.0, domain (= family).
The prefix is the stored request, never rebuilt. Only natural closes: a draw
that did not fit the budget is never a target (it was not accepted).

Selection, on solver quantities only (witnesses are never read):
  (a) an episode that reaches feasibility, or improves the best feasible
      objective in physical units over the call-0 incumbent: every eligible
      decision is kept (valid setbacks and non-convergence included);
  (b) otherwise: the eligible decisions that improved the progress quantity
      (spec_v1 §10): before feasibility the best raw worst constraint margin
      held so far, after it the incumbent objective.
Episodes are replay-verified and truncated at the first mismatched decision.
Only split == 'train' problems give rows.
Balance (format v2 #9, coordinator 12-03): all eligible rows up to a stated
per-family quota (750), repair rows first, then improve rows in the strata order
(start kind, group, decision index); never downsampled to the smallest family;
short_by reports a family's gap. Render kwargs {"preserve_thinking": False}
only (template-default effort), the same as the base arm and the measurement.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from typing import Callable, Dict, Iterable, List, Optional

from .context import TEMPLATE_KWARGS, render_ids
from .families import family_of
from .replay import read_log, verify


def _worst(res: dict) -> float:
    return min((c["margin"] for c in res["constraints"]), default=0.0)


def _better(a: float, b: Optional[float], direction: str) -> bool:
    return b is None or (a < b if direction == "min" else a > b)


def episode_rows(records: List[dict], tok, env_factory: Callable, problems: Optional[Dict[str, dict]] = None,
                 replay: bool = True) -> dict:
    h = records[0]
    p = h["problem"]
    out = {"episode_id": h["episode_id"], "rows": [], "skipped": None, "truncated_at": None, "first_mismatch": None}
    if p.get("split") != "train":
        out["skipped"] = f"split {p.get('split')!r} (rows come from split 'train' only)"
        return out
    decs = [r for r in records if r["type"] == "decision"]
    if replay:
        rep = verify(records, env_factory, problems)
        ep_level = [e for e in rep["errors"] if e["t"] is None and not str(e["what"]).startswith("ledger")
                    and not str(e["what"]).startswith("score")]
        if ep_level:
            out["skipped"] = "episode-level replay mismatch: " + ep_level[0]["what"]
            out["first_mismatch"] = ep_level[0]
            return out
        ts = [e["t"] for e in rep["errors"] if e["t"] is not None]
        if ts:
            out["truncated_at"] = min(ts)
            out["first_mismatch"] = next(e for e in rep["errors"] if e["t"] == min(ts))   # field, logged, replay
            decs = [r for r in decs if r["t"] < out["truncated_at"]]
    d = p["objective"]["direction"]
    # call-0 state from the supplied designs
    inc0 = None
    best_margin = None
    for r in records:
        if r["type"] == "supplied":
            res = r["node"]["result"]
            best_margin = max(best_margin, _worst(res)) if best_margin is not None else _worst(res)
            if res["feasible"] and res["objective"] is not None and _better(res["objective"], inc0, d):
                inc0 = res["objective"]
    # walk: progress flags and the episode-level keep rule
    inc, held_feasible = inc0, inc0 is not None
    progress, phase = {}, {}
    for r in decs:
        phase[r["t"]] = "improve" if held_feasible else "repair"
        node = r.get("node")
        if node is None:
            progress[r["t"]] = False
            continue
        res = node["result"]
        if not held_feasible:
            w = _worst(res)
            progress[r["t"]] = best_margin is None or w > best_margin
            best_margin = w if best_margin is None else max(best_margin, w)
        else:
            progress[r["t"]] = bool(res["feasible"] and res["objective"] is not None
                                    and _better(res["objective"], inc, d))
        if res["feasible"] and res["objective"] is not None and _better(res["objective"], inc, d):
            inc = res["objective"]
            held_feasible = True
    keep_all = (inc0 is None and inc is not None) or (inc0 is not None and inc is not None and _better(inc, inc0, d))
    for r in decs:
        if not r.get("eligible") or r.get("reply") is None:
            continue
        if not (keep_all or progress.get(r["t"])):
            continue
        draw = r["reply"]["draws"][r["executed_draw"]]
        reasoning = (draw.get("reasoning") or "").strip()
        content = (r["shown"] or "").strip()
        msgs = r["context"]["messages"]
        comp = tok.encode(reasoning + "\n</think>\n\n" + content + "<|im_end|>", add_special_tokens=False)
        out["rows"].append({
            "problem_id": p["problem_id"], "family": p["family"], "family_id": family_of(p["family"]),
            "split": p["split"], "start": p.get("start"),
            "group_id": p.get("group_id"), "source_group": p.get("source_group") or (p.get("source") or {}).get("name"),
            "episode_id": h["episode_id"], "seed": h.get("seed"), "j": r["t"], "call": r["outcome"]["call"],
            "phase": phase[r["t"]], "kept_by": "episode" if keep_all else "progress",
            "teacher_model": draw.get("model"), "provider": draw.get("provider"),
            "chat_template_kwargs": dict(TEMPLATE_KWARGS),
            "messages": msgs + [{"role": "assistant", "reasoning_content": reasoning, "content": content}],
            "supervise": "token_ids", "prompt_ids": render_ids(tok, msgs), "completion_ids": comp,
            "mask": [1.0] * len(comp), "domain": family_of(p["family"]),
        })
    return out


def _h(*xs) -> str:
    return hashlib.sha256("|".join(str(x) for x in xs).encode()).hexdigest()


def _round_robin(streams: List[List[dict]]) -> List[dict]:
    out, i = [], 0
    streams = [list(s) for s in streams if s]
    while streams:
        nxt = []
        for s in streams:
            out.append(s.pop(0))
            if s:
                nxt.append(s)
        streams = nxt
        i += 1
    return out


def _group_order(rs: List[dict], j_bin: int) -> List[dict]:
    """Round-robin over groups (group_id, else problem_id); within a group,
    round-robin over decision-index bins of width j_bin, so late decisions (long
    prompts) are drawn as often as early ones; within a bin, a fixed hash order
    over (episode, j). Deterministic."""
    by_g = defaultdict(lambda: defaultdict(list))
    for r in rs:
        by_g[r.get("group_id") or r["problem_id"]][r["j"] // j_bin].append(r)
    streams = []
    for g in sorted(by_g, key=lambda g: _h(g)):
        bins = by_g[g]
        streams.append(_round_robin([sorted(bins[b], key=lambda r: _h(r["episode_id"], r["j"]))
                                     for b in sorted(bins)]))
    return _round_robin(streams)


def _phase_order(rs: List[dict], j_bin: int) -> List[dict]:
    """First episodes (seed 0) before top-up episodes, each in group/j order."""
    first = [r for r in rs if not (r.get("seed") or 0)]
    later = [r for r in rs if (r.get("seed") or 0)]
    return _group_order(first, j_bin) + _group_order(later, j_bin)


def balance_strata(rows: List[dict], quota: Optional[int], j_bin: int = 5,
                   cap_per_source_group: Optional[int] = None, improve_floor: int = 150) -> dict:
    """Up to `quota` rows per family (family_of id; None = all), never
    downsampled to the smallest family (format v2 #9, D). Repair rows (decisions
    before any feasible design is held) come first but are capped at
    quota - improve_floor when improve rows exist; then improve rows; repair rows
    left over fill any remaining room. Each part: first episodes before top-up
    episodes, round-robin over groups, then over decision-index bins. An optional
    cap per source group applies throughout. short_by reports a family's gap."""
    fam = defaultdict(list)
    for r in rows:
        fam[r.get("family_id") or family_of(r["family"])].append(r)
    picked, report = [], {}
    for f, rs in sorted(fam.items()):
        q = len(rs) if quota is None else int(quota)
        rep_ord = _phase_order([r for r in rs if r["phase"] == "repair"], j_bin)
        imp_ord = _phase_order([r for r in rs if r["phase"] != "repair"], j_bin)
        rep_cap = max(0, q - improve_floor) if imp_ord else q
        take, taken_ids, per_sg = [], set(), Counter()

        def add(seq, limit):
            n = 0
            for r in seq:
                if len(take) >= q or n >= limit:
                    break
                if id(r) in taken_ids:
                    continue
                sg = r.get("source_group")
                if cap_per_source_group is not None and per_sg[sg] >= cap_per_source_group:
                    continue
                per_sg[sg] += 1
                taken_ids.add(id(r))
                take.append(r)
                n += 1

        add(rep_ord, rep_cap)
        add(imp_ord, q)
        add(rep_ord, q)                  # leftover repair rows fill remaining room
        picked += take
        report[f] = {"supply": len(rs), "supply_repair": len(rep_ord), "supply_improve": len(imp_ord),
                     "taken": len(take), "quota": quota, "short_by": max(0, q - len(take)) if quota is not None else 0,
                     "repair_cap": rep_cap, "cap_per_source_group": cap_per_source_group,
                     "by_start": dict(Counter(r.get("start") for r in take)),
                     "groups": len({r.get("group_id") or r["problem_id"] for r in take}),
                     "phase": dict(Counter(r["phase"] for r in take)),
                     "first_vs_topup": dict(Counter("topup" if (r.get("seed") or 0) else "first" for r in take)),
                     "source_groups": dict(per_sg),
                     "j_bins": dict(sorted(Counter(r["j"] // j_bin * j_bin for r in take).items())),
                     "lengths": length_stats(take)}
    return {"rows": picked, "report": report}


def _q(xs: List[int], p: float):
    if not xs:
        return None
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(p * (len(xs) - 1))))]


def length_stats(rows: List[dict]) -> dict:
    pl = [len(r["prompt_ids"]) for r in rows]
    cl = [len(r["completion_ids"]) for r in rows]
    return {"prompt": {"p50": _q(pl, .5), "p90": _q(pl, .9), "max": max(pl, default=None)},
            "completion": {"p50": _q(cl, .5), "p90": _q(cl, .9), "max": max(cl, default=None)},
            "total_max": max((a + b for a, b in zip(pl, cl)), default=None),
            "n_total_over_65536": sum(1 for a, b in zip(pl, cl) if a + b > 65536)}


def balance(rows: List[dict], quota: Optional[int] = None, cap_per_source_group: Optional[int] = None) -> dict:
    """Per-family row quota (None = every eligible row; never the smallest
    family's supply, format v2 #9), first episodes of every problem before
    second ones, an optional cap per source group. Deterministic order (hash of
    problem id, then seed, then j)."""
    fam = defaultdict(list)
    for r in rows:
        fam[r.get("family_id") or family_of(r["family"])].append(r)
    q = quota if quota is not None else max((len(v) for v in fam.values()), default=0)
    picked, report = [], {}
    for f, rs in sorted(fam.items()):
        rank = defaultdict(dict)
        for r in rs:
            rank[r["problem_id"]].setdefault(r["episode_id"], len(rank[r["problem_id"]]))
        rs = sorted(rs, key=lambda r: (rank[r["problem_id"]][r["episode_id"]],
                                       hashlib.sha256(r["problem_id"].encode()).hexdigest(), r.get("seed") or 0, r["j"]))
        per_sg = defaultdict(int)
        take = []
        for r in rs:
            if len(take) >= q:
                break
            sg = r.get("source_group")
            if cap_per_source_group is not None and per_sg[sg] >= cap_per_source_group:
                continue
            per_sg[sg] += 1
            take.append(r)
        picked += take
        report[f] = {"supply": len(rs), "taken": len(take), "quota": q,
                     "repair": sum(r["phase"] == "repair" for r in take),
                     "improve": sum(r["phase"] == "improve" for r in take)}
    return {"rows": picked, "report": report}


def build(paths: Iterable, tok, env_factory: Callable, problems: Optional[Dict[str, dict]] = None,
          quota: Optional[int] = None, cap_per_source_group: Optional[int] = None,
          mode: str = "first_episode", exclude: Optional[dict] = None) -> dict:
    """paths: file paths, or (path, allowed family ids or None) pairs.
    exclude: {"groups": set, "problems": set}; episodes on those are not row sources
    (held-out problems and their groups)."""
    rows, eps = [], []
    exclude = exclude or {}
    for item in paths:
        path, fams = item if isinstance(item, tuple) else (item, None)
        for recs in read_log(path):
            h = recs[0]
            if h.get("actor", {}).get("kind") != "teacher":
                continue
            p = h["problem"]
            if fams is not None and family_of(p["family"]) not in fams:
                continue
            if p["problem_id"] in exclude.get("problems", ()) or (
                    p.get("group_id") is not None and p.get("group_id") in exclude.get("groups", ())):
                eps.append({"episode_id": h["episode_id"], "skipped": "problem or group is held out"})
                continue
            if (recs[-1].get("failed") if recs[-1]["type"] == "footer" else "unfinished"):
                eps.append({"episode_id": h["episode_id"], "skipped": "failed or unfinished episode"})
                continue
            er = episode_rows(recs, tok, env_factory, problems)
            eps.append({k: er[k] for k in ("episode_id", "skipped", "truncated_at", "first_mismatch")}
                       | {"n_rows": len(er["rows"])})
            rows += er["rows"]
    if mode == "strata":
        b = balance_strata(rows, quota, cap_per_source_group=cap_per_source_group)
    else:
        b = balance(rows, quota, cap_per_source_group)
    from .context import MAX_MODEL_LEN
    return {"rows": b["rows"], "balance": b["report"], "episodes": eps, "max_model_len": MAX_MODEL_LEN,
            "supply_lengths": {f: length_stats([r for r in rows if r["domain"] == f])
                               for f in sorted({r["domain"] for r in rows})}}
