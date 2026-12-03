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
Balance: equal row quotas per family; within a family the first episode of
every problem first, a second episode only to fill the quota; an optional cap
per source group.
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from typing import Callable, Dict, Iterable, List, Optional

from .context import TEMPLATE_KWARGS, render_ids
from .replay import read_log, verify


def _worst(res: dict) -> float:
    return min((c["margin"] for c in res["constraints"]), default=0.0)


def _better(a: float, b: Optional[float], direction: str) -> bool:
    return b is None or (a < b if direction == "min" else a > b)


def episode_rows(records: List[dict], tok, env_factory: Callable, problems: Optional[Dict[str, dict]] = None,
                 replay: bool = True) -> dict:
    h = records[0]
    p = h["problem"]
    out = {"episode_id": h["episode_id"], "rows": [], "skipped": None, "truncated_at": None}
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
            return out
        ts = [e["t"] for e in rep["errors"] if e["t"] is not None]
        if ts:
            out["truncated_at"] = min(ts)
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
            "problem_id": p["problem_id"], "family": p["family"], "split": p["split"],
            "group_id": p.get("group_id"), "source_group": p.get("source_group") or (p.get("source") or {}).get("name"),
            "episode_id": h["episode_id"], "seed": h.get("seed"), "j": r["t"], "call": r["outcome"]["call"],
            "phase": phase[r["t"]], "kept_by": "episode" if keep_all else "progress",
            "teacher_model": draw.get("model"), "provider": draw.get("provider"),
            "chat_template_kwargs": dict(TEMPLATE_KWARGS),
            "messages": msgs + [{"role": "assistant", "reasoning_content": reasoning, "content": content}],
            "supervise": "token_ids", "prompt_ids": render_ids(tok, msgs), "completion_ids": comp,
            "mask": [1.0] * len(comp), "domain": p["family"],
        })
    return out


def balance(rows: List[dict], quota: Optional[int] = None, cap_per_source_group: Optional[int] = None) -> dict:
    """Equal row quotas per family (default: the smallest family's supply),
    first episodes of every problem before second ones, an optional cap per
    source group. Deterministic order (hash of problem id, then seed, then j)."""
    fam = defaultdict(list)
    for r in rows:
        fam[r["family"]].append(r)
    q = quota if quota is not None else (min(len(v) for v in fam.values()) if fam else 0)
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


def build(paths: Iterable[str], tok, env_factory: Callable, problems: Optional[Dict[str, dict]] = None,
          quota: Optional[int] = None, cap_per_source_group: Optional[int] = None) -> dict:
    rows, eps = [], []
    for path in paths:
        for recs in read_log(path):
            if recs[0].get("actor", {}).get("kind") != "teacher":
                continue
            if (recs[-1].get("failed") if recs[-1]["type"] == "footer" else "unfinished"):
                eps.append({"episode_id": recs[0]["episode_id"], "skipped": "failed or unfinished episode"})
                continue
            er = episode_rows(recs, tok, env_factory, problems)
            eps.append({k: er[k] for k in ("episode_id", "skipped", "truncated_at")} | {"n_rows": len(er["rows"])})
            rows += er["rows"]
    b = balance(rows, quota, cap_per_source_group)
    return {"rows": b["rows"], "balance": b["report"], "episodes": eps}
