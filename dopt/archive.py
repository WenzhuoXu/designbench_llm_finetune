"""Exact-match archive answers (spec_v1 §3).

An archived measurement answers a call only on an exact match of the design
key, solver name/version/settings and scenario seed. The call is still charged
(Episode counts it as kind 'archive') and the provenance is logged. A miss is
solved live.

Archive file: JSONL rows
  {"family", "key", "solver": {name, version, settings}, "scenario_seed",
   "result": Result JSON, "provenance": {"source", "url", "licence", "row_id"}}
"""

from __future__ import annotations

import json
from typing import Dict, Optional, Tuple

from .env import Result, canonical_json


def _match_key(family: str, key: str, solver: dict, scenario) -> str:
    return canonical_json([family, key, solver, scenario])


class Archive:
    def __init__(self):
        self.rows: Dict[str, dict] = {}
        self.ident: Optional[dict] = None    # {path, sha256, n_rows}: logged in every header

    @classmethod
    def load(cls, path: str) -> "Archive":
        import hashlib
        import os
        a = cls()
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for raw in f:
                h.update(raw)
                if raw.strip():
                    a.add(json.loads(raw))
        a.ident = {"path": os.path.abspath(path), "sha256": h.hexdigest(), "n_rows": len(a.rows)}
        return a

    def add(self, row: dict):
        k = _match_key(row["family"], row["key"], row["solver"], row.get("scenario_seed"))
        self.rows[k] = row

    def lookup(self, problem: dict, env, design, key: str) -> Optional[Tuple[Result, dict]]:
        k = _match_key(problem["family"], key, env.solver_id(), problem.get("scenario_seed"))
        row = self.rows.get(k)
        if row is None:
            return None
        prov = dict(row.get("provenance") or {})
        prov["match"] = "exact: key, solver name/version/settings, scenario"
        return Result.from_json(row["result"]), prov
