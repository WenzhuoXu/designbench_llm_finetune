"""Official EngiOpt scores for a set of returned designs (one per spec draw).

The designs are scored exactly as EngiOpt scores a generator's samples:
`Evaluator.for_problem(pid, spec=pid/v2).context_for_designs(designs)` then
`score_context(..., include_expensive=True)` (viol, volume_error, iog, cog, fog,
gap_after_calls, calls_to_near_optimum, reaches_reference_rate, mmd, coverage,
vendi, dpp, per_condition_distance, cond_sens, train_distance, ...).

Input: an .npz with `designs` of shape (50, *design_shape) in the spec's draw order
(problem record `source.draw`). Run on trace:
  python -m dopt.bench.engibench2d.official --family engibench_beams2d --designs final.npz --out row.json
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np

from dopt.bench.engibench2d.problems import SPECS


def score(family: str, designs: np.ndarray, only: list[str] | None = None, include_expensive: bool = True, workdir: str | None = None) -> dict:
    from engiopt.evaluation.evaluator import Evaluator

    pid, version = SPECS[family]
    old = os.getcwd()
    if workdir:  # HeatConduction2D runs its container from the working directory
        os.makedirs(workdir, exist_ok=True)
        os.chdir(workdir)
    try:
        ev = Evaluator.for_problem(pid, spec=f"{pid}/{version}")
        if designs.shape[0] != ev.resolved.n_samples:
            raise ValueError(f"need {ev.resolved.n_samples} designs in draw order, got {designs.shape[0]}")
        ctx = ev.context_for_designs(designs)
        row = ev.score_context(ctx, only=only, include_expensive=include_expensive)
    finally:
        os.chdir(old)
    return {"family": family, "spec": f"{pid}/{version}", **{k: (v.item() if hasattr(v, "item") else v) for k, v in row.items()}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", choices=sorted(SPECS), required=True)
    ap.add_argument("--designs", required=True, help=".npz holding `designs` in spec draw order")
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--cheap", action="store_true", help="skip simulator-backed metrics")
    ap.add_argument("--workdir", default=None)
    a = ap.parse_args()
    designs = np.load(a.designs)["designs"]
    row = score(a.family, designs, only=a.only, include_expensive=not a.cheap, workdir=a.workdir)
    with open(a.out, "w") as fh:
        json.dump(row, fh, indent=1, default=float)
    print(json.dumps(row, indent=1, default=float))


if __name__ == "__main__":
    main()
