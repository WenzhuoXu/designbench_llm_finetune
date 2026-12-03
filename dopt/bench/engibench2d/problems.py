"""Build spec_v1 problem records (section 2) for the held-out EngiBench simulators.

Instances = the 50 test conditions of EngiOpt's frozen eval spec (beams2d/v2,
heatconduction2d/v2): same seed, same draws (with replacement), same dataset
revision, digest-checked by `EvalSpec.resolve`. Witnesses come from the scoring
side of that spec:

  better   = objective of the dataset-optimal design for the condition, simulated
             at the pin (EngiOpt's `reference_optimum`, the baseline of iog/cog/fog)
  ordinary = objective of design #0, the uniform field at the volume target
             (the start EngiBench's own `optimize()` uses)

Run on trace (CPU), never on the PC:
  python -m dopt.bench.engibench2d.problems --family engibench_beams2d --out DIR
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import numpy as np

from dopt.bench.engibench2d.env import ENGIBENCH_PIN, VOLFRAC_TOL, encode_design, get_env

SPECS = {
    "engibench_beams2d": ("beams2d", "v2"),
    "engibench_heatconduction2d": ("heatconduction2d", "v2"),
}
DATASET_LICENCE = "CC BY-NC-SA 4.0"


def _engiopt_commit() -> str | None:
    try:
        import engiopt

        root = os.path.dirname(os.path.dirname(engiopt.__file__))
        return subprocess.run(["git", "-C", root, "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return None


def _sha(a: np.ndarray) -> str:
    return hashlib.sha1(np.ascontiguousarray(a, dtype="<f8").tobytes()).hexdigest()[:16]


def _solve_job(args: tuple[str, dict[str, Any], np.ndarray, str | None, str | None]) -> dict[str, Any]:
    family, conditions, rho, workdir, sif = args
    if workdir:  # one container work folder per worker process
        workdir = os.path.join(workdir, f"w{os.getpid()}")
    kw: dict[str, Any] = {"workdir": workdir}
    if sif:
        kw["sif_path"] = sif
    env = get_env(family, **kw)
    env.load({"conditions": conditions})
    res = env.solve({"family": family, "rho": rho})
    return res.to_dict()


def build(family: str, out_dir: str, budget: int | None, think: int | None, workers: int, workdir: str | None, sif: str | None) -> str:
    from engiopt.evaluation.evaluator import Evaluator

    pid, version = SPECS[family]
    ev = Evaluator.for_problem(pid, spec=f"{pid}/{version}")  # resolves + digest-checks the frozen draws
    rs = ev.resolved
    spec = rs.spec
    n = rs.n_samples
    conds = [{k: (v.item() if hasattr(v, "item") else v) for k, v in rs.conditions[i].items()} for i in range(n)]
    refs = np.asarray(rs.ref_designs, dtype=np.float64)
    test = ev.problem.dataset["test"]
    obj_keys = [k for k in ev.problem.objectives_keys if k in test.column_names]

    env = get_env(family, workdir=workdir, **({"sif_path": sif} if sif else {}))
    env.load({"conditions": conds[0]})
    shape = env.X.shape
    vol_key = env.volume_condition

    # one solve of the reference design and one of design #0 (uniform field at the volume target) per draw;
    # draws with identical conditions (the spec samples with replacement) are solved once.
    jobs, tags = [], []
    for i in range(n):
        jobs.append((family, conds[i], refs[i], workdir, sif))
        tags.append(("ref", i))
        jobs.append((family, conds[i], np.full(shape, float(conds[i][vol_key])), workdir, sif))
        tags.append(("d0", i))
    uniq: dict[str, int] = {}
    todo, todo_tags = [], []
    for job, tag in zip(jobs, tags):
        k = json.dumps([tag[0], job[1], _sha(job[2])], sort_keys=True, default=float)
        if k in uniq:
            todo_tags.append((tag, uniq[k]))
            continue
        uniq[k] = len(todo)
        todo.append(job)
        todo_tags.append((tag, uniq[k]))
    t0 = time.time()
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_solve_job, todo))
    else:
        results = [_solve_job(j) for j in todo]
    print(f"{family}: {len(todo)} unique solves in {time.time() - t0:.1f} s", flush=True)
    ref_res: dict[int, dict] = {}
    d0_res: dict[int, dict] = {}
    for (kind, i), j in todo_tags:
        (ref_res if kind == "ref" else d0_res)[i] = results[j]

    os.makedirs(out_dir, exist_ok=True)
    np.savez_compressed(os.path.join(out_dir, f"{family}_reference_designs_PRIVATE.npz"), refs=refs, indices=np.asarray(rs.indices))
    path = os.path.join(out_dir, f"{family}_{version}.jsonl")
    commit = _engiopt_commit()
    with open(path, "w") as fh:
        for i in range(n):
            env.load({"conditions": conds[i]})
            idx = int(rs.indices[i])
            d0 = {"family": family, "rho": np.full(shape, float(conds[i][vol_key]))}
            row_vals = {k: float(np.atleast_1d(test[idx][k])[0]) for k in obj_keys}
            rec = {
                "problem_id": f"{family}__{pid}-{version}__draw{i:02d}__test{idx}",
                "family": family,
                "split": "heldout_sim",
                "group_id": family,
                "source": {
                    "name": f"EngiOpt eval spec {pid}/{version} (test conditions of {spec.dataset_id})",
                    "url": f"https://huggingface.co/datasets/{spec.dataset_id}",
                    "licence": DATASET_LICENCE,
                    "row_id": f"test[{idx}]@{spec.dataset_revision}",
                    "spec_digest": spec.condition_digest,
                    "draw": i,
                },
                "generator": {"name": "engiopt.evaluation.spec.EvalSpec.resolve", "version": f"{pid}/{version} @ EngiOpt {commit}", "seed": spec.condition_seed},
                "solver": {
                    "name": f"engibench.{pid}",
                    "version": f"0.2.0+{ENGIBENCH_PIN[:12]}",
                    "settings": {
                        k: (v.item() if hasattr(v, "item") else v)
                        for k, v in vars(env.problem.config).items()
                        if k not in conds[i] and k != "max_iter"  # max_iter belongs to optimize(), not simulate()
                    },
                },
                "scenario_seed": None,
                "conditions": conds[i],
                "brief_text": env.brief(),
                "grammar_id": env.grammar_id,
                "design0": encode_design(d0),
                "reading0": d0_res[i],
                "prior_evals": [],
                "objective": {"name": env.objective_name, "units": env.objective_units, "direction": "minimize"},
                "constraints": [{"name": "volume fraction", "op": "=", "limit": float(conds[i][vol_key]), "tol": VOLFRAC_TOL, "units": ""}],
                "validity_envelope": {"value_range": [0.0, 1.0], "shape": list(shape)},
                "budget_B": budget,
                "think_budget_tokens": think,
                "witnesses_private": {
                    "ordinary": {
                        "value": d0_res[i]["objective"]["value"],
                        "feasible": d0_res[i]["feasible"],
                        "source": "design #0: uniform field at the volume target (EngiBench optimize() start)",
                        "design_key": d0_res[i]["design_key"],
                    },
                    "better": {
                        "value": ref_res[i]["objective"]["value"],
                        "feasible": ref_res[i]["feasible"],
                        "source": f"dataset-optimal design test[{idx}], simulated at the pin (EngiOpt reference_optimum)",
                        "dataset_objective": row_vals,
                        "design_sha1_16": _sha(refs[i]),
                        "design_key": ref_res[i]["design_key"],
                    },
                },
            }
            fh.write(json.dumps(rec) + "\n")
    return path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", choices=sorted(SPECS), required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--budget", type=int, default=None, help="budget_B; fixed per family by the coordinator")
    ap.add_argument("--think", type=int, default=None, help="think_budget_tokens; set by the harness")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--workdir", default=None, help="HeatConduction2D: directory the container runs in")
    ap.add_argument("--sif", default=None, help="HeatConduction2D: path to pyadjoint_master.sif")
    a = ap.parse_args()
    print(build(a.family, a.out, a.budget, a.think, a.workers, a.workdir, a.sif))


if __name__ == "__main__":
    main()
