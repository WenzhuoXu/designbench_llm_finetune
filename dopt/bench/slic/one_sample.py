"""One task through the released SLIC evaluation pipeline, without a model.

Builds the episode exactly as `slic solve` / `slic eval` do (web_ui/streaming_inference.episode_config: env_evaluation.yaml +
scripts/eval/run_eval.sh's env/sampling overrides; one CircuitopWorker behind CircuitopEnvironmentManager), resets it on one
task row (the evaluator's own start simulation with ngspice + the node's PTM card), and scores the state with the
evaluator's success function (verl/trainer/main_env_eval._compute_core_success_from_step_info). With --response, that text
is passed to manager.step() as the model's reply for turn 1 (projection -> action -> one simulation) and scored the same way.

usage: python one_sample.py --tasks <parquet> --index N [--tech-node 65nm] [--out DIR] [--response-file FILE]
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

REPO = Path(os.environ.get("SLIC_REPO", "/trace/home/wxu2/dopt/bench/repo/slic-agent")).resolve()
sys.path.insert(0, str(REPO))

from slic.solve import _load_task_row  # noqa: E402
from web_ui.streaming_inference import _InProcessEnvs, _messages, episode_config  # noqa: E402
from agent_system.environments.env_manager import (CircuitopEnvironmentManager, circuitop_env_kwargs,  # noqa: E402
                                                   make_circuitop_projection)
from agent_system.environments.env_package.circuitop.envs import CircuitopWorker  # noqa: E402
from verl.trainer.main_env_eval import _compute_core_success_from_step_info  # noqa: E402

METRICS = ("gain_dB", "initial_gain_dB", "power_uW", "initial_power_uW", "bandwidth_MHz", "bandwidth_kind",
           "inband_flatness_db", "phase_margin_deg", "phase_margin_status", "performance_success", "is_action_valid",
           "perf_score_post", "error", "error_type", "stop_reason")


def scalar(v):
    if hasattr(v, "item"):
        v = v.item()
    if isinstance(v, float) and not math.isfinite(v):
        return str(v)
    return v if isinstance(v, (int, float, str, bool, type(None))) else str(v)


def summary(info):
    out = {k: scalar(info.get(k)) for k in METRICS if k in info}
    out["core_success (evaluator)"] = bool(_compute_core_success_from_step_info(info))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--index", type=int, default=0)
    ap.add_argument("--tech-node", default="65nm")
    ap.add_argument("--out", required=True)
    ap.add_argument("--response-file", help="text used as the model's turn-1 reply")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    row = _load_task_row(a.tasks, a.index, None)
    task = {"topology": row["topology"], "target": row["target"], "task_data": row["task_data"]}
    stored = (row["task_data"].get("initial_state") or {}).get("metrics") or {}

    cfg = episode_config([f"env.circuitop.workdir={out / 'sim_workdir'}", f"env.circuitop.tech_node={a.tech_node}"])
    worker = CircuitopWorker(circuitop_env_kwargs(cfg))
    manager = CircuitopEnvironmentManager(_InProcessEnvs(worker), make_circuitop_projection(cfg), cfg)

    t0 = time.time()
    obs, infos = manager.reset([task])
    t_reset = time.time() - t0
    info = infos[0]
    messages = _messages(obs)
    (out / "turn1_messages.json").write_text(json.dumps(messages, indent=1))

    report = {
        "tasks": a.tasks, "index": a.index, "task_id": row["task_id"], "topology": row["topology"], "tech_node": a.tech_node,
        "backend": os.environ.get("CIRCUIT_SIM_BACKEND", "ngspice"),
        "protocol": {"max_steps": int(cfg.env.max_steps), "history_length": int(cfg.env.history_length),
                     "reward_config": str(cfg.env.circuitop.reward_config),
                     "think_prefilled": bool(cfg.env.circuitop.think_prefilled),
                     "require_think_tags": bool(cfg.env.circuitop.require_think_tags),
                     "temperature": float(cfg.rollout.temperature), "top_p": float(cfg.rollout.top_p),
                     "max_response_length": int(cfg.data.max_response_length)},
        "goal_row": {k: scalar(v) for k, v in row["target"].items()},
        "goal_display": manager.format_goal_for_display(manager.goals[0]),
        "initial_state_stored_in_row": {k: scalar(v) for k, v in stored.items()},
        "initial_state_resimulated": summary(info),
        "reset_seconds": round(t_reset, 2),
        "prompt_chars": {m["role"]: len(m["content"]) for m in messages},
    }
    if a.response_file:
        raw = Path(a.response_file).read_text()
        t0 = time.time()
        obs, rewards, dones, infos = manager.step([raw])
        report["turn1"] = {"response": raw, **summary(infos[0]), "reward": scalar(rewards[0]), "done": bool(dones[0]),
                           "step_seconds": round(time.time() - t0, 2),
                           "sim_dirs": sorted(p.name for p in (out / "sim_workdir").rglob("step_*") if p.is_dir())}
        (out / "turn2_messages.json").write_text(json.dumps(_messages(obs), indent=1))
    (out / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
