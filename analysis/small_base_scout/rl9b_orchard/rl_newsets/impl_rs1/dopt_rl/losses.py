"""dopt_gpg: veRL's `gpg` policy loss (core_algos.py:1707-1740, -A * log pi) plus policy-change metrics.

Imported in every trainer worker through `actor_rollout_ref.model.external_lib: dopt_rl.losses`
(workers/engine/fsdp/transformer_impl.py:214), which registers the loss by name.

The loss value and gradient are exactly `gpg`'s. Added metrics (no extra forward pass): in bypass mode
`old_log_prob` is the rollout's log-prob, so on the 2nd and 3rd mini-batch of an update the difference to the
current `log_prob` measures how far the policy has moved within the update. veRL averages the metrics over
the update's micro-batches; the first mini-batch (policy unchanged) contributes the rollout/trainer
numerical baseline. Used to set the learning rate (analysis/dopt_b1/lr_plan.md).

9B overlay (12-05 evening): b1_9b.yaml runs with bypass_mode false, so `old_log_prob` is the trainer's own
recomputed log-prob before the update (the sampler's are presence-penalised); mb0 is then the trainer/trainer floor.
The mini-batch index restarts at each update mark written by DoptTrainerSync._update_actor (see _mini_batch_index).
"""
from typing import Any, Optional

import torch

import verl.utils.torch_functional as verl_F
from verl.trainer.ppo.core_algos import agg_loss, register_policy_loss


@register_policy_loss("dopt_gpg")
def compute_policy_loss_dopt_gpg(
    old_log_prob: torch.Tensor,
    log_prob: torch.Tensor,
    advantages: torch.Tensor,
    response_mask: torch.Tensor,
    loss_agg_mode: str = "token-mean",
    config: Optional[Any] = None,
    rollout_is_weights: Optional[torch.Tensor] = None,
    **kwargs,
):
    assert config is not None
    pg_losses = -log_prob * advantages
    if rollout_is_weights is not None:
        pg_losses = pg_losses * rollout_is_weights
    pg_loss = agg_loss(loss_mat=pg_losses, loss_mask=response_mask, loss_agg_mode=loss_agg_mode,
                       **config.global_batch_info)
    metrics = {}
    try:
        with torch.no_grad():
            d = (old_log_prob - log_prob).float()
            d = torch.clamp(d, min=-20.0, max=20.0)
            metrics = {
                "actor/ppo_kl": verl_F.masked_mean(d, response_mask).item(),            # mean(old - new) per token
                "actor/logratio_abs": verl_F.masked_mean(d.abs(), response_mask).item(),
                "actor/logp_new": verl_F.masked_mean(log_prob.float(), response_mask).item(),
            }
            # Per-mini-batch copies (actor/ppo_kl_mb0, _mb1, ...): mb0 is taken before any optimizer step of the
            # update, so it is the rollout/trainer floor (vLLM reports log-probs after top-k/top-p renormalisation,
            # the trainer scores the full softmax); mb1, mb2 minus mb0 is the movement caused by the update itself.
            i = _mini_batch_index(config)
            metrics[f"actor/ppo_kl_mb{i}"] = metrics["actor/ppo_kl"]
            metrics[f"actor/logratio_abs_mb{i}"] = metrics["actor/logratio_abs"]
            # share of tokens whose ratio pi_new/pi_rollout left [0.8, 1.2] (PPO's clip range; reported LLM RL
            # runs keep it below 5%, analysis/dopt_b1/supervise/kl_lit.md). Not used by the loss.
            out = ((d < -0.1823) | (d > 0.2231)).float()    # d = log(pi_rollout / pi_new)
            metrics[f"actor/clipfrac_mb{i}"] = verl_F.masked_mean(out, response_mask).item()
    except Exception:                                       # a metric must never stop the step
        metrics = {k: v for k, v in metrics.items() if "_mb" not in k}
    return pg_loss, metrics


_MB = {"tok": None, "idx": 0, "t": 0.0, "upd": None}
UPDATE_MARK = "update_mark.json"   # 9B overlay: written by DoptTrainerSync._update_actor before each update (trainer.py)


def _update_mark():
    """9B overlay (12-05 evening): the update number in $DOPT_B1_RUN/update_mark.json (the run dir reaches the
    workers through ray_kwargs.ray_init.runtime_env.env_vars), or None when it cannot be read."""
    import json
    import os

    run = os.environ.get("DOPT_B1_RUN")
    if not run:
        return None
    try:
        with open(os.path.join(run, UPDATE_MARK), encoding="utf-8") as f:
            return json.load(f).get("update")
    except (OSError, ValueError):
        return None


def _mini_batch_index(config) -> int:
    """Index of the current mini-batch inside the update. veRL sets `batch_num_tokens` once per mini-batch
    (workers/utils/losses.py:78), so a change of that value marks the next mini-batch. 9B overlay: the next update
    is marked by a new update number in the trainer's update mark (written just before the update's first
    mini-batch), so the index restarts at 0 however short the rollout between updates is. The 27B copy's rule, a
    pause of more than 10 minutes between loss calls, is used only when the mark cannot be read."""
    import time

    tok = config.global_batch_info.get("batch_num_tokens")
    tok = float(tok) if tok is not None else None
    now = time.time()
    upd = _update_mark()
    new_update = (upd != _MB["upd"]) if upd is not None else (now - _MB["t"] > 600.0)
    if new_update:
        _MB["idx"] = 0
    elif tok != _MB["tok"]:
        _MB["idx"] = min(_MB["idx"] + 1, 9)
    _MB["tok"], _MB["t"], _MB["upd"] = tok, now, upd
    return _MB["idx"]
