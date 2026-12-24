"""mpr1 (path stage 15, 12-24; STAGE15_GEMINI_v2.md with the coordinator's gate, A3 and A6): loss "dopt_mpr1". Imported in every
trainer worker through actor_rollout_ref.model.external_lib, after losses.py (KL row weights) and losses_sgo.py (field hand-over).

  on-policy tokens              -A_t log mu(y_t) + KL_t x weight_t; mu = the distribution the engine sampled from (sampler_true.py: presence
                                penalty and kept set), a second tensor read by this term only; a token without an engine record (the
                                appended </think> of a hidden stop) leaves the term. The KL keeps the full-vocabulary log pi
  anchor tokens                 KL_t x weight_t (A = 0)
  off-policy tokens             the installed LUFFY form (arXiv 2504.14945, gamma 0.1; 4 pi / (pi + gamma), peak derivative 1 on
                                log pi, as impl_gpk1's taper 4 gamma pi / (pi + gamma)^2): -[4 pi_t / (pi_t + gamma)] A_t with pi_t
                                the live probability; KL weight 0
The trainer (trainer_mpr1.py) writes A_t x N into `advantages`, the KL weight into `rollout_is_weights` and the row mark into the
field `sgo_b`: +c on off-policy rows, -c on on-policy rows of cell c (1..4 = CELLS), 0 on anchor rows. Metrics: per cell the summed
|d loss / d log pi| of its on-policy and of its off-policy tokens (mpr/coef_on|off_<c>), so the realised off-policy share of a cell's
gradient weight is off / (off + on) of the step's means."""
from __future__ import annotations

from typing import Any, Optional

import torch

import verl.utils.torch_functional as verl_F
from verl.trainer.ppo.core_algos import agg_loss, register_policy_loss

from dopt_rl import losses as L0
from dopt_rl import losses_sgo as LS
from dopt_rl import sampler_true as ST

ST.install()

GAMMA = L0.LUFFY_GAMMA
CELL_KEYS = ("T4_improve", "T4_repair", "T1pub_repair", "T1pub_improve")       # = pool_mpr1.CELLS


@register_policy_loss("dopt_mpr1")
def compute_policy_loss_dopt_mpr1(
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
    ex = LS._ST.get("extra") or {}
    mu = LS._ST.get("pad")
    LS._ST["pad"], LS._ST["extra"] = None, None
    assert "sgo_b" in ex and ex["sgo_b"].shape == log_prob.shape, f"mpr1: row marks missing in the update ({sorted(ex)})"
    mark = ex["sgo_b"].to(log_prob.dtype)
    off = mark > 0.5
    m = response_mask.bool()
    assert mu is not None and mu.shape == log_prob.shape, "mpr1: sampler-true log-probs missing in the update"
    has = m & (mark < -0.5) & (mu < 0.5 * ST.NO_VALUE)      # this update's own engine tokens with a record
    pi = torch.exp(torch.clamp(log_prob, max=0.0))
    pg = torch.where(off, -4.0 * pi / (pi + GAMMA) * advantages, torch.where(has, -mu.to(log_prob.dtype) * advantages, torch.zeros_like(log_prob)))
    pg = torch.where(m, pg, torch.zeros_like(pg))
    w = rollout_is_weights.to(log_prob.dtype) if (rollout_is_weights is not None and rollout_is_weights.shape == log_prob.shape) else None
    assert w is not None, "mpr1: KL weights missing in the update"
    L0._ROWW["w"] = w                                       # KL x per-token weight (losses.py kl_penalty wrapper)
    pg_loss = agg_loss(loss_mat=pg, loss_mask=response_mask, loss_agg_mode=loss_agg_mode, **config.global_batch_info)
    metrics = {}
    try:
        with torch.no_grad():
            g = torch.where(off, 4.0 * GAMMA * pi / (pi + GAMMA) ** 2, has.to(pi.dtype)) * advantages.abs() * m
            for i, c in enumerate(CELL_KEYS, 1):
                metrics[f"mpr/coef_on_{c}"] = g[mark == -i].sum().item()
                metrics[f"mpr/coef_off_{c}"] = g[mark == i].sum().item()
            metrics["mpr/off_pi"] = verl_F.masked_mean(pi, m & off).item() if bool((m & off).any()) else 0.0
            if bool(has.any()):                             # rollout log-prob minus log mu (bypass mode: old = rollout)
                d = torch.clamp((old_log_prob - mu).float(), min=-20.0, max=20.0)[has]
                metrics["actor/ppo_kl"], metrics["actor/logratio_abs"] = d.mean().item(), d.abs().mean().item()
                metrics["mpr/mu_over_pi"] = (mu.float() - log_prob.float())[has].mean().item()
            on = m & (mark < -0.5)
            metrics.update({"mpr/mu_tokens": float(has.sum()), "mpr/mu_none": float((on & ~has).sum()),
                            "mpr/mu_dsum": float((old_log_prob - mu).float()[has].sum()),
                            "mpr/mu_joined": float(ST.CLOCK.get("joined", 0)), "mpr/mu_open": float(ST.CLOCK.get("open", 0)),
                            "mpr/gather_s_max": float(ST.CLOCK.get("s", 0.0))})
    except Exception:                                       # noqa: BLE001  a metric must never stop the step
        metrics = {}
    return pg_loss, metrics
