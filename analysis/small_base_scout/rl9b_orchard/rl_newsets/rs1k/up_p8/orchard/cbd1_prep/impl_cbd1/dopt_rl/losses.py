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

exr1 (path stage 8, 12-19; STAGE8_GEMINI.md 2.3 D 2 with the coordinator's amendment 4): loss "dopt_gpg_luffy". Tokens of
a replayed trajectory tau* (trainer.py _exr1_inject) carry the marker REPLAY_LP in old_log_probs (their rollout log-probs;
no stored behaviour log-prob is used) and in ref_log_prob. On those tokens the loss is LUFFY's regularized policy shaping
(arXiv 2504.14945 section 3.2) -pi / (pi + 0.1) * A with pi = exp(log_prob), the behaviour probability taken as 1, no
clip; on every other token it is gpg's -A * log pi, unchanged. The KL term (veRL ppo_loss: kl_penalty(log_prob,
ref_log_prob)) is zero in value and gradient on the marked tokens: kl_penalty is wrapped so that a marked reference value
is replaced by log_prob.detach() (low_var_kl and k1 / k2 are then 0 with gradient 0), so KL runs over on-policy tokens
only. Both losses aggregate with the same token-mean over all response tokens. Policy-change metrics are taken over
unmarked tokens.

fcr1 (path stage 9, 12-20; STAGE9_GEMINI.md 3.3 D 4; the ONLY change against impl_exr1b's losses.py): loss "dopt_gpg_fcr1" =
dopt_gpg_luffy with the row weight w_row on BOTH the policy term and the KL term. The trainer (trainer.py _compute_advantage)
writes w_row x response_mask into the TransferQueue field `rollout_is_weights`, which veRL's ppo_loss hands to the policy
loss (workers/utils/losses.py:99-124; bypass mode computes no IS weights of its own). Here every token's policy term is
multiplied by it (replayed tokens included), and the same tensor is handed to the wrapped kl_penalty, which multiplies the
per-token KL by it (ppo_loss calls the policy loss first, then kl_penalty on the same padded layout). The trainer scales
the weights so that sum(w m) = sum(m) over the update's batch; the stock token-mean (divide by the batch's tokens) then
equals sum(w m [PG + beta KL 1(on-policy)]) / sum(w m), the spec's loss.

cbd1 (SFT_GEMINI.md 3.5 with the coordinator gate, 12-22; the ONLY change against impl_mfr1's losses.py): loss "dopt_cbd".
The trainer (trainer.py _cbd_step_once) sends one update of pair rows (y+ and y- of the contrastive pairs) and on-policy
anchor rows. Pair rows carry REPLAY_LP in old_log_probs and ref_log_prob (their DPO coefficients were computed from the
actor and reference passes just before the update); on their tokens the loss is
    advantages_t * (-log pi_t)  -  rollout_is_weights_t * pi_t / (pi_t + 0.1),
where advantages_t = +-sigma(-m_i) beta w_t N / Z (the exact gradient coefficient of -log sigma(beta (S+ - S-)) at the
current policy, S = sum_t w_t (log pi_t - log ref_t), span-balanced w_t) and rollout_is_weights_t = w_t N / Z on y+ tokens
(LUFFY's regularized term on y+, 0 on y-), Z = sum_i 2 |a_i+|, N = the update's loss-mask tokens (veRL's token-mean
divides by N). On anchor tokens the policy term is 0 and the KL term (ppo_loss: kl_loss_coef x low_var_kl) is multiplied
by rollout_is_weights_t = N / N_anchor (through _ROWW, as fcr1), so beta_KL's term is the mean over anchor tokens; on pair
tokens the KL is 0 (replay marker). Metrics: replay token share, mean pi on y+ / y- tokens.
"""
from typing import Any, Optional

import torch

import verl.utils.torch_functional as verl_F
from verl.trainer.ppo.core_algos import agg_loss, register_policy_loss

REPLAY_LP = 1.0e4          # exr1: marker log-prob of replayed tokens (no real log-prob is positive)
LUFFY_GAMMA = 0.1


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


@register_policy_loss("dopt_gpg_luffy")
def compute_policy_loss_dopt_gpg_luffy(
    old_log_prob: torch.Tensor,
    log_prob: torch.Tensor,
    advantages: torch.Tensor,
    response_mask: torch.Tensor,
    loss_agg_mode: str = "token-mean",
    config: Optional[Any] = None,
    rollout_is_weights: Optional[torch.Tensor] = None,
    **kwargs,
):
    """exr1: gpg on on-policy tokens, LUFFY's -pi / (pi + gamma) * A on replayed tokens (module docstring)."""
    assert config is not None
    rep = old_log_prob > 0.5 * REPLAY_LP
    pi = torch.exp(torch.clamp(log_prob, max=0.0))
    pg_losses = torch.where(rep, -(pi / (pi + LUFFY_GAMMA)) * advantages, -log_prob * advantages)
    if rollout_is_weights is not None:
        pg_losses = pg_losses * torch.where(rep, torch.ones_like(rollout_is_weights), rollout_is_weights)
    pg_loss = agg_loss(loss_mat=pg_losses, loss_mask=response_mask, loss_agg_mode=loss_agg_mode,
                       **config.global_batch_info)
    metrics = {}
    try:
        with torch.no_grad():
            on = response_mask.bool() & ~rep
            d = (old_log_prob - log_prob).float()
            d = torch.clamp(d, min=-20.0, max=20.0)
            i = _mini_batch_index(config)
            metrics = {"actor/replay_token_frac": verl_F.masked_mean(rep.float(), response_mask).item()}
            if bool(on.any()):
                metrics.update({
                    "actor/ppo_kl": verl_F.masked_mean(d, on).item(),
                    "actor/logratio_abs": verl_F.masked_mean(d.abs(), on).item(),
                    "actor/logp_new": verl_F.masked_mean(log_prob.float(), on).item(),
                })
                metrics[f"actor/ppo_kl_mb{i}"] = metrics["actor/ppo_kl"]
                metrics[f"actor/logratio_abs_mb{i}"] = metrics["actor/logratio_abs"]
                out = ((d < -0.1823) | (d > 0.2231)).float()
                metrics[f"actor/clipfrac_mb{i}"] = verl_F.masked_mean(out, on).item()
            if bool((response_mask.bool() & rep).any()):
                metrics["actor/replay_pi_mean"] = verl_F.masked_mean(pi.float(), response_mask.bool() & rep).item()
    except Exception:                                       # a metric must never stop the step
        metrics = {k: v for k, v in metrics.items() if "_mb" not in k}
    return pg_loss, metrics


_ROWW: dict = {"w": None}   # fcr1: the row weights of the current micro-batch, set by the policy loss for the KL term


@register_policy_loss("dopt_cbd")
def compute_policy_loss_dopt_cbd(
    old_log_prob: torch.Tensor,
    log_prob: torch.Tensor,
    advantages: torch.Tensor,
    response_mask: torch.Tensor,
    loss_agg_mode: str = "token-mean",
    config: Optional[Any] = None,
    rollout_is_weights: Optional[torch.Tensor] = None,
    **kwargs,
):
    """cbd1: pair tokens (replay marker) -> DPO coefficient x (-log pi) - LUFFY weight x pi / (pi + 0.1); anchor tokens -> 0
    here, their KL term scaled by rollout_is_weights through _ROWW (module docstring)."""
    assert config is not None
    rep = old_log_prob > 0.5 * REPLAY_LP
    pi = torch.exp(torch.clamp(log_prob, max=0.0))
    w = rollout_is_weights.to(log_prob.dtype) if (rollout_is_weights is not None
                                                   and rollout_is_weights.shape == log_prob.shape) else None
    zero = torch.zeros_like(log_prob)
    pg = -log_prob * advantages
    if w is not None:
        pg = pg - w * (pi / (pi + LUFFY_GAMMA))
    pg_losses = torch.where(rep, pg, zero)
    _ROWW["w"] = w                                          # anchor tokens: KL x N / N_anchor (pair tokens: KL 0)
    pg_loss = agg_loss(loss_mat=pg_losses, loss_mask=response_mask, loss_agg_mode=loss_agg_mode,
                       **config.global_batch_info)
    metrics = {}
    try:
        with torch.no_grad():
            m = response_mask.bool()
            on = m & ~rep
            metrics = {"actor/replay_token_frac": verl_F.masked_mean(rep.float(), response_mask).item()}
            pos = m & rep & (advantages > 0)                # y+ tokens: positive coefficient on log pi
            neg = m & rep & (advantages < 0)                # y- tokens
            if bool(pos.any()):
                metrics["actor/cbd_pi_pos"] = verl_F.masked_mean(pi.float(), pos).item()
            if bool(neg.any()):
                metrics["actor/cbd_pi_neg"] = verl_F.masked_mean(pi.float(), neg).item()
            if bool(on.any()):
                d = torch.clamp((old_log_prob - log_prob).float(), min=-20.0, max=20.0)
                i = _mini_batch_index(config)
                metrics["actor/ppo_kl"] = verl_F.masked_mean(d, on).item()
                metrics[f"actor/ppo_kl_mb{i}"] = metrics["actor/ppo_kl"]
    except Exception:                                       # a metric must never stop the step
        metrics = {k: v for k, v in metrics.items() if "_mb" not in k}
    return pg_loss, metrics


@register_policy_loss("dopt_gpg_fcr1")
def compute_policy_loss_dopt_gpg_fcr1(
    old_log_prob: torch.Tensor,
    log_prob: torch.Tensor,
    advantages: torch.Tensor,
    response_mask: torch.Tensor,
    loss_agg_mode: str = "token-mean",
    config: Optional[Any] = None,
    rollout_is_weights: Optional[torch.Tensor] = None,
    **kwargs,
):
    """fcr1: dopt_gpg_luffy's terms, every token's term times w_row (module docstring); w_row also reaches the KL term."""
    assert config is not None
    rep = old_log_prob > 0.5 * REPLAY_LP
    pi = torch.exp(torch.clamp(log_prob, max=0.0))
    pg_losses = torch.where(rep, -(pi / (pi + LUFFY_GAMMA)) * advantages, -log_prob * advantages)
    w = None
    if rollout_is_weights is not None and rollout_is_weights.shape == pg_losses.shape:
        w = rollout_is_weights.to(pg_losses.dtype)
        pg_losses = pg_losses * w
    _ROWW["w"] = w
    pg_loss = agg_loss(loss_mat=pg_losses, loss_mask=response_mask, loss_agg_mode=loss_agg_mode,
                       **config.global_batch_info)
    metrics = {}
    try:
        with torch.no_grad():
            on = response_mask.bool() & ~rep
            d = (old_log_prob - log_prob).float()
            d = torch.clamp(d, min=-20.0, max=20.0)
            i = _mini_batch_index(config)
            metrics = {"actor/replay_token_frac": verl_F.masked_mean(rep.float(), response_mask).item(),
                       "actor/row_weight_mean": (verl_F.masked_mean(w.float(), response_mask).item()
                                                 if w is not None else -1.0)}
            if bool(on.any()):
                metrics.update({
                    "actor/ppo_kl": verl_F.masked_mean(d, on).item(),
                    "actor/logratio_abs": verl_F.masked_mean(d.abs(), on).item(),
                    "actor/logp_new": verl_F.masked_mean(log_prob.float(), on).item(),
                })
                metrics[f"actor/ppo_kl_mb{i}"] = metrics["actor/ppo_kl"]
                metrics[f"actor/logratio_abs_mb{i}"] = metrics["actor/logratio_abs"]
                out = ((d < -0.1823) | (d > 0.2231)).float()
                metrics[f"actor/clipfrac_mb{i}"] = verl_F.masked_mean(out, on).item()
            if bool((response_mask.bool() & rep).any()):
                metrics["actor/replay_pi_mean"] = verl_F.masked_mean(pi.float(), response_mask.bool() & rep).item()
    except Exception:                                       # a metric must never stop the step
        metrics = {k: v for k, v in metrics.items() if "_mb" not in k}
    return pg_loss, metrics


def _patch_kl():
    """exr1: veRL's ppo_loss calls workers.utils.losses.kl_penalty by its module global; wrap it so that a reference value
    carrying the replay marker gives KL 0 with gradient 0 (module docstring)."""
    try:
        import verl.workers.utils.losses as L
    except Exception:                                       # noqa: BLE001  pair-mode / non-worker imports
        return
    if getattr(L.kl_penalty, "_exr1", False):
        return
    orig = L.kl_penalty

    def kl_penalty(logprob, ref_logprob, kl_penalty):       # noqa: A002  the original's argument names
        rep = ref_logprob > 0.5 * REPLAY_LP
        if bool(rep.any()):
            ref_logprob = torch.where(rep, logprob.detach(), ref_logprob)
        out = orig(logprob, ref_logprob, kl_penalty)
        w, _ROWW["w"] = _ROWW["w"], None                     # fcr1: the row weights the policy loss just used
        if w is not None and w.shape == out.shape:
            out = out * w.to(out.dtype)
        return out

    kl_penalty._exr1 = True
    L.kl_penalty = kl_penalty


_patch_kl()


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
