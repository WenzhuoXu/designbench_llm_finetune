"""sgo1 (path stage 13, 12-22; STAGE13_GEMINI_v2.md 3.4-3.5 with the coordinator gate, amendments 1-3): loss "dopt_sgo" and the
student's </think> probability.

Scope: method and data only. Imported in every trainer worker through actor_rollout_ref.model.external_lib
[dopt_rl.losses, dopt_rl.losses_sgo] (impl_mfr1's losses.py is imported first and keeps its kl_penalty wrapper, which
multiplies the per-token KL by the row weights handed over in _ROWW).

1. Stop log-prob (SGO1_BUILD.md item 7). The fused LM-head kernel (verl/models/transformers/qwen3_5.py
   forward_with_triton_backend) returns log pi(y_t) only. The wrapped forward also returns
       stop_log_probs_t = l_stop - l_y + log pi(y_t) = log pi(</think> | context_t),   l = h_t . W (fp32),
   which is exact in value and gradient (d/dh: W_stop - E_pi[W]). FSDPEngine.prepare_model_outputs is wrapped so that the
   value takes the path log_probs take (gather over the sequence-parallel group, unpad, nested) and enters model_output
   as "stop_log_probs": the inference passes (old, reference) return it as a TransferQueue field, and in the update the
   loss reads it (ppo_loss hands the policy loss only log_prob; the wrapped no_padding_2_padding converts the stashed
   value with the same micro-batch and stashes the micro-batch's extra sgo fields).
2. Loss dopt_sgo. The trainer (trainer_sgo.py) writes per response token
       advantages     A_t   coefficient on log pi(y_t)                (OPD answer + OPD think + the u-term, x N)
       sgo_b          B_t   coefficient on log(1 - p_stop_t)          (OPD think tokens: -c_t, x N)
       sgo_stopw      S_t   weight of Bern-KL(p_stop_t || p_ref_stop_t) (think positions and </think>, x N)
       ref_stop_lp          log p_ref_stop_t (adapter-off pass)
       rollout_is_weights   per-token KL weight (target rows beta_KL / Z_tgt, anchors beta_anc / Z_f, x N)
   and the loss per token is
       -A_t log pi(y_t) - B_t log(1 - p_t) + S_t [p_t log(p_t / q_t) + (1 - p_t) log((1 - p_t) / (1 - q_t))]
   (p_t = p_stop of the actor, q_t = of the reference) plus veRL's KL term (kl_loss_coef 1, low_var_kl, times the KL
   weight). N = the update's response tokens: veRL's token-mean divides by N, so the sums are the spec's sums.
   With the think coefficient c_t on log pi^cont = log pi(y_t) - log(1 - p_t), A_t holds c_t and B_t = -c_t, so the
   </think> logit enters only through S_t (no teacher gradient on the stop decision).
"""
from __future__ import annotations

from typing import Any, Optional

import torch

import verl.utils.torch_functional as verl_F
from verl.trainer.ppo.core_algos import agg_loss, register_policy_loss

from dopt_rl import losses as L0          # impl_mfr1's losses: _ROWW, kl_penalty wrapper, _mini_batch_index

import os
STOP_ID = int(os.environ.get("DOPT_SGO_STOP_ID", "-1"))   # '</think>' id; the launcher sets it from the tokenizer
EXTRA = ("sgo_b", "sgo_stopw", "ref_stop_lp")
_ST: dict = {"raw": None, "nested": None, "pad": None, "extra": None}


def _stop_from_hidden(hidden: torch.Tensor, weight: torch.Tensor, labels: torch.Tensor, log_probs: torch.Tensor,
                      temperature=1.0):
    """log p(</think>) per position from the final hidden states, the LM-head weight, the labels and log pi(labels), at
    the temperature of log pi (logits / T): (l_stop - l_y) / T + log pi(y)."""
    h = hidden.reshape(-1, hidden.shape[-1]).float()
    lab = labels.reshape(-1)
    w_stop = weight[STOP_ID].float()
    d = h @ w_stop - (h * weight[lab].float()).sum(-1)
    if torch.is_tensor(temperature):
        t = temperature.reshape(-1).float()
        d = d / (t if t.numel() == d.numel() else t[0])
    elif float(temperature) != 1.0:
        d = d / float(temperature)
    return d.reshape(log_probs.shape).to(log_probs.dtype) + log_probs


def _patch_forward():
    try:
        import verl.models.transformers.qwen3_5 as Q
    except Exception:                                       # noqa: BLE001  non-worker imports
        return
    if getattr(Q.forward_with_triton_backend, "_sgo1", False) or STOP_ID < 0:
        return
    from torch.distributed.tensor import DTensor
    from verl.utils.ulysses import get_ulysses_sequence_parallel_world_size, ulysses_pad_and_slice_inputs

    def forward_with_triton_backend(self, input_ids=None, labels=None, temperature: float = 1.0, shift_labels=None,
                                    cu_seqlens=None, cu_seqlens_cpu=None, **kwargs):
        """qwen3_5.forward_with_triton_backend (veRL 4f8f090a) + the stop log-prob (module docstring item 1)."""
        from verl.utils.kernel.linear_cross_entropy import linear_cross_entropy
        if cu_seqlens is not None:
            kwargs["cu_seqlens"] = cu_seqlens
        if cu_seqlens_cpu is not None:
            kwargs["cu_seqlens_cpu"] = cu_seqlens_cpu
        outputs = self.model(input_ids, **kwargs)
        hidden_states = outputs[0]
        if shift_labels is not None:
            rolled_labels = shift_labels
        elif labels is not None:
            rolled_labels = torch.roll(labels, shifts=-1, dims=-1)
        elif input_ids is not None:
            rolled_labels = torch.roll(input_ids, shifts=-1, dims=-1)
        else:
            raise RuntimeError("To use forward_with_triton_backend, either labels or input_ids must be provided.")
        sp = get_ulysses_sequence_parallel_world_size()
        if shift_labels is None and sp > 1:
            rolled_labels, _, _ = ulysses_pad_and_slice_inputs(rolled_labels, position_ids_rmpad=None, sp_size=sp)
        vocab_weights = self.lm_head.weight
        hidden_states = hidden_states.to(vocab_weights.dtype)
        if isinstance(vocab_weights, DTensor):
            vocab_weights = vocab_weights.full_tensor()
        log_probs, entropy = linear_cross_entropy(hidden_states, vocab_weights, rolled_labels, temperature, "none")
        _ST["raw"] = _stop_from_hidden(hidden_states, vocab_weights, rolled_labels, log_probs, temperature)
        return Q.Qwen3_5CausalLMOutputForPPO(log_probs=log_probs, entropy=entropy, hidden_states=outputs.hidden_states)

    forward_with_triton_backend._sgo1 = True
    Q.forward_with_triton_backend = forward_with_triton_backend


def _patch_outputs():
    try:
        from verl.workers.engine.fsdp import transformer_impl as T
    except Exception:                                       # noqa: BLE001
        return
    for name in dir(T):
        c = getattr(T, name)
        if (isinstance(c, type) and "prepare_model_outputs" in c.__dict__
                and not getattr(c.__dict__["prepare_model_outputs"], "_sgo1", False)):
            _wrap_outputs(c)


def _wrap_outputs(cls):
    orig = cls.prepare_model_outputs

    def prepare_model_outputs(self, output, output_args, micro_batch, logits_processor_func):
        out = orig(self, output, output_args, micro_batch, logits_processor_func)
        raw, _ST["raw"] = _ST["raw"], None
        if raw is None or "log_probs" not in out:
            return out
        v = raw.squeeze(0)
        v = self._gather_and_unpad_packed(v, output_args["pad_size"])
        v = torch.nested.nested_tensor_from_jagged(v, micro_batch["input_ids"].offsets())
        out["stop_log_probs"] = v
        _ST["nested"] = (out["log_probs"], v) if torch.is_grad_enabled() else None   # the update reads it (loss)
        return out

    prepare_model_outputs._sgo1 = True
    cls.prepare_model_outputs = prepare_model_outputs


def _patch_padding():
    try:
        import verl.workers.utils.losses as WL
    except Exception:                                       # noqa: BLE001
        return
    if getattr(WL.no_padding_2_padding, "_sgo1", False):
        return
    orig = WL.no_padding_2_padding

    def no_padding_2_padding(x, data, *a, **kw):
        out = orig(x, data, *a, **kw)
        nest = _ST.get("nested")
        if nest is not None:                               # ppo_loss's first call: model_output["log_probs"]
            assert x.shape == nest[0].shape if not x.is_nested else x.values().shape == nest[0].values().shape
            _ST["nested"] = None
            _ST["pad"] = orig(nest[1], data, *a, **kw)
            ex = {}
            try:
                have = [k for k in EXTRA if k in data.keys()]
                if have:
                    td = data.select(*have).to_padded_tensor()
                    ex = {k: td[k] for k in have}
            except Exception:                               # noqa: BLE001  the loss asserts what it needs
                ex = {}
            _ST["extra"] = ex
        return out

    no_padding_2_padding._sgo1 = True
    WL.no_padding_2_padding = no_padding_2_padding


_patch_forward()
_patch_outputs()
_patch_padding()


def _log1mexp(x: torch.Tensor) -> torch.Tensor:
    """log(1 - exp(x)) for x <= 0, stable."""
    x = torch.clamp(x, max=-1e-7)
    return torch.where(x > -0.6931, torch.log(-torch.expm1(x)), torch.log1p(-torch.exp(x)))


@register_policy_loss("dopt_sgo")
def compute_policy_loss_dopt_sgo(
    old_log_prob: torch.Tensor,
    log_prob: torch.Tensor,
    advantages: torch.Tensor,
    response_mask: torch.Tensor,
    loss_agg_mode: str = "token-mean",
    config: Optional[Any] = None,
    rollout_is_weights: Optional[torch.Tensor] = None,
    **kwargs,
):
    """sgo1: module docstring item 2."""
    assert config is not None
    stop, ex = _ST.get("pad"), _ST.get("extra") or {}
    _ST["pad"], _ST["extra"] = None, None
    assert stop is not None and stop.shape == log_prob.shape, "sgo1: stop log-probs missing in the update"
    assert all(k in ex and ex[k].shape == log_prob.shape for k in EXTRA), f"sgo1: fields {sorted(ex)} in the update"
    b = ex["sgo_b"].to(log_prob.dtype)
    sw = ex["sgo_stopw"].to(log_prob.dtype)
    q = torch.clamp(ex["ref_stop_lp"].to(torch.float32), max=0.0)
    s = torch.clamp(stop.float(), max=0.0)
    log1m_p = _log1mexp(s)
    p = torch.exp(s)
    log1m_q = _log1mexp(q)
    bern = p * (s - q) + (1.0 - p) * (log1m_p - log1m_q)
    pg = -log_prob * advantages - b * log1m_p.to(log_prob.dtype) + sw * bern.to(log_prob.dtype)
    m = response_mask.bool()
    pg = torch.where(m, pg, torch.zeros_like(pg))
    w = rollout_is_weights.to(log_prob.dtype) if (rollout_is_weights is not None
                                                   and rollout_is_weights.shape == log_prob.shape) else None
    L0._ROWW["w"] = w                                       # KL x per-token weight (losses.py kl_penalty wrapper)
    pg_loss = agg_loss(loss_mat=pg, loss_mask=response_mask, loss_agg_mode=loss_agg_mode, **config.global_batch_info)
    metrics = {}
    try:
        with torch.no_grad():
            d = torch.clamp((old_log_prob - log_prob).float(), min=-20.0, max=20.0)
            i = L0._mini_batch_index(config)
            metrics = {"actor/ppo_kl": verl_F.masked_mean(d, m).item(),
                       "actor/sgo_stop_p": verl_F.masked_mean(p, m & (sw > 0)).item() if bool((m & (sw > 0)).any()) else 0.0,
                       "actor/sgo_stop_bernkl": verl_F.masked_mean(bern, m & (sw > 0)).item()
                       if bool((m & (sw > 0)).any()) else 0.0}
            metrics[f"actor/ppo_kl_mb{i}"] = metrics["actor/ppo_kl"]
    except Exception:                                       # noqa: BLE001  a metric must never stop the step
        metrics = {}
    return pg_loss, metrics
