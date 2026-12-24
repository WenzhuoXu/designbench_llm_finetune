"""Sampler-true log-prob of mpr1's on-policy tokens (coordinator's decision of 12-24, ATTACK_trainer_gaps.md section 7, A1).

The policy samples from  mu(v) ~ exp(z_v - pp f_v)  on the engine's kept set S (top-k 20, top-p .95), f_v = 1 when v is already in this
request's output (vLLM's presence penalty pp). Rollout side (pack): S and f come from the engine's own top-N processed log-probs (veRL
rollout.topk_log_probs, N = 24: above top-k 20, so a head that shows a removed id proves S whole, with room for ids tied at the 20th
logit); nothing is rebuilt from a rule. Trainer side (log_mu):  log mu(y) = (z_y - pp f_y) - logsumexp_{v in S} (z_v - pp f_v),
z_v = h . W_v gathered at the kept ids only, in chunks, from the final hidden states.

Field `mpr_kept`, int32 [response length, N], one row a token: id | F_USED | F_JOINED (| F_OPEN in slot 0), -1 = empty slot; a row of -1 = no engine record
(forced close, the appended </think> of a hidden stop, stored chains)."""
from __future__ import annotations

import os
import time

import numpy as np
import torch

N_SLOTS = 24
F_USED, F_JOINED, F_OPEN, ID_MASK = 1 << 24, 1 << 25, 1 << 26, (1 << 24) - 1
CHUNK = 1024
FIELD = "mpr_kept"
PP = float(os.environ.get("DOPT_MPR_PP", "nan"))           # presence penalty of the rollout (config env_vars; the agent loop checks it)
NO_VALUE = 1.0                  # log mu is <= 0: a positive entry marks a token without one


def pack(ids, xf: dict):
    """Kept rows [T, N] int32 of one request; takes the heads out of xf (they must not reach the stored extra fields)."""
    top, lp = xf.pop("response_topk_ids", None), xf.pop("response_topk_log_probs", None)
    xf.pop("response_support_complete", None)
    y = np.asarray(ids, dtype=np.int64)
    T = len(y)
    if T == 0:
        return empty(0)
    if top is None or np.asarray(top).shape != (T, N_SLOTS):
        raise RuntimeError(f"mpr1: engine heads {None if top is None else np.asarray(top).shape} for {T} tokens (rollout.topk_log_probs {N_SLOTS})")
    top, fin = np.asarray(top, dtype=np.int64), np.isfinite(np.asarray(lp))
    first = np.full(ID_MASK + 1 if max(top.max(), y.max()) >= 1 << 19 else 1 << 19, T, dtype=np.int64)
    u, i0 = np.unique(y, return_index=True)
    first[u] = i0                                           # position of an id's first use in this request's output
    t = np.arange(T)[:, None]
    out = np.where(fin, top | np.where(first[top] < t, F_USED, 0), -1)
    miss = ~((top == y[:, None]) & fin).any(1)
    for r in np.nonzero(miss)[0]:                           # a sampled id the head does not hold joins it (paper App. C)
        out[r, -1] = y[r] | (F_USED if first[y[r]] < r else 0) | F_JOINED
    out[:, 0] |= np.where(fin.all(1), F_OPEN, 0)            # no removed id in the head: S may be longer than the head
    return out.astype(np.int32)


def empty(n: int):
    return np.full((int(n), N_SLOTS), -1, dtype=np.int32)


class _Gathered(torch.autograd.Function):
    """z[n, k] = h[n] . W[ids[n, k]] in fp32, chunked in forward and backward; W is frozen."""

    @staticmethod
    def forward(ctx, h, W, ids, clock):
        ctx.save_for_backward(ids)
        ctx.W, ctx.clock, ctx.dt = W, clock, h.dtype
        t0 = _now()
        z = torch.empty(ids.shape, device=h.device, dtype=torch.float32)
        with torch.autocast(h.device.type, enabled=False):
            for a in range(0, len(ids), CHUNK):
                z[a:a + CHUNK] = torch.einsum("nd,nkd->nk", h[a:a + CHUNK].float(), W[ids[a:a + CHUNK]].float())
        clock["s"] = clock.get("s", 0.0) + _now() - t0
        return z

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, g):
        (ids,), W = ctx.saved_tensors, ctx.W
        t0 = _now()
        out = torch.empty((len(ids), W.shape[1]), device=g.device, dtype=ctx.dt)
        with torch.autocast(g.device.type, enabled=False):
            for a in range(0, len(ids), CHUNK):
                out[a:a + CHUNK] = torch.einsum("nk,nkd->nd", g[a:a + CHUNK].float(), W[ids[a:a + CHUNK]].float()).to(ctx.dt)
        ctx.clock["s"] = ctx.clock.get("s", 0.0) + _now() - t0
        return out, None, None, None


def _now():
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        torch.cuda.synchronize()
    return time.time()


def log_mu(h, W, labels, kept, pp: float, clock: dict, temperature: float = 1.0):
    """log mu(labels) per row of h [n, d]; kept [n, N] as packed, every row with the label in it."""
    ok = kept >= 0
    ids = torch.where(ok, kept & ID_MASK, torch.zeros_like(kept)).long()
    used = (ok & ((kept & F_USED) != 0)).float()
    z = _Gathered.apply(h, W, ids, clock)
    s = (z / float(temperature) - float(pp) * used).masked_fill(~ok, float("-inf"))   # vLLM: penalty, then / T (T = 1 here)
    hit = ok & (ids == labels[:, None])
    if not bool(hit.any(1).all()):
        raise RuntimeError(f"mpr1: {int((~hit.any(1)).sum())} of {len(hit)} sampled ids are not in their kept set (rows misaligned)")
    slot = hit.int().argmax(1, keepdim=True)
    return s.gather(1, slot).squeeze(1) - torch.logsumexp(s, 1)


def local_rows(kept, sel, in_off, rlen, n_local: int, rank: int):
    """(positions in this rank's slice of the packed batch, their kept rows). Response token r of row b is scored at the packed position
    in_off[b + 1] - rlen[b] - 1 + r (veRL no_padding_2_padding); the packed sequence is cut into equal slices of n_local."""
    r_off = torch.cumsum(rlen, 0)
    assert int(r_off[-1]) == len(kept) == len(sel), f"mpr1: {FIELD} rows {len(kept)}, marks {len(sel)}, response tokens {int(r_off[-1])}"
    base = torch.repeat_interleave(in_off[1:] - 1 - r_off, rlen)
    pos = base + torch.arange(len(kept), device=kept.device)
    m = sel & (kept >= 0).any(1) & (pos >= rank * n_local) & (pos < (rank + 1) * n_local)
    return pos[m] - rank * n_local, kept[m]


# ── trainer hooks (on top of losses_sgo.py's, imported before) ──────────────────────────────────────────────────────────
CLOCK: dict = {}
_K: dict = {"rows": None, "mu": None}


def _values(x):
    return x.values() if x.is_nested else x.reshape(-1, *x.shape[2:])


def install():
    """1 prepare_model_inputs: in the update pass, the on-policy tokens (sgo_b < 0) with a record and their packed positions;
    2 losses_sgo._stop_from_hidden (called by its fused forward with the hidden states and the LM-head weight): log mu at those rows;
    3 prepare_model_outputs: gathered and unpadded as log_probs is, then handed to the loss in the place of the unused stop value
      (losses_sgo._ST["pad"])."""
    from dopt_rl import losses_sgo as LS
    if getattr(LS._stop_from_hidden, "_mpr1", False):
        return
    stop0 = LS._stop_from_hidden

    def _stop_from_hidden(hidden, weight, labels, log_probs, temperature=1.0):
        rows, _K["rows"] = _K["rows"], None
        if rows is not None:
            pos, kept, n = rows
            lab, h = labels.reshape(-1), hidden.reshape(-1, hidden.shape[-1])
            assert len(h) == n == len(lab), f"mpr1: {len(h)} hidden rows, {len(lab)} labels, {n} expected"
            v = torch.full((n,), NO_VALUE, device=h.device, dtype=torch.float32)
            if len(pos):
                v = v.index_put((pos,), log_mu(h[pos], weight.detach(), lab[pos], kept, PP, CLOCK))
            _K["mu"] = v
        return stop0(hidden, weight, labels, log_probs, temperature)

    _stop_from_hidden._mpr1 = True
    LS._stop_from_hidden = _stop_from_hidden
    try:
        from verl.utils.ulysses import get_ulysses_sequence_parallel_rank
        from verl.workers.engine.fsdp import transformer_impl as T
    except Exception:                                       # noqa: BLE001  non-worker imports
        return

    def wrap(cls):
        if "prepare_model_inputs" in cls.__dict__:
            in0 = cls.prepare_model_inputs

            def prepare_model_inputs(self, micro_batch):
                out = in0(self, micro_batch)
                _K["rows"] = _K["mu"] = None
                if torch.is_grad_enabled() and FIELD in micro_batch.keys() and "sgo_b" in micro_batch.keys():
                    dev = micro_batch["input_ids"].values().device
                    off = micro_batch["input_ids"].offsets().to(dev)
                    r = micro_batch["responses"]
                    rlen = r.offsets().diff().to(dev) if r.is_nested else torch.full((len(r),), r.shape[1], device=dev)
                    n = out[1]["input_ids_rmpad_rolled"].numel()
                    rank = get_ulysses_sequence_parallel_rank() if self.use_ulysses_sp else 0
                    k, sel = _values(micro_batch[FIELD]).to(dev), _values(micro_batch["sgo_b"]).to(dev) < -0.5
                    ks = k[sel & (k >= 0).any(1)]
                    CLOCK["joined"] = int(((ks >= 0) & ((ks & F_JOINED) != 0)).any(1).sum())
                    CLOCK["open"] = int(((ks[:, 0] >= 0) & ((ks[:, 0] & F_OPEN) != 0)).sum())
                    pos, kept = local_rows(k, sel, off, rlen, n, rank)
                    _K["rows"] = (pos, kept, n)
                return out
            cls.prepare_model_inputs = prepare_model_inputs
        if "prepare_model_outputs" in cls.__dict__:
            out0 = cls.prepare_model_outputs

            def prepare_model_outputs(self, output, output_args, micro_batch, logits_processor_func):
                out = out0(self, output, output_args, micro_batch, logits_processor_func)
                mu, _K["mu"] = _K["mu"], None
                if mu is not None:
                    mu = self._gather_and_unpad_packed(mu, output_args["pad_size"])
                    LS._ST["nested"] = (out["log_probs"], torch.nested.nested_tensor_from_jagged(mu, micro_batch["input_ids"].offsets()))
                return out
            prepare_model_outputs._sgo1 = True
            cls.prepare_model_outputs = prepare_model_outputs

    for c in {getattr(T, k) for k in dir(T) if isinstance(getattr(T, k), type)}:
        if c.__module__ == T.__name__:
            wrap(c)
