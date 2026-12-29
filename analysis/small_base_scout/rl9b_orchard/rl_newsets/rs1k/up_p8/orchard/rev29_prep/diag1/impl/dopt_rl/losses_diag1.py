"""diag1 (review 12-29, Job 1): losses_mpr1.py's loss, called unchanged, with the KL recorded per term.

The trainer (trainer_diag1.py) marks anchor rows in `sgo_b` with a fraction in (0, .5): .1 T2pub, .2 T3, .3 T4, .4 T1pub. losses_mpr1.py reads a mark
above .5 (off-policy row) or below -.5 (own reply), so these rows stay anchor rows there. After the update <run>/kl_terms.jsonl holds one line per
micro-batch (rank 0; one data-parallel group): per term the token count, the sum of the unweighted per-token KL (low_var_kl to the start model) and the
sum of KL x weight.
"""
from __future__ import annotations

import json
import os

import torch

from verl.trainer.ppo.core_algos import register_policy_loss

from dopt_rl import losses as L0
from dopt_rl import losses_mpr1 as L1
from dopt_rl import losses_sgo as LS

TERMS = {"paid": None, "T2pub": 0.1, "T3": 0.2, "T4": 0.3, "T1pub_imp": 0.4}
_M: dict = {"mark": None, "mask": None}


@register_policy_loss("dopt_diag1")
def compute_policy_loss_dopt_diag1(*args, **kwargs):
    ex = LS._ST.get("extra") or {}
    _M["mark"], _M["mask"] = ex.get("sgo_b"), kwargs["response_mask"].bool()
    return L1.compute_policy_loss_dopt_mpr1(*args, **kwargs)


def _record(raw: torch.Tensor, w) -> None:
    mark, mask = _M["mark"], _M["mask"]
    _M["mark"] = _M["mask"] = None
    if mark is None or mask is None or not torch.is_tensor(raw) or raw.shape != mark.shape:
        return
    if torch.distributed.is_initialized() and torch.distributed.get_rank() != 0:
        return
    raw, mark = raw.detach().double(), mark.detach().double()
    out = {}
    for t, v in TERMS.items():
        sel = mask & ((mark < -0.5) if v is None else ((mark - v).abs() < 0.04))
        n = int(sel.sum())
        if n:
            out[t] = [n, float(raw[sel].sum()), float((raw * w.double())[sel].sum()) if w is not None else 0.0]
    with open(os.path.join(os.environ["DOPT_B1_RUN"], "kl_terms.jsonl"), "a") as f:
        f.write(json.dumps({"update": L0._update_mark(), "terms": out}) + "\n")


def _patch():
    try:
        import verl.workers.utils.losses as L
    except Exception:                                       # noqa: BLE001  non-worker imports
        return
    if getattr(L.kl_penalty, "_diag1", False):
        return
    inner = L.kl_penalty                                    # losses.py's wrapper: KL x the weights the policy loss handed over

    def kl_penalty(logprob, ref_logprob, kl_penalty):       # noqa: A002  the original's argument names
        w = L0._ROWW["w"]
        try:
            with torch.no_grad():
                L0._ROWW["w"] = None
                _record(inner(logprob.detach(), ref_logprob, kl_penalty), w)
        except Exception as e:                              # noqa: BLE001  a record must never stop the step
            print("diag1: KL record failed:", repr(e)[:300], flush=True)
        finally:
            L0._ROWW["w"] = w
        return inner(logprob=logprob, ref_logprob=ref_logprob, kl_penalty=kl_penalty)

    kl_penalty._exr1 = True
    kl_penalty._diag1 = True
    L.kl_penalty = kl_penalty


_patch()
