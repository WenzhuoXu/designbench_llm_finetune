"""Value model V_F (PLAN_value_model_20261209.md (A) "Architecture", "Target", "Fit", "Kept current"). torch side.

One common design, one instance per family. Tokens from dopt_vm/state.py: design-variable tokens (hashed-name, kind,
7 values), constraint tokens (hashed-name, 4 values), one global token (GLOBALS + problem index embedding with <UNK> = 0
+ policy-source embedding). Encoder: Set Transformer (Lee et al. 2019, arXiv 1810.00825): ISAB blocks with 16 inducing
points, PMA pooling with one seed; arch "mean" is the fallback (same tokens, a token MLP, masked mean pooling). Two
non-negative heads (softplus), repair and improve, selected by the state's phase; the output is multiplied by
calls left / B, so the value with the budget used is 0. Output unit: the remaining S_B-weighted level gain divided by
S_fit,{F,phase} (fit.py).

Training step (shared by the fit and the per-update refresh): squared error against
  complete row  y = G / S_fit                                   (Monte Carlo: the window ended inside the log)
  TD row        y = G / S_fit + V_target(s_boot)                (n-step to the log's last state, same head)
V_target is an exponential moving average of the model (tau .995). During training the problem index is replaced by
<UNK> with probability .2, so problems outside the 50 v4 training problems of the family score through <UNK>.
"""

from __future__ import annotations

import math
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from dopt_vm.spec import (CON_F, GAIN_COLS, GLOBALS, GLOBALS_V3, HEADROOM_COL, LEVEL_COL, LOG_UTILITY_FAMILIES, N_HASH,
                          SOURCES, VAR_F)

HP = {"arch": "set", "d": 128, "heads": 4, "inducing": 16, "layers": 4, "lr": 3e-4, "lr2": 1e-4, "wd": 0.01,
      "batch": 256, "tau": 0.995, "unk_p": 0.2, "clip": 1.0}
# v4 (adopted P7): arch "mean" at d = 64 with a pool over changed design-variable tokens; one instance per family and
# phase (hp["phase"]); improve output V = k x softplus(a x h_scaled + Delta(tokens)) x calls left / B
HP_V4 = dict(HP, arch="mean", d=64, v4=True, n_glob=len(GLOBALS))


class MAB(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.att = nn.MultiheadAttention(d, h, batch_first=True)
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))

    def forward(self, q, k, kpm=None):
        h = self.ln1(q + self.att(q, k, k, key_padding_mask=kpm, need_weights=False)[0])
        return self.ln2(h + self.ff(h))


class ISAB(nn.Module):
    def __init__(self, d, h, m):
        super().__init__()
        self.I = nn.Parameter(torch.randn(1, m, d) * 0.02)
        self.mab0, self.mab1 = MAB(d, h), MAB(d, h)

    def forward(self, x, kpm):
        hI = self.mab0(self.I.expand(x.size(0), -1, -1), x, kpm)
        return self.mab1(x, hI)


class PMA(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.S = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.mab = MAB(d, h)

    def forward(self, x, kpm):
        return self.mab(self.S.expand(x.size(0), -1, -1), x, kpm)[:, 0]


class ValueNet(nn.Module):
    def __init__(self, n_prob: int = 51, arch: str = "set", d: int = 128, heads: int = 4, inducing: int = 16,
                 layers: int = 4, n_glob: int = len(GLOBALS_V3), v4: bool = False, phase: int = 1, **_):
        super().__init__()
        self.arch = arch
        self.v4, self.phase = bool(v4), int(phase)
        self.name_emb = nn.Embedding(N_HASH + 1, d, padding_idx=0)
        self.kind_emb = nn.Embedding(4, d)
        self.type_emb = nn.Embedding(3, d)
        self.var_in = nn.Linear(VAR_F, d)
        self.con_in = nn.Linear(CON_F, d)
        self.glob_in = nn.Linear(n_glob, d)
        self.prob_emb = nn.Embedding(n_prob, d)
        self.src_emb = nn.Embedding(len(SOURCES), d)
        if arch == "set":
            self.blocks = nn.ModuleList([ISAB(d, heads, inducing) for _ in range(layers)])
            self.pool = PMA(d, heads)
        else:
            self.tok = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, d))
        if self.v4:
            self.head = nn.Sequential(nn.Linear(3 * d, 2 * d), nn.GELU(), nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, 1))
            self.a = nn.Parameter(torch.tensor(1.0))
        else:
            self.head = nn.Sequential(nn.Linear(2 * d, 2 * d), nn.GELU(), nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, 2))

    def forward(self, b: Dict[str, torch.Tensor]) -> torch.Tensor:
        dev = b["g"].device
        tv = self.name_emb(b["vh"]) + self.kind_emb(b["vk"]) + self.var_in(b["vf"]) + self.type_emb.weight[0]
        tc = self.name_emb(b["ch"]) + self.con_in(b["cf"]) + self.type_emb.weight[1]
        tg = self.glob_in(b["g"]) + self.prob_emb(b["pidx"]) + self.src_emb(b["src"]) + self.type_emb.weight[2]
        x = torch.cat([tg[:, None], tv, tc], 1)
        kpm = torch.cat([torch.zeros(x.size(0), 1, dtype=torch.bool, device=dev), b["vh"] == 0, b["ch"] == 0], 1)
        if self.arch == "set":
            for blk in self.blocks:
                x = blk(x, kpm)
            pooled = self.pool(x, kpm)
            z = torch.cat([pooled, x[:, 0]], -1)
        else:
            h = self.tok(x)
            keep = (~kpm).unsqueeze(-1).to(h.dtype)
            pooled = (h * keep).sum(1) / keep.sum(1).clamp_min(1.0)
            if self.v4:
                # changed design-variable tokens: |current - incumbent| > 1e-6 in scaled value (VAR_F column 4)
                nv = b["vh"].size(1)
                chg = ((b["vh"] != 0) & (b["vf"][..., 4].abs() > 1e-6)).unsqueeze(-1).to(h.dtype)
                cpool = (h[:, 1:1 + nv] * chg).sum(1) / chg.sum(1).clamp_min(1.0)
                z = torch.cat([pooled, cpool, h[:, 0]], -1)
            else:
                z = torch.cat([pooled, h[:, 0]], -1)
        if self.v4:
            delta = self.head(z).float()[:, 0]
            if self.phase == 1:
                # h_scaled = headroom / (S_fit x k): the column as Data scaled it
                out = F.softplus(self.a * b["g"][:, HEADROOM_COL].float() + delta)
            else:
                out = F.softplus(delta)
            return out * b["g"][:, 1].float() * b["k"].float()
        out = F.softplus(self.head(z).float())
        v = out.gather(1, b["phase"].view(-1, 1))[:, 0]
        return v * b["g"][:, 1].float() * b["k"].float()   # GLOBALS[1] = calls_left / B; k = level scale (Data)


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


class Data:
    """States and rows of one family on the device (npz from extract.py, or the same arrays for a refresh).
    Gain inputs are divided by S_fit of the state's phase here, once.

    rel_scale (v3): an improve state of a family whose improve utility is linear (objective / s_P; T1-T3) carries the
    level scale k = max(1, |U(incumbent)|), U = objective / s_P signed: the remaining gain is predicted relative to the
    incumbent's level (V = k * head * calls left / B) and the gain inputs are divided by k as well. k = 1 for repair
    states and for T4 (ln-cost utility, already relative). k > 1 only where s_P is below the incumbent's objective,
    i.e. a repair start whose infeasible design #0 has a small objective (T1_Peng_IAC_Pin_3_0105: k 6.9-20.5)."""

    def __init__(self, z: Dict[str, np.ndarray], S: Dict[int, float], device, family: str = "", rel_scale: bool = False):
        t = lambda a, dt=None: torch.as_tensor(np.asarray(a), device=device) if dt is None else \
            torch.as_tensor(np.asarray(a), device=device).to(dt)
        self.vh, self.vk, self.vf = t(z["vh"], torch.long), t(z["vk"], torch.long), t(z["vf"], torch.float32)
        self.ch, self.cf = t(z["ch"], torch.long), t(z["cf"], torch.float32)
        g = t(z["g"], torch.float32).clone()
        sp = t(z["s_phase"], torch.long)
        sc = torch.where(sp == 1, torch.tensor(S[1], device=device), torch.tensor(S[0], device=device))
        k = torch.ones(len(g), device=device)
        if rel_scale and family not in LOG_UTILITY_FAMILIES:
            k = torch.where(sp == 1, torch.expm1(g[:, LEVEL_COL].abs()).clamp_min(1.0), k)
        self.k = k
        for c in GAIN_COLS:
            if c < g.shape[1]:                     # v3 npz (25 globals) carries only the v3 gain columns
                g[:, c] = g[:, c] / (sc * k)
        self.g = g
        self.s_pidx, self.s_src = t(z["s_pidx"], torch.long), t(z["s_src"], torch.long)
        self.r_state, self.r_boot = t(z["r_state"], torch.long), t(z["r_boot"], torch.long)
        self.r_phase = t(z["r_phase"], torch.long)
        self.r_complete = t(z["r_complete"], torch.bool)
        rs = torch.where(self.r_phase == 1, torch.tensor(S[1], device=device), torch.tensor(S[0], device=device))
        self.y_part = t(z["r_G"], torch.float32) / rs
        self.r_src = t(z["r_src"], torch.long)
        self.device = device

    def batch(self, sidx: torch.Tensor, phase: torch.Tensor, unk_p: float = 0.0, src: Optional[torch.Tensor] = None):
        b = {"vh": self.vh[sidx], "vk": self.vk[sidx], "vf": self.vf[sidx], "ch": self.ch[sidx], "cf": self.cf[sidx],
             "g": self.g[sidx], "pidx": self.s_pidx[sidx].clone(), "src": self.s_src[sidx] if src is None else src,
             "phase": phase, "k": self.k[sidx]}
        if unk_p > 0:
            b["pidx"][torch.rand(len(sidx), device=self.device) < unk_p] = 0
        # trim padding columns absent from the whole batch (wide families only: one host sync per batch)
        if self.vh.shape[1] <= 128:
            return b
        nv = int((b["vh"] != 0).sum(1).max().item()) if b["vh"].numel() else 0
        nc = int((b["ch"] != 0).sum(1).max().item()) if b["ch"].numel() else 0
        b["vh"], b["vk"], b["vf"] = b["vh"][:, :max(nv, 1)], b["vk"][:, :max(nv, 1)], b["vf"][:, :max(nv, 1)]
        b["ch"], b["cf"] = b["ch"][:, :max(nc, 1)], b["cf"][:, :max(nc, 1)]
        return b


class Learner:
    """Model, EMA target, optimizer; `train(data, rows, steps)` is the fit and the per-update refresh step."""

    def __init__(self, n_prob: int, hp: dict, device):
        self.hp = dict(hp)
        self.model = ValueNet(n_prob=n_prob, **hp).to(device)
        self.target = ValueNet(n_prob=n_prob, **hp).to(device)
        self.target.load_state_dict(self.model.state_dict())
        for p in self.target.parameters():
            p.requires_grad_(False)
        # cap4v: fused AdamW on CUDA only, so the trainer node can score and refresh on CPU (same update rule)
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=hp["lr"], weight_decay=hp["wd"],
                                     fused=torch.device(device).type == "cuda")
        self.device = device
        self.steps = 0

    @torch.no_grad()
    def _ema(self):
        tau = self.hp["tau"]
        tp, mp = list(self.target.parameters()), [p.detach() for p in self.model.parameters()]
        torch._foreach_mul_(tp, tau)
        torch._foreach_add_(tp, mp, alpha=1.0 - tau)

    def train(self, data: Data, rows: torch.Tensor, steps: int, lr: float, lr_end: Optional[float] = None,
              log_every: int = 500, tag: str = "", rows2: Optional[torch.Tensor] = None, share2: float = 0.5) -> list:
        """`rows2` given: each batch takes the share `share2` from `rows2` and the rest from `rows` (stage 2 and the
        refresh: half new rows, half replay; v4 stage 1: rows = Monte Carlo rows, rows2 = TD rows, share2 = p_td)."""
        self.model.train()
        hist, bs = [], self.hp["batch"]
        lr_end = lr if lr_end is None else lr_end
        for i in range(steps):
            cur = lr_end + 0.5 * (lr - lr_end) * (1 + math.cos(math.pi * i / max(1, steps)))
            for gr in self.opt.param_groups:
                gr["lr"] = cur
            if rows2 is None:
                sel = rows[torch.randint(len(rows), (bs,), device=self.device)]
            else:
                n2 = int(round(bs * share2))
                sel = torch.cat([rows[torch.randint(len(rows), (bs - n2,), device=self.device)],
                                 rows2[torch.randint(len(rows2), (n2,), device=self.device)]])
            s, ph = data.r_state[sel], data.r_phase[sel]
            with torch.no_grad():
                y = data.y_part[sel].clone()
                td = ~data.r_complete[sel]
                boot = torch.where(td, data.r_boot[sel], s)          # complete rows: any valid state, masked below
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=torch.device(self.device).type == "cuda"):
                    vb = self.target(data.batch(boot, ph)).float()
                y = y + td.float() * vb
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=torch.device(self.device).type == "cuda"):
                v = self.model(data.batch(s, ph, unk_p=self.hp["unk_p"]))
            # error in head units (divided by the level scale k; k = 1 unless Data(rel_scale=True)): one problem whose
            # reward unit is far below its levels cannot dominate the fit
            loss = (((v.float() - y) / data.k[s]) ** 2).mean()
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.hp["clip"])
            self.opt.step()
            self._ema()
            self.steps += 1
            hist.append(loss.detach())
            if log_every and (i + 1) % log_every == 0:
                print(f"[vm {tag}] step {i + 1}/{steps} loss {torch.stack(hist[-log_every:]).mean().item():.5f} lr {cur:.2e}",
                      flush=True)
        return [float(x) for x in torch.stack(hist).cpu()] if hist else []

    @torch.no_grad()
    def predict(self, data: Data, rows: torch.Tensor, chunk: int = 1024) -> np.ndarray:
        self.model.eval()
        out = []
        for i in range(0, len(rows), chunk):
            sel = rows[i:i + chunk]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out.append(self.model(data.batch(data.r_state[sel], data.r_phase[sel])).float().cpu())
        return torch.cat(out).numpy() if out else np.zeros(0, np.float32)

    @torch.no_grad()
    def predict_states(self, data: Data, sidx: torch.Tensor, phase: torch.Tensor, chunk: int = 1024) -> np.ndarray:
        """cap4v: V of the given states (indices into data's states) with the given heads, in S_fit units."""
        self.model.eval()
        out = []
        for i in range(0, len(sidx), chunk):
            with torch.autocast(data.vh.device.type, dtype=torch.bfloat16, enabled=data.vh.device.type == "cuda"):
                out.append(self.model(data.batch(sidx[i:i + chunk], phase[i:i + chunk])).float().cpu())
        return torch.cat(out).numpy() if out else np.zeros(0, np.float32)

    def save(self, path: str, extra: dict) -> None:
        torch.save({"hp": self.hp, "model": self.model.state_dict(), "target": self.target.state_dict(),
                    "opt": self.opt.state_dict(), "steps": self.steps, **extra}, path)

    @classmethod
    def load(cls, path: str, device) -> "Learner":
        ck = torch.load(path, map_location=device, weights_only=False)
        ln = cls(ck["n_prob"], ck["hp"], device)
        ln.model.load_state_dict(ck["model"])
        ln.target.load_state_dict(ck["target"])
        ln.opt.load_state_dict(ck["opt"])
        ln.steps = ck["steps"]
        ln.meta = {k: v for k, v in ck.items() if k not in ("model", "target", "opt")}
        return ln
