"""KL per term on toy tensors: loss and gradient of dopt_diag1 equal dopt_mpr1's; the recorded terms add up to the KL loss; both configs compose."""
import json, os, sys, types
os.makedirs(os.environ["DOPT_B1_RUN"], exist_ok=True)
json.dump({"update": 7}, open(os.environ["DOPT_B1_RUN"] + "/update_mark.json", "w"))
import torch
import dopt_rl.losses_diag1 as LD
from dopt_rl import losses_sgo as LS, sampler_true as ST
from verl.trainer.ppo.core_algos import agg_loss, get_policy_loss_fn
import verl.workers.utils.losses as VL
torch.manual_seed(0)
B, T = 12, 40
mask = (torch.arange(T)[None] < torch.randint(10, T, (B, 1))).float()
fam = [-3.] * 5 + [-5.] + [.1, .1, .2, .3, .3, .4]
mark = torch.tensor(fam)[:, None] * mask
ref, lp0 = -torch.rand(B, T) * 2, -torch.rand(B, T) * 2
adv = torch.where(mark < -.5, torch.randn(B, 1).expand(B, T), torch.zeros(B, T)) * mask
W = torch.where(mark > 0, 1.5, 0.0) * mask + torch.where(mark < -.5, float(sys.argv[1]), 0.0) * mask
cfg = types.SimpleNamespace(global_batch_info={"dp_size": 1, "batch_num_tokens": float(mask.sum())})
res = {}
p = os.environ["DOPT_B1_RUN"] + "/kl_terms.jsonl"
if os.path.exists(p): os.remove(p)
for name in ("dopt_mpr1", "dopt_diag1"):
    lp = lp0.clone().requires_grad_(True)
    LS._ST["extra"], LS._ST["pad"] = {"sgo_b": mark.float()}, lp0.clone() - .01
    pg, _ = get_policy_loss_fn(name)(old_log_prob=lp0, log_prob=lp, advantages=adv, response_mask=mask, loss_agg_mode="token-mean", config=cfg, rollout_is_weights=W)
    kl = agg_loss(loss_mat=VL.kl_penalty(logprob=lp, ref_logprob=ref, kl_penalty="low_var_kl"), loss_mask=mask, loss_agg_mode="token-mean", **cfg.global_batch_info)
    (pg + kl).backward()
    res[name] = (pg.item(), kl.item(), lp.grad.clone())
a, b = res["dopt_mpr1"], res["dopt_diag1"]
print("pg", a[0], b[0], "kl", a[1], b[1], "grad equal", torch.equal(a[2], b[2]))
R = [json.loads(l) for l in open(p)]
print("lines", len(R), json.dumps(R[-1]))
s = sum(v[2] for v in R[-1]["terms"].values()) / float(mask.sum())
d = (ref - lp0).clamp(-20, 20); raw = (d.exp() - d - 1)
print("terms sum / N", s, "kl loss", b[1], "paid per token", R[-1]["terms"]["paid"][1] / R[-1]["terms"]["paid"][0], float(raw[(mark < -.5)].mean()))
assert torch.equal(a[2], b[2]) and a[:2] == b[:2] and abs(s - b[1]) < 1e-6 and [r["terms"] for r in R if r["update"] != 7] == []
