"""Compose impl_pair/configs/b1_9b.yaml with the pair phase's command-line overrides (scripts/b1_stage_9b.sh run_phase
pair), print the keys the pair path reads, build veRL's ActorConfig and optimizer config from the actor section (the
worker's conversion), and the lr schedule the engine builds from them for the first steps. No interpolation is resolved.

  python compose_pair.py IMPL_PAIR_CONFIGS"""
import sys

from hydra import compose, initialize_config_dir

d = sys.argv[1]
ov = ["dopt.mode=pair", "actor_rollout_ref.actor.optim.lr=1e-5", "actor_rollout_ref.actor.optim.lr_warmup_steps=-1",
      f"dopt.pair_dr_floor={d}/pair_floor_9b.json"]
with initialize_config_dir(config_dir=d, version_base=None):
    c = compose(config_name="b1_9b", overrides=ov)
a, m, o = c.actor_rollout_ref.actor, c.actor_rollout_ref.model, c.actor_rollout_ref.actor.optim
print("dopt", {k: c.dopt[k] for k in ("mode", "pair_dr_floor", "pair_margin_scale", "pair_nll_weight", "pairs_per_step",
                                      "pair_temperature", "first_batch")})
print("optim lr", o.lr, "warmup_steps", o.lr_warmup_steps, "warmup_ratio", o.lr_warmup_steps_ratio, "scheduler",
      o.get("lr_scheduler_type"), "betas", list(o.betas), "clip_grad", o.clip_grad, "weight_decay", o.get("weight_decay"))
print("model lora_rank", m.lora_rank, "lora_alpha", m.lora_alpha, "adapter_path", m.lora_adapter_path, "external_lib",
      m.external_lib, "merge", m.lora.merge)
print("actor loss", a.policy_loss.loss_mode, "agg", a.loss_agg_mode, "entropy_coeff", a.entropy_coeff, "use_kl_loss",
      a.use_kl_loss, "use_reference_policy needs", c.algorithm.get("use_kl_in_reward"), "rollout T",
      c.actor_rollout_ref.rollout.temperature)
try:
    from verl.utils.config import omega_conf_to_dataclass
    ac = omega_conf_to_dataclass(a)
    print("ActorConfig ok:", type(ac).__name__, "optim", type(ac.optim).__name__, "lr", ac.optim.lr,
          "warmup", ac.optim.lr_warmup_steps, ac.optim.lr_warmup_steps_ratio)
except Exception as e:                                       # noqa: BLE001
    print("ActorConfig conversion:", repr(e)[:400])
try:                                                         # the scheduler veRL builds (constant with warm-up)
    import torch
    from verl.utils.torch_functional import get_constant_schedule_with_warmup
    p = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.AdamW([p], lr=float(o.lr))
    total = int(c.trainer.total_training_steps)
    warm = int(o.lr_warmup_steps) if int(o.lr_warmup_steps) > 0 else int(float(o.lr_warmup_steps_ratio) * total)
    sch = get_constant_schedule_with_warmup(optimizer=opt, num_warmup_steps=warm)
    lrs = []
    for _ in range(4):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step()
        sch.step()
    print("warm-up steps", warm, "lr at optimizer steps 1-4", lrs)
except Exception as e:                                       # noqa: BLE001
    print("scheduler:", repr(e)[:400])
