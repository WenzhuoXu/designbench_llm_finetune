"""Compose impl_r3h/configs/b1_9b.yaml as the trainer does (hydra primary config + pkg://verl.trainer.config), print the
keys r3h changes next to impl_r3's, build veRL's ActorConfig dataclass from the actor section (the conversion the worker
does, so an unknown key fails here), read the agent-loop yaml, and print what V1 derives from the composed config
(need_reference_policy, ref_in_actor rule). No interpolation is resolved.

  python compose_r3h.py IMPL_R3_CONFIGS IMPL_R3H_CONFIGS"""
import sys

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

for d in sys.argv[1:]:
    with initialize_config_dir(config_dir=d, version_base=None):
        c = compose(config_name="b1_9b")
    a = c.actor_rollout_ref.actor
    print(d)
    print("  ppo_mini_batch_size", a.ppo_mini_batch_size, "n", c.actor_rollout_ref.rollout.n,
          "train_batch_size", c.data.train_batch_size, "lr", a.optim.lr, "warmup", a.optim.lr_warmup_steps,
          "sched", a.optim.lr_scheduler_type, "betas", list(a.optim.betas), "clip_grad", a.optim.clip_grad)
    print("  loss", a.policy_loss.loss_mode, "agg", a.loss_agg_mode, "use_kl_loss", a.use_kl_loss,
          "kl_loss_coef", a.get("kl_loss_coef"), "kl_loss_type", a.get("kl_loss_type"),
          "bypass", c.algorithm.rollout_correction.bypass_mode, "calculate_entropy", a.get("calculate_entropy"),
          "entropy_coeff", a.entropy_coeff, "epochs", a.ppo_epochs, "gamma", c.algorithm.gamma,
          "use_kl_in_reward", c.algorithm.use_kl_in_reward)
    print("  dopt", OmegaConf.to_container(c.dopt, resolve=False).get("adv_version"),
          "dopt_k_calls", c.data.get("dopt_k_calls"), "fix/lrn/per", c.data.get("dopt_fix_slots"),
          c.data.get("dopt_lrn_slots"), c.data.get("dopt_fix_per_stratum"),
          "lora_rank", c.actor_rollout_ref.model.lora_rank, "alpha", c.actor_rollout_ref.model.lora_alpha,
          "max_num_seqs", c.actor_rollout_ref.rollout.max_num_seqs)
    al = OmegaConf.load(d + "/agent_loops_9b.yaml")
    print("  agent loop", [{k: v for k, v in x.items() if k in ("name", "k_calls", "k_dec_max", "presence_penalty")}
                           for x in OmegaConf.to_container(al, resolve=False)])
    try:
        from verl.trainer.ppo.utils import need_reference_policy
        print("  need_reference_policy", need_reference_policy(c),
              "ref_in_actor (lora_rank > 0)", int(c.actor_rollout_ref.model.get("lora_rank", 0)) > 0)
    except Exception as e:                                   # noqa: BLE001
        print("  need_reference_policy:", repr(e)[:300])
    try:
        from verl.utils.config import omega_conf_to_dataclass
        ac = omega_conf_to_dataclass(a)
        print("  ActorConfig ok:", type(ac).__name__, "loss_agg_mode", ac.loss_agg_mode, "use_kl_loss", ac.use_kl_loss,
              "kl_loss_coef", ac.kl_loss_coef, "kl_loss_type", ac.kl_loss_type, "ppo_mini_batch_size",
              ac.ppo_mini_batch_size)
    except Exception as e:                                   # noqa: BLE001
        print("  ActorConfig conversion:", repr(e)[:400])
