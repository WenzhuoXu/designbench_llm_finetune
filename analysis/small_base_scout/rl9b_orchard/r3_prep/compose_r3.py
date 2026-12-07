"""Compose impl_r3/configs/b1_9b.yaml as the trainer does (hydra primary config + pkg://verl.trainer.config), print the
keys r3 changes next to impl_r2's, and build veRL's ActorConfig dataclass from the actor section (the conversion the
worker does), so an unknown key fails here. No interpolation is resolved.

  python compose_r3.py IMPL_R2_CONFIGS IMPL_R3_CONFIGS"""
import sys

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

for d in sys.argv[1:]:
    with initialize_config_dir(config_dir=d, version_base=None):
        c = compose(config_name="b1_9b")
    a = c.actor_rollout_ref.actor
    print(d, "ppo_mini_batch_size", a.ppo_mini_batch_size, "n", c.actor_rollout_ref.rollout.n,
          "train_batch_size", c.data.train_batch_size, "lr", a.optim.lr, "betas", list(a.optim.betas),
          "clip_grad", a.optim.clip_grad, "loss", a.policy_loss.loss_mode, "agg", a.loss_agg_mode,
          "bypass", c.algorithm.rollout_correction.bypass_mode, "calculate_entropy", a.get("calculate_entropy"),
          "entropy_coeff", a.entropy_coeff, "use_kl_loss", a.use_kl_loss, "adv_version", c.dopt.adv_version,
          "epochs", a.ppo_epochs, "calculate_log_probs", c.actor_rollout_ref.rollout.get("calculate_log_probs"))
    try:
        from verl.utils.config import omega_conf_to_dataclass
        ac = omega_conf_to_dataclass(a)
        print("  ActorConfig ok:", type(ac).__name__, "calculate_entropy", getattr(ac, "calculate_entropy", "absent"),
              "ppo_mini_batch_size", ac.ppo_mini_batch_size)
    except Exception as e:                                   # noqa: BLE001
        print("  ActorConfig conversion:", repr(e)[:400])
