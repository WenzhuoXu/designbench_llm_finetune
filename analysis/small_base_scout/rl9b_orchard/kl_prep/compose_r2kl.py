"""Compose <impl>/configs/b1_9b.yaml as the trainer does (hydra primary config + pkg://verl.trainer.config) and print
the KL keys, the reference decision and the actor dataclass fields, for impl_r2 and impl_r2kl side by side.
No interpolation outside actor_rollout_ref.actor is resolved."""
import sys

from hydra import compose, initialize_config_dir

from verl.trainer.ppo.utils import need_reference_policy
from verl.utils.config import omega_conf_to_dataclass

for d in sys.argv[1:]:
    with initialize_config_dir(config_dir=d, version_base=None):
        c = compose(config_name="b1_9b")
    a = c.actor_rollout_ref.actor
    m = c.actor_rollout_ref.model
    lora_rank = m.get("lora", {}).get("rank", 0) or m.get("lora_rank", 0)
    ac = omega_conf_to_dataclass(a)
    print(d, "use_kl_loss", a.use_kl_loss, "kl_loss_coef", a.kl_loss_coef, "kl_loss_type", a.kl_loss_type,
          "| dataclass", ac.use_kl_loss, ac.kl_loss_coef, ac.kl_loss_type, ac.loss_agg_mode,
          "| need_reference_policy", need_reference_policy(c), "ref_in_actor", lora_rank > 0 or m.get("lora_adapter_path") is not None,
          "| use_kl_in_reward", c.algorithm.use_kl_in_reward, "bypass", c.algorithm.rollout_correction.bypass_mode,
          "| ppo_mini_batch_size", a.ppo_mini_batch_size, "lr", a.optim.lr, "loss", a.policy_loss.loss_mode,
          "adv_version", c.dopt.adv_version, "resume_mode", c.trainer.resume_mode)
