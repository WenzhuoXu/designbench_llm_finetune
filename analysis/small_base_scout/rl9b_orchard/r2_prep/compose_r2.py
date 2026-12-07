"""Compose impl_r2/configs/b1_9b.yaml as the trainer does (hydra primary config + pkg://verl.trainer.config) and print
the keys run2 changes, next to run1's impl/configs/b1_9b.yaml. No interpolation is resolved."""
import sys

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

for d in sys.argv[1:]:
    with initialize_config_dir(config_dir=d, version_base=None):
        c = compose(config_name="b1_9b")
    a = c.actor_rollout_ref.actor
    print(d, "ppo_mini_batch_size", a.ppo_mini_batch_size, "n", c.actor_rollout_ref.rollout.n,
          "lr", a.optim.lr, "betas", list(a.optim.betas), "warmup", a.optim.lr_warmup_steps, "clip_grad", a.optim.clip_grad,
          "grad_clip", a.grad_clip, "alpha", c.actor_rollout_ref.model.lora_alpha, "r", c.actor_rollout_ref.model.lora_rank,
          "dyn_bsz", a.use_dynamic_bsz, "loss", a.policy_loss.loss_mode, "bypass", c.algorithm.rollout_correction.bypass_mode,
          "adv_version", c.dopt.adv_version, "epochs", a.ppo_epochs)
