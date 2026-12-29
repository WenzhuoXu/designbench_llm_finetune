"""compose.py CONFIG_DIR NAME: the training config resolves; prints the parts stage 18 sets."""
import sys
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
with initialize_config_dir(sys.argv[1], version_base=None):
    c = compose(sys.argv[2])
print("adapter", repr(OmegaConf.select(c, "actor_rollout_ref.model.lora_adapter_path")), "rank", c.actor_rollout_ref.model.lora_rank, "alpha", c.actor_rollout_ref.model.lora_alpha)
print("data", {k: v for k, v in OmegaConf.to_container(c.data, resolve=True).items() if "dopt" in k or "custom" in k})
print("diag", OmegaConf.to_container(c.dopt.diag), OmegaConf.to_container(c.dopt.mpr), c.actor_rollout_ref.actor.policy_loss.loss_mode, c.actor_rollout_ref.model.external_lib)
print("lr", c.actor_rollout_ref.actor.optim.lr, "n", c.actor_rollout_ref.rollout.n, "bs", c.data.train_batch_size, "path", c.actor_rollout_ref.model.path)
