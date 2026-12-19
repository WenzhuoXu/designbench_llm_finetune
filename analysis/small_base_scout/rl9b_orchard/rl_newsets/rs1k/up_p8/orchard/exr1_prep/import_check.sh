#!/bin/bash
# exr1: impl_exr1's modules import under the two pythons the stage uses (bundle: harness side; verl: trainer side), the
# new loss is registered, the KL wrapper is in place, and the yaml carries the exr1 keys. Build verification only.
W=/project/community/wxu2; R9=$W/dopt_b1_9b; I=$R9/impl_exr1; H=$R9/harness_rs1; SITE=$R9/t4d1_prep/site; KIT=$R9/t4d1_prep/kit
FPY=$W/dopt/solvers/bin/python_pinned
( source $W/dopt/solvers/env.sh; [ -f $W/dopt/solvers/env_pinned.sh ] && source $W/dopt/solvers/env_pinned.sh
  PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONPATH=$SITE:$KIT:$H:$I $FPY -c "import quadprog, fin_t4d1, dopt_rl.fin_worker, dopt_rl.t4val, dopt_rl.t3val, dopt_rl.pkval, dopt_rl.t1tree, dopt_rl.t2val, dopt_rl.harness_worker; print('bundle imports ok')" )
cd $I && PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$H:$I $W/envs/verl/bin/python -c "
import dopt_rl.losses as L, verl.workers.utils.losses as V
from verl.trainer.ppo.core_algos import get_policy_loss_fn
print('luffy', get_policy_loss_fn('dopt_gpg_luffy').__name__, 'kl wrapped', getattr(V.kl_penalty, '_exr1', False))
import torch
lp = torch.log(torch.tensor([[0.5, 0.2, 0.9]])).requires_grad_(True); ref = torch.tensor([[1e4, 1e4, 1e4]])
k = V.kl_penalty(lp, ref, 'low_var_kl'); k.sum().backward()
print('kl on marked tokens', k.tolist(), 'grad', lp.grad.tolist())
import dopt_rl.pool, dopt_rl.agent_loop, dopt_rl.trainer
from omegaconf import OmegaConf
c = OmegaConf.load('configs/b1_9b_exr1.yaml')
print('yaml', c.dopt.exr1, list(c.data.dopt_families), c.actor_rollout_ref.actor.ppo_mini_batch_size, c.actor_rollout_ref.actor.policy_loss.loss_mode, OmegaConf.to_container(c.data.dopt_cell_tree))
"
echo "rc=$?"
