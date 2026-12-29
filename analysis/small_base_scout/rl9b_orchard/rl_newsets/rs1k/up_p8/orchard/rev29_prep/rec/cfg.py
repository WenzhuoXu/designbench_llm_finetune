"""Trainer configuration of every stage from its stored hydra config (last run)."""
import glob, os, sys, yaml, json
R = '/project/community/wxu2/dopt_b1_9b/'
def g(c, p):
    for k in p.split('.'):
        if not isinstance(c, dict) or k not in c: return None
        c = c[k]
    return c
K = ['actor_rollout_ref.model.path', 'actor_rollout_ref.model.lora_rank', 'actor_rollout_ref.model.lora_alpha', 'actor_rollout_ref.model.lora.rank', 'actor_rollout_ref.model.lora.alpha', 'actor_rollout_ref.model.lora.merge', 'actor_rollout_ref.model.lora_adapter_path',
     'actor_rollout_ref.actor.optim.lr', 'actor_rollout_ref.actor.optim.betas', 'actor_rollout_ref.actor.optim.weight_decay', 'actor_rollout_ref.actor.optim.lr_scheduler_type', 'actor_rollout_ref.actor.optim.lr_warmup_steps', 'actor_rollout_ref.actor.optim.warmup_style',
     'actor_rollout_ref.actor.grad_clip', 'actor_rollout_ref.actor.policy_loss_config.loss_mode', 'actor_rollout_ref.actor.policy_loss_config.loss_agg_mode', 'actor_rollout_ref.actor.loss_agg_mode', 'actor_rollout_ref.actor.use_kl_loss', 'actor_rollout_ref.actor.kl_loss_coef', 'actor_rollout_ref.actor.kl_loss_type', 'actor_rollout_ref.actor.ppo_epochs',
     'actor_rollout_ref.actor.ppo_mini_batch_size', 'actor_rollout_ref.actor.clip_ratio', 'actor_rollout_ref.rollout.temperature', 'actor_rollout_ref.rollout.top_p', 'algorithm.adv_estimator', 'algorithm.rollout_correction.rollout_is', 'algorithm.gamma', 'algorithm.lam', 'data.train_batch_size', 'actor_rollout_ref.rollout.n', 'trainer.total_training_steps']
out = {}
for s in sys.argv[1:]:
    cs = sorted(glob.glob(R + s + '/outputs/**/.hydra/config.yaml', recursive=True), key=os.path.getmtime)
    if not cs:
        print('##', s, 'no hydra config'); continue
    c = yaml.safe_load(open(cs[-1]))
    d = {k: g(c, k) for k in K}
    print('##', s, len(cs), cs[-1][len(R):])
    print('  ', '; '.join('%s=%s' % ('.'.join(k.split('.')[-2:]), str(v).replace(R, '')) for k, v in d.items() if v is not None))
    print('   dopt', json.dumps(c.get('dopt'), default=str)[:1500])
    print('   data', {k: v for k, v in (c.get('data') or {}).items() if 'dopt' in k})
    out[s] = c
json.dump(out, open(R + 'rev29_prep/rec/cfg.json', 'w'), default=str)
