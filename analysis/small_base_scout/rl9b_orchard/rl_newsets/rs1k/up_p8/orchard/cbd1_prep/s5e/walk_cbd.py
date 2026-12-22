"""walk_cbd.py CONFIG_DIR CONFIG_NAME: under the trainer's Python and environment, the Hydra config as dopt_rl.trainer
composes it, the anchor dataset (pool.DoptPrefixDataset on data.train_files with the real quota file and anchor pool),
and the cbd plan / pairs exactly as DoptTrainerSync.__init__ and _cbd_pairs read them, with every field _cbd_step_once
uses checked on every pair of every batch."""
import collections, json, os, sys
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
cdir, name = sys.argv[1], sys.argv[2]
NB = int(json.load(open(os.environ["DOPT_CBD_PLAN"]))["batches"].__len__())
with initialize_config_dir(config_dir=cdir, version_base=None):
    cfg = compose(config_name=name, overrides=[f"trainer.total_training_steps={NB}"])
OmegaConf.resolve(cfg)
d = cfg.dopt
print("config: dopt.mode", d.mode, "beta", d.cbd_beta, "think line", d.cbd_think_line, "pairs", d.cbd_pairs, "plan", d.cbd_plan)
print("        data.train_files", cfg.data.train_files, "quota", cfg.data.get("dopt_quota_file"), "anchor pool", cfg.data.get("dopt_anchor_pool"))
print("        rollout n", cfg.actor_rollout_ref.rollout.n, "kl", cfg.actor_rollout_ref.actor.get("use_kl_loss"), cfg.actor_rollout_ref.actor.get("kl_loss_coef"),
      "loss_mode", cfg.actor_rollout_ref.actor.policy_loss.get("loss_mode") if "policy_loss" in cfg.actor_rollout_ref.actor else "?",
      "model", cfg.actor_rollout_ref.model.path, "steps", cfg.trainer.total_training_steps, "save_freq", cfg.trainer.save_freq)
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(cfg.actor_rollout_ref.model.path)
from dopt_rl.pool import DoptPrefixDataset
ds = DoptPrefixDataset(cfg.data.train_files, tokenizer=tok, config=cfg.data)
print("anchor dataset: len", len(ds), "| first item keys", sorted(ds[0].keys())[:20])
# DoptTrainerSync.__init__ (cbd paragraph) and _cbd_pairs
plan = json.load(open(d.cbd_plan))
offs = []
with open(d.cbd_pairs, "rb") as f:
    off = 0
    for line in f:
        offs.append(off); off += len(line)
assert max((i for b in plan["batches"] for i in b), default=-1) < len(offs), "plan indexes past the pairs file"
bad = collections.Counter(); fam = collections.Counter(); sizes = []; L = []
with open(d.cbd_pairs, "rb") as f:
    for b in plan["batches"]:
        sizes.append(len(b))
        for i in b:
            f.seek(offs[i]); p = json.loads(f.readline())
            fam[p["family"]] += 1
            for k in ("family", "pair_id", "stream", "phase", "prompt_ids", "pos", "neg"):
                if k not in p: bad["missing " + k] += 1
            for s in ("pos", "neg"):
                sd = p[s]
                for k in ("ids", "mask", "z_len"):
                    if k not in sd: bad[f"{s} missing {k}"] += 1
                if len(sd["ids"]) != len(sd["mask"]): bad[f"{s} ids/mask length"] += 1
                if not (0 < sd["z_len"] <= len(sd["ids"])): bad[f"{s} z_len"] += 1
                if sum(sd["mask"]) == 0: bad[f"{s} all masked"] += 1
                L.append(len(p["prompt_ids"]) + len(sd["ids"]))
print("plan:", len(plan["batches"]), "batches, sizes", sorted(set(sizes)), "| pairs per family", dict(fam), "| pairs file lines", len(offs))
print("sequence length prompt+side: max", max(L), "| max_model_len", cfg.actor_rollout_ref.rollout.get("max_model_len"),
      "| data.max_prompt_length", cfg.data.get("max_prompt_length"), "max_response_length", cfg.data.get("max_response_length"))
print("pair field problems:", dict(bad) or "none")
import dopt_rl.trainer, dopt_rl.losses, dopt_rl.pairs
print("trainer module", dopt_rl.trainer.__file__, "| losses has dopt_cbd:", any("cbd" in n for n in dir(dopt_rl.losses)))
