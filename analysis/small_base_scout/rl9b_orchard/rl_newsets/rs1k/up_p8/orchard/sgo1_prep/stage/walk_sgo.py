"""walk_sgo.py CONFIG_DIR CONFIG_NAME: under the trainer's Python and environment (envs/verl, the stage shell), the Hydra
config as dopt_rl.trainer_sgo composes it, the pool dataset (pool_sgo.SgoPoolDataset on data.train_files with the real
anchor pools) for three updates (80 items each, end_update with no retirement, state_dict round trip), the dopt_sgo loss
in verl's registry, the trainer module, the teacher client from the environment, and the teacher servers' vLLM flags
through vLLM's own argument parser."""
import collections
import json
import os
import sys

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

cdir, name = sys.argv[1], sys.argv[2]
with initialize_config_dir(config_dir=cdir, version_base=None):
    cfg = compose(config_name=name, overrides=["trainer.total_training_steps=100000"])
OmegaConf.resolve(cfg)
a = cfg.actor_rollout_ref
print("config: dopt", OmegaConf.to_container(cfg.dopt))
print("        data", {k: cfg.data.get(k) for k in ("train_files", "train_batch_size", "dopt_anchor_pool", "dopt_t3_anchor_pool",
                                                   "dopt_virtual_len", "max_prompt_length", "max_response_length")},
      "custom_cls", OmegaConf.to_container(cfg.data.get("custom_cls")))
print("        actor: model", a.model.path, "lora", a.model.lora_rank, a.model.lora_alpha, "external_lib", a.model.external_lib,
      "| lr", a.actor.optim.lr, "betas", a.actor.optim.get("betas"), "clip", a.actor.get("grad_clip"),
      "| mini-batch", a.actor.ppo_mini_batch_size, "loss_mode", a.actor.policy_loss.get("loss_mode"),
      "kl", a.actor.get("use_kl_loss"), a.actor.get("kl_loss_coef"), "| n", a.rollout.n,
      "| bypass", a.rollout.get("bypass_mode", OmegaConf.select(cfg, "algorithm.rollout_correction.bypass_mode")),
      "| save_freq", cfg.trainer.save_freq)
from transformers import AutoTokenizer                  # noqa: E402
tok = AutoTokenizer.from_pretrained(a.model.path)
from dopt_rl.pool_sgo import SgoPoolDataset, SCHED      # noqa: E402
ds = SgoPoolDataset(cfg.data.train_files, tokenizer=tok, config=cfg.data)
print("pool dataset: len", len(ds), "entries", len(ds.entries), "| schedule", len(SCHED), dict(collections.Counter(SCHED)))
bad = collections.Counter()
for u in range(3):
    kinds, probs = collections.Counter(), collections.Counter()
    for i in range(len(SCHED)):
        it = ds[u * len(SCHED) + i]
        x = it["extra_info"]
        if x.get("anchor"):
            kinds["anchor|" + x.get("family", "?") + ("|" + x.get("phase", "") if x.get("family") == "T3" else "")] += 1
            for k in ("log", "upto", "family", "phase", "prefix_id"):
                if k not in x: bad["anchor missing " + k] += 1
        else:
            s = x.get("sgo") or {}
            kinds[f"{s.get('cell')}#{s.get('half')}"] += 1
            probs[(s.get("cell"), x.get("problem_id"))] += 1
            for k in ("log", "upto", "family", "phase", "prefix_id", "problem_id", "window", "reward_fn", "value_fn"):
                if k not in x: bad["target missing " + k] += 1
            for k in ("cell", "half", "R_T", "D_T"):
                if k not in s: bad["sgo missing " + k] += 1
            if x.get("value_fn") != "sgo1": bad["value_fn not sgo1"] += 1
            if not (float(s.get("R_T", 0)) > 0): bad["R_T <= 0"] += 1
            if not os.path.exists(x.get("log", "")): bad["log missing on disk"] += 1
    st = ds.end_update([])
    print(f"update {u}: items {dict(sorted(kinds.items()))} | max draws of one problem {max(probs.values())} | end_update {st}")
sd = ds.state_dict()
ds2 = SgoPoolDataset(cfg.data.train_files, tokenizer=tok, config=cfg.data)
ds2.load_state_dict(json.loads(json.dumps(sd)))
same = all(ds[3 * len(SCHED) + i]["extra_info"].get("prefix_id") == ds2[3 * len(SCHED) + i]["extra_info"].get("prefix_id")
           for i in range(len(SCHED)))
print("state_dict round trip (JSON): next update's draws identical:", same)
print("stats:", {k: v for k, v in ds.stats().items() if "live" in k or k.endswith("entries")})
print("item field problems:", dict(bad) or "none")
import dopt_rl.losses_sgo                                # noqa: E402,F401
from verl.trainer.ppo.core_algos import get_policy_loss_fn   # noqa: E402
print("dopt_sgo registered:", get_policy_loss_fn("dopt_sgo").__name__)
import dopt_rl.trainer_sgo as T                         # noqa: E402
print("trainer module", T.__file__, "| SgoTrainerSync", hasattr(T, "SgoTrainerSync"), "| main", hasattr(T, "main"))
from dopt_rl import teacher_worker as TW                # noqa: E402
os.environ.setdefault("DOPT_SGO_TEACHER_URLS", "http://127.0.0.1:1,http://127.0.0.1:2")
t = TW.from_env()
print("teacher client:", t.urls, "stop", t.stop_id, "think_open", t.think_open, "topk", t.topk, "conc", t.conc)
try:
    from vllm.utils.argparse_utils import FlexibleArgumentParser
except Exception:                                       # noqa: BLE001
    from vllm.utils import FlexibleArgumentParser
try:
    from vllm.entrypoints.launchers.cli_args import make_arg_parser   # vLLM 0.29 (envs/kshot)
except Exception:                                       # noqa: BLE001
    from vllm.entrypoints.openai.cli_args import make_arg_parser
p = make_arg_parser(FlexibleArgumentParser())
ns = p.parse_args(["--model", os.environ.get("DOPT_SGO_TEACHER_TOK", a.model.path), "--served-model-name", "rl9b", "--host", "127.0.0.1",
                   "--port", "1", "--dtype", "bfloat16", "--max-model-len", "131072", "--tensor-parallel-size", "2",
                   "--gpu-memory-utilization", "0.55", "--max-num-seqs", "8", "--max-num-batched-tokens", "8192",
                   "--enable-sleep-mode", "--enforce-eager", "--max-logprobs", "20", "--limit-mm-per-prompt", '{"image":0,"video":0}'])
print("teacher vLLM flags parse:", {k: getattr(ns, k, None) for k in ("enable_sleep_mode", "enforce_eager", "max_logprobs",
                                                                      "tensor_parallel_size", "gpu_memory_utilization",
                                                                      "max_num_batched_tokens", "max_num_seqs")})
sys.exit(1 if bad or not same else 0)
