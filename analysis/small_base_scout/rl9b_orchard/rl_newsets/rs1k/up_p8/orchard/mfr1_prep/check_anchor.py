"""mfr1 build check (CPU): 4 T2pub|anchor draws of the installed pool opened by the harness worker exactly as
agent_loop.py's anchor branch opens them (op hello, op open, op close; no decide, no simulator call).
Step 1 (veRL python): check_anchor.py draw IMPL POOL QUOTAS SEED ANCHOR OUT_JSONL -> the harness requests.
Step 2: the requests piped into `$DOPT_PYTHON -m dopt_rl.harness_worker --tokenizer START_MODEL`."""
import json
import os
import sys
import yaml


def draw(impl, poolf, quotas, seed, anchor, out):
    from omegaconf import OmegaConf
    os.environ.update(DOPT_B1_POOL=os.path.dirname(poolf), DOPT_PKB1_QUOTAS=quotas, DOPT_MFR1_ARCH_SEED=seed,
                      DOPT_MFR1_ANCHOR_POOL=anchor)
    y = yaml.safe_load(open(os.path.join(impl, "configs", "b1_9b_mfr1.yaml")))
    cfg = OmegaConf.create({"data": y["data"]})
    OmegaConf.resolve(cfg)
    from dopt_rl.pool import DoptPrefixDataset
    ds = DoptPrefixDataset([poolf], tokenizer=None, config=cfg.data)
    meta = {"kind": "llm", "actor_id": "b1_learner", "model": "b1_learner", "checkpoint": "global_step_0",
            "sampling": {}, "answer_cap": 1024, "max_model_len": 131072, "think_mode": "forced_close_kshot3_single_request",
            "close_text": "", "render": "apply_chat_template", "chat_template_kwargs": {}}
    with open(out, "w") as f:
        f.write(json.dumps({"id": 0, "op": "hello"}) + "\n")
        for q in range(4):
            info = ds._draw_anchor()["extra_info"]
            f.write(json.dumps({"id": q + 1, "op": "open", "key": f"a{q}", "info": info, "meta": meta, "k_calls": 2,
                                "k_dec_max": 3, "answer_cap": 1024}) + "\n")
            f.write(json.dumps({"id": 100 + q, "op": "close", "key": f"a{q}"}) + "\n")
    print("requests written", out)


def show(path):
    for l in open(path):
        m = json.loads(l)
        r = m.get("res") or {}
        nxt = r.get("next") or {}
        print(m["id"], m["ok"], (m.get("error") or "")[-600:], {k: r.get(k) for k in ("think_budget", "phase0", "window")},
              "P len", len(nxt.get("P") or []), "mismatch", r.get("mismatch"))


if __name__ == "__main__":
    draw(*sys.argv[2:8]) if sys.argv[1] == "draw" else show(sys.argv[2])
