"""trainer_gaps_logs.py OUT.json (python3, CPU): readout 2 of TRAINER_GAPS_READOUT.md. Per update of pkb1, fcr1, gpk1g: the stage log's
metrics line, and the mean think tokens of the learner's live decisions (t >= the start's at_decision) of the stored rollout sessions."""
import glob
import json
import os
import re
import sys
from multiprocessing import Pool

R9 = "/project/community/wxu2/dopt_b1_9b"
RUNS = {"pkb1": ("logs/train_gpg.log", "rollouts_gpg", 18), "fcr1": ("logs/train_gpg.log", "rollouts_gpg", 17), "gpk1g": ("logs/train_gpk.log", "rollouts_gpk", 28)}
KEYS = ["actor/ppo_kl", "actor/logratio_abs", "actor/kl_loss", "actor/kl_coef", "critic/advantages/mean", "critic/advantages/min", "critic/advantages/max",
        "dopt/rows_trained", "response_length/mean", "dopt/think_end/budget", "gpk/think_budget_all", "training/rollout_logprobs_diff_mean", "actor/grad_norm"]
TT, TD, TE = re.compile(r'"think_tokens": (\d+)'), re.compile(r'"t": (\d+)'), re.compile(r'"think_end": "(\w+)"')


def sess(p):
    at, r = 0, []
    for l in open(p, encoding="utf-8"):
        if l.startswith('{"type": "header"'):
            at = int(((json.loads(l).get("branch") or {}).get("at_decision")) or 0)
            fam = json.loads(l)["family"]
        elif l.startswith('{"type": "decision"') and int(TD.search(l).group(1)) >= at:
            m, e = TT.search(l), TE.search(l)
            if m:
                r.append((fam, int(m.group(1)), e.group(1) if e else None))
    return r


if __name__ == "__main__":
    out = {}
    with Pool(6) as pool:
        for run, (log, ro, last) in RUNS.items():
            S = {}
            for l in open(f"{R9}/{run}/{log}", errors="replace"):
                m = re.search(r"step:(\d+) - ", l)
                if m:
                    S[int(m.group(1))] = dict(re.findall(r"(\S+?):(-?[\d.]+(?:[eE][-+]?\d+)?)(?= - |\s*$)", l))
            rows = {}
            for s in range(1, last + 1):
                fs = sorted(glob.glob(f"{R9}/{run}/{ro}/step{s:05d}/*.jsonl"))
                d = [x for y in pool.imap_unordered(sess, fs, chunksize=8) for x in y]
                g = {}
                for f in sorted({x[0] for x in d}) + ["all"]:
                    v = [x for x in d if f in ("all", x[0])]
                    g[f] = {"n": len(v), "think_mean": sum(x[1] for x in v) / len(v), "budget": sum(x[2] == "budget" for x in v) / len(v)} if v else None
                rows[s] = {"log": {k: float(S[s][k]) for k in KEYS if k in S.get(s, {})}, "sessions": len(fs), "think": g}
            out[run] = rows
            json.dump(out, open(sys.argv[1] + ".tmp", "w"), indent=1)
            print(run, flush=True)
    os.replace(sys.argv[1] + ".tmp", sys.argv[1])
