"""verify4.py: dopt.replay.verify (solves live) of four stored tlc17b episodes, seed 1 of each circuit, on the stack of DOPT_AGFEAS.
Per episode: decisions whose stored request differs from the rebuilt prompt, and every other difference (solver numbers, ledger, score)."""
import json
import os
from concurrent.futures import ProcessPoolExecutor

from dopt.families import make_env
from dopt.replay import verify_file

R9 = "/project/community/wxu2/dopt_b1_9b/"
D = R9 + "tlc17b_eval/meas/runs/sft/episodes_T1pub/tlc17b_qwen35_9b_g112/"
C = ("Fan_SMC", "Peng_ACBC", "Peng_IAC", "Sau_CFCC")
PR = "stored request differs from the prompt rebuilt from the state"


def job(c):
    probs = {p["problem_id"]: p for p in (json.loads(x) for x in open(R9 + "rs1_prep/heldout/T1pub.jsonl") if x.strip())}
    (r,) = verify_file(D + "T1pub_%s__s1.jsonl" % c, make_env, probs)
    return r


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as ex:
        rs = list(ex.map(job, C))
    for c, r in zip(C, rs):
        pr = [e["t"] for e in r["errors"] if e["what"] == PR]
        ot = [e for e in r["errors"] if e["what"] != PR]
        print("| T1pub_%s__s1 | %d decisions, %d calls | prompt differs at %d: %s | other differences %d %s | total %d |"
              % (c, r["n_decisions"], r["calls_used"], len(pr), pr, len(ot), json.dumps(ot[:3])[:600], r["n_errors"]), flush=True)
    json.dump({"stack": os.environ["DOPT_AGFEAS"], "episodes": rs}, open(R9 + "t1w_prep/verify4.json", "w"), indent=1)
