"""First-draw effort pilot for the Flash stronger-model units on T1pub (the cold-start rule, dopt/pilot.py effort_report):
fit = finish 'stop', 9B ids of reasoning + '\\n</think>' <= think budget, 9B ids of content + '<|im_end|>' <= answer cap; the
level is the highest of max / high / low with >= 90% of first draws fitting, else the best-fitting level. One draw per state
at the state itself (the unit's own request: fx_collect.FlashActor), nothing is executed and no simulator runs.
Levels are tried as the rule needs them: high first; max if high reaches 0.90, low if it does not.

  PYTHONPATH=<harness>:<dir of fx_collect.py> python fx_pilot.py --states S.jsonl --pool POOL --n N --out DIR \\
      --tokenizer 9B_DIR --ledger LEDGER.tsv --usage0 USD --cap USD
Writes DIR/first_<level>.jsonl (one reply record per state) and DIR/effort.json; prints the chosen level last."""
import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor

import fx_collect as fx
from dopt.context import fit_messages
from dopt.episode import Episode
from dopt.families import make_env
from dopt.llm import load_tokenizer
from dopt.parse import parse_answer

ORDER = ("max", "high", "low")


def one(e, a, tok, money, level):
    env = make_env(e["family"])
    actor = fx.FlashActor(tok, money, 0)
    ep, mism = Episode.from_log([dict(r) for r in fx._records(os.path.join(a.pool, e["log"]))], env, upto=int(e["upto"]),
                                resolve=False, branch=True, actor=actor.meta, method="lab27_pilot")
    if mism:
        return {"sid": e["sid"], "level": level, "error": f"restore mismatch {mism[:1]}"}
    msgs, k_used, plen = fit_messages(ep, actor.count, actor.max_model_len, ep.think_budget,
                                      actor.answer_cap + len(actor.close_ids))
    rep = actor.reply(msgs, ep.think_budget, f"pilot_{level}_{e['sid']}", len(ep.records))
    api = rep["api"]
    fit = (rep["finish_reason"] == "stop" and api["think_qwen_tokens"] <= ep.think_budget
           and api["answer_qwen_tokens"] <= actor.answer_cap)
    rep.pop("raw_response", None)
    return {"sid": e["sid"], "problem_id": e["problem_id"], "phase": e["phase"], "level": level, "fit": fit,
            "think_budget": ep.think_budget, "think_qwen_tokens": api["think_qwen_tokens"],
            "answer_qwen_tokens": api["answer_qwen_tokens"], "finish_reason": rep["finish_reason"],
            "provider": api["provider"], "model": api["model"], "reasoning_types": sorted(set(api["reasoning_types"])),
            "reasoning_withheld": api["reasoning_withheld"], "parse_error": parse_answer(rep["answer"])["error"],
            "prompt_tokens_9b": rep["prompt_tokens"], "k_used": k_used, "usage": rep["usage"][0],
            "latency_s": rep["latency_s"], "reply": rep}


def main():
    ap = argparse.ArgumentParser()
    for k in ("states", "pool", "out", "tokenizer", "ledger"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--usage0", type=float, required=True)
    ap.add_argument("--cap", type=float, required=True)
    ap.add_argument("--key-file", default=os.path.expanduser("~/.openrouter_key"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    states = sorted((json.loads(l) for l in open(a.states, encoding="utf-8") if l.strip()), key=lambda e: int(e["order"]))
    states = states[:a.n]
    tok = load_tokenizer(a.tokenizer)
    money = fx.Money(a.ledger, a.cap, a.usage0, a.key_file, a.out)
    rep = {"rule": ">= 90% of first draws fit (finish stop, 9B ids of reasoning+'\\n</think>' <= think budget, 9B ids of "
                   "content+'<|im_end|>' <= answer cap); highest of max/high/low, else the best-fitting level",
           "states": [e["sid"] for e in states], "levels": {}}

    def run(level):
        fx.PARAMS["reasoning"]["effort"] = level
        with ThreadPoolExecutor(len(states)) as ex:
            rows = list(ex.map(lambda e: one(e, a, tok, money, level), states))
        with open(os.path.join(a.out, f"first_{level}.jsonl"), "w", encoding="utf-8", newline="\n") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        ok = [r for r in rows if not r.get("error")]
        tq = sorted(r["think_qwen_tokens"] for r in ok)
        L = {"first_draws": len(ok), "fit": sum(r["fit"] for r in ok),
             "fit_rate": (sum(r["fit"] for r in ok) / len(ok)) if ok else None,
             "think_qwen": {"min": tq[0], "p50": tq[len(tq) // 2], "max": tq[-1]} if tq else None,
             "over_budget": sum(r["think_qwen_tokens"] > r["think_budget"] for r in ok),
             "finish": sorted({str(r["finish_reason"]) for r in ok}), "parse_errors": sum(bool(r["parse_error"]) for r in ok),
             "providers": sorted({str(r["provider"]) for r in ok}), "models": sorted({str(r["model"]) for r in ok}),
             "reasoning_types": sorted({t for r in ok for t in r["reasoning_types"]}),
             "cost_usd": sum(float((r["usage"] or {}).get("cost") or 0) for r in ok),
             "latency_p50_s": sorted(r["latency_s"] for r in ok)[len(ok) // 2] if ok else None,
             "errors": [r for r in rows if r.get("error")]}
        rep["levels"][level] = L
        print(level, json.dumps(L), flush=True)
        return L

    hi = run("high")
    run("max" if hi["fit_rate"] is not None and hi["fit_rate"] >= 0.9 else "low")
    chosen = next((lv for lv in ORDER if lv in rep["levels"] and (rep["levels"][lv]["fit_rate"] or 0) >= 0.9), None)
    if chosen is None:
        chosen = max((rep["levels"][lv]["fit_rate"] or 0, -ORDER.index(lv), lv) for lv in rep["levels"])[2]
        rep["fallback"] = "no level reaches 0.90: the best-fitting level"
    rep["chosen"] = chosen
    rep["spent_ledger_usd"] = money.spent_ledger
    fx.jdump(rep, os.path.join(a.out, "effort.json"))
    print("chosen", chosen, flush=True)


if __name__ == "__main__":
    main()
