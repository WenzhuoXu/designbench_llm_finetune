import csv, json, collections
O = "/project/community/wxu2/dopt_b1_9b/st17_cause/"
U = list(csv.DictReader(open(O + "ST17_PER_UPDATE.csv")))
print("grad_norm > .015:", [(u["step"], u["actor/grad_norm"]) for u in U if float(u["actor/grad_norm"]) > .015])
g = sorted(float(u["actor/grad_norm"]) for u in U); print("grad_norm median %.5f" % ((g[55] + g[56]) / 2))
print("kl_loss at", [(u["step"], u["actor/kl_loss"]) for u in U if int(u["step"]) in (1, 2, 3, 4, 5, 10, 20, 28, 56, 84, 112)])
print("pg_loss at", [(u["step"], u["actor/pg_loss"]) for u in U if int(u["step"]) in (1, 28, 56, 84, 112)])
j = json.load(open(O + "../tlc17b_eval_par/verify_T1pub.json"))
n = sum(e["n_decisions"] for e in j["failures"]); print("verify tlc17b: listed", len(j["failures"]), "decisions", n, "differing", sum(e["n_errors"] for e in j["failures"]), collections.Counter(e["episode_id"].split("__")[0] for e in j["failures"]), collections.Counter(min(x["t"] for x in e["errors"]) for e in j["failures"]))
