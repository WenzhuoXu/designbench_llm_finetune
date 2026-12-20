"""fcr1 build check (read-only): imports and one synthetic call of the fcr1 advantage. Usage: python check_fcr1.py side"""
import sys

side = sys.argv[1]
if side == "harness":
    import dopt_rl.harness_worker, dopt_rl.pkval, dopt_rl.reward, dopt_rl.t1tree, dopt_rl.t3val  # noqa: F401
    from dopt_rl.reward import REWARD_FNS
    assert "fcr1x" in REWARD_FNS, sorted(REWARD_FNS)
    import json, os
    from dopt_rl import t1tree
    q = t1tree.q_table()
    print("harness side ok; q_table", os.environ.get("DOPT_T1P_QTABLE"), "T3 levels",
          sum(1 for k in q["better"] if k.startswith("T3_")))
else:
    import dopt_rl.trainer, dopt_rl.losses, dopt_rl.pool  # noqa: F401
    from verl.trainer.ppo.core_algos import get_policy_loss_fn
    get_policy_loss_fn("dopt_gpg_fcr1")
    from dopt_rl.adv import dopt_fcr1_advantages
    rows = []
    def add(uid, cell, sess, n, Gp, kinds=None):
        f, p = cell.split("|")
        for j in range(n):
            rows.append({"uid": uid, "sess": sess, "j": j, "family_id": f, "phase0": p, "kind": "solve", "think_end": True,
                         "think_tokens": 1000, "pv": True if j == 0 else None, "Gp": Gp if j == 0 else None,
                         "D": 0.0 if j == 0 else None})
    for s, (n, g) in enumerate([(3, 0.0), (5, 0.6), (2, 0.0), (6, 0.9)]):
        add("a", "T1pub|repair", s, n, g)
    for s in range(4):
        add("b", "T3|improve", s, 3, 0.0)
    for s, g in enumerate([0.0, 0.2, 0.0, 0.1]):
        add("c", "T3|improve", s, 3, g)
    adv, rng, vh, w = dopt_fcr1_advantages(rows, {"T1pub|repair": 4, "T3|improve": 4}, {}, stats={},
                                           all_turns=frozenset({"T1pub|repair"}))
    for i, r in enumerate(rows):
        print(r["uid"], r["sess"], r["j"], round(float(adv[i]), 4), round(w[i], 3), vh[i])
    assert all(adv[i] == 0 for i, r in enumerate(rows) if r["uid"] == "b"), "zero-contrast group not dropped"
    assert all(adv[i] == 0 for i, r in enumerate(rows) if r["uid"] == "c" and r["j"] > 0), "T3 rows beyond j=0 trained"
    assert any(adv[i] != 0 for i, r in enumerate(rows) if r["uid"] == "a" and r["j"] > 0), "T1pub all turns not trained"
    print("trainer side ok")
