"""T1pub verify: what the failures are, and the noise floor of Adam's m^2/v for uncorrelated gradients."""
import json, collections
R = "/project/community/wxu2/dopt_b1_9b"
for a in ("fcr1", "mpr1"):
    d = json.load(open(f"{R}/{a}_eval/meas/runs/sft/verify_T1pub.json"))
    print(a, {k: v for k, v in d.items() if k != "failures"})
    for f in d["failures"][:12]:
        e = f["errors"]
        print("  ", {k: str(v)[:80] for k, v in f.items() if k != "errors"}, len(e), "first", {k: str(v)[:260] for k, v in e[0].items()})
b = .9
for t in (16, 17, 31, 71, 72):
    m = (1 - b) ** 2 * (1 - b ** (2 * t)) / (1 - b * b) / (1 - b ** t) ** 2
    print("noise floor m^2/v at t", t, "%.4f" % m)
