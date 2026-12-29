"""beats.py PAIR3_JSON LINE: exit 0 when LINE - reference on this set is above both its se over problems and its se over seeds, else 1."""
import json
import sys

c = json.load(open(sys.argv[1]))["pairs"][sys.argv[2]]["cells"]
d = (c.get("all") or c[next(iter(c))])["d"]
print("%+.4f (%.4f; %.4f)" % (d["mean"], d["se_problems"], d["se_seeds"]))
sys.exit(0 if d["mean"] > max(d["se_problems"], d["se_seeds"]) else 1)
