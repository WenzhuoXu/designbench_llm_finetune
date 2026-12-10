"""Prover run status (vm_data/prover/status.py): per (kind, family) unique keys with an ok line, unique keys with only error
lines, CPU-s of the ok lines; then the rl T1 keys still to run per shard (crc32(group) % 6). Several chains may write the same
key (forward and reverse chains of a shard), so everything is counted by key."""
import collections
import glob
import json
import zlib

W = "/project/community/wxu2/dopt_b1_9b/vm_data/prover"
fam, grp = {}, {}
tot = collections.Counter()
for l in open(W + "/work.jsonl"):
    x = json.loads(l)
    k = (x["kind"], x["family"])
    fam[x["key"]] = k
    grp[x["key"]] = x["group"]
    tot[k] += 1
ok, err = {}, {}
err_lines = collections.Counter()
ex = []
for f in sorted(glob.glob(W + "/run/prover_*.jsonl")):
    for l in open(f):
        try:
            o = json.loads(l)
        except Exception:
            continue
        key = o.get("key")
        if "err" in o:
            err[key] = o["err"]
            err_lines[fam.get(key)] += 1
            if len(ex) < 3:
                ex.append(o["err"][:200])
        elif key not in ok:
            ok[key] = o.get("secs", 0)
done, err_only, secs = collections.Counter(), collections.Counter(), collections.Counter()
for key, s in ok.items():
    done[fam.get(key)] += 1
    secs[fam.get(key)] += s
for key in err:
    if key not in ok:
        err_only[fam.get(key)] += 1
for k in sorted(tot):
    print(k, f"{done[k]}/{tot[k]}", "err_only", err_only[k], "err_lines", err_lines[k], "cpu_s", round(secs[k]))
rem = collections.Counter()
for key, k in fam.items():
    if k == ("rl", "T1") and key not in ok and key not in err:
        rem[zlib.crc32(grp[key].encode()) % 6] += 1
print("rl T1 to run by shard:", dict(sorted(rem.items())), "total", sum(rem.values()))
print("errors:", ex)
