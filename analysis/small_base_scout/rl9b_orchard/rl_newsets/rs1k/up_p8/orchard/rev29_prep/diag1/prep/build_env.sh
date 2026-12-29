#!/bin/bash
# lab27/t1we/stack  <- lab27/t1w/stack + the late_err measurement in sor.py (t1ope's 11 lines); harness_rs1le <- harness_rs1 + the two lines that store it.
# pool_t1s8v <- the starts of pool_t1s8 with gain > 0 and valid == True. New directories only.
set -euo pipefail
R9=/project/community/wxu2/dopt_b1_9b; P=$R9/rev29_prep/diag1/prep
S=$R9/lab27/t1w/stack; D=$R9/lab27/t1we
if [ ! -e $D ]; then
  mkdir -p $D.tmp/stack
  tar -C $S --exclude=__pycache__ -cf - . | tar -C $D.tmp/stack -xf -
  python3 $R9/gst18_prep/b/patch_t1ope.py $D.tmp/stack $S $D/stack
  mv $D.tmp $D
  (cd $D && find stack -type f | LC_ALL=C sort | xargs md5sum) > $P/STACK_t1we.md5
fi
echo "$D: $(wc -l < $P/STACK_t1we.md5) files"; diff -r --exclude=__pycache__ $S $D/stack || true
H=$R9/harness_rs1le
if [ ! -e $H ]; then
  cp -r $R9/harness_rs1 $H.tmp; find $H.tmp -name __pycache__ -type d -prune -exec rm -rf {} +
  python3 - $H.tmp/dopt/families/t1pub_analog/env.py <<'PY'
import os, sys
p = sys.argv[1]
t = open(p, "rb").read().decode()
assert "\r" not in t and "late_err" not in t
old = '                  "CL_pF": self.cl}\n'
assert t.count(old) == 1, t.count(old)
t = t.replace(old, old + '        if M.get("late_err") is not None:      # diag1: stored, not printed; only a stack that measures it reports it\n            native["metrics"]["late_err"] = M["late_err"]\n')
open(p + ".tmp", "w", newline="\n").write(t)
os.chmod(p + ".tmp", os.stat(p).st_mode)
os.replace(p + ".tmp", p)
PY
  mv $H.tmp $H
  (cd $H && find . -type f ! -path '*/__pycache__/*' | LC_ALL=C sort | xargs md5sum) > $P/HARNESS_RS1LE.md5
fi
echo "$H: $(wc -l < $P/HARNESS_RS1LE.md5) files"; diff -r --exclude=__pycache__ $R9/harness_rs1 $H || true
T=$R9/pool_t1s8v
if [ ! -e $T ]; then
  mkdir -p $T.tmp
  python3 - $R9/pool_t1s8 $T.tmp <<'PY'
import json, os, sys
src, dst = sys.argv[1:]
os.makedirs(dst + "/starts")
n = k = 0
top = {}
with open(dst + "/pool.jsonl", "w") as f:
    for line in open(src + "/pool.jsonl"):
        e = json.loads(line)
        h = json.loads(open(os.path.join(src, e["log"])).readline())
        r = h["problem"]["reading0"]["result"]
        nat = r["diagnostics"]["native"]
        n += 1
        g = nat["values"].get("gain_dB")
        if g is not None and float(g) > 0 and nat["eval"].get("valid") is True:
            os.link(os.path.join(src, e["log"]), os.path.join(dst, e["log"]))
            f.write(line)
            k += 1
            top[e["topology"]] = top.get(e["topology"], 0) + 1
print("kept", k, "of", n, "topologies", len(top), "least", min(top.values()))
PY
  (cd $T.tmp && sha1sum pool.jsonl > POOL_SHA1.txt && ls starts | sed 's|^|starts/|' | xargs sha1sum >> POOL_SHA1.txt)
  mv $T.tmp $T
fi
wc -l $T/pool.jsonl; head -1 $T/POOL_SHA1.txt
