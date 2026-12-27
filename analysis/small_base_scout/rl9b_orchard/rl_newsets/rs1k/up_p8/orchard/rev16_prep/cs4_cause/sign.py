import re, sys
A = [int(a) for a in sys.argv[1:3]]; del sys.argv[1:]
import e1
H, N, D = e1.load(e1.ARMS["cs4"] + "/T1pub_Peng_ACBC__s0.jsonl")
for x in D:
    if "nv" not in x or not A[0] <= x["call"] <= A[1]: continue
    p = N[x["node"]]["design"]["params"]
    o = re.search(r"offset (\S+) mV", N[x["node"]]["reading"])[1]
    t = (x["ans"] or "").split("ACTION:")[0].strip().replace("\n", " ")
    print(x["call"], f"#{x['node']}<-#{x['parent']} nv {x['nv']} {x['viol']} printed offset {o} vos_abs {x['vals']['vos_abs']} bias", [v for k, v in p.items() if k.startswith("CURR")], "|", (x["action"] or "")[:150], "\n    ", t[:700])
