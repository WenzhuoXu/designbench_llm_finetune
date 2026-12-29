"""Read-only: stored operating-point tables (a_call.op_table rows) of the design-attempt logs, up to 21 per circuit."""
import glob, json, os, sys
D = "/trace/scratch/biosimmlab/wxu2/dopt/agfeas_20261211"
out = {}
for f in sorted(glob.glob(D + "/logs/A_*_Pin_3.jsonl")):
    amp = os.path.basename(f)[2:-6]
    L = [json.loads(l) for l in open(f)]
    g = D + "/obj/logs/%s.jsonl" % amp
    if os.path.exists(g):
        L += [json.loads(l) for l in open(g)]
    T = [(r.get("note", ""), r["op_xop5"], r.get("metrics", {}).get("area"), r.get("bench")) for r in L if r.get("op_xop5")]
    i0 = next((i for i, t in enumerate(T) if "default" in str(t[0])), None)
    n = len(T)
    pick = sorted({round(j * (n - 1) / 19) for j in range(20)}) if n else []
    out[amp] = {"n": n, "default_i": i0, "default": T[i0] if i0 is not None else None, "sample": [T[i][1] for i in pick]}
    print(amp, n, i0, T[i0][0][:60] if i0 is not None else None, T[i0][2] if i0 is not None else None, len(T[0][1]) if n else None, file=sys.stderr)
json.dump(out, open(sys.argv[1], "w"))
