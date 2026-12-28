"""Read-only: name collisions of the T1pub device groups, and the op / errors fields of stored T1pub episodes."""
import collections, glob, json, os, re, sys
R9 = "/project/community/wxu2/dopt_b1_9b"
sys.path.insert(0, R9 + "/lab27/t1c/stack/agfeas")
sys.dont_write_bytecode = True
import types; sys.modules["numpy"] = types.ModuleType("numpy")  # load_amp does not use it
import agfeas_eval as E

amps = sorted(os.listdir(E.AG + "/spice_netlist"))
for amp in amps:
    try:
        A = E.load_amp(amp)
    except Exception as e:
        print("LOAD", amp, repr(e)[:100]); continue
    g = collections.OrderedDict()
    for p, k in A["kinds"].items():
        m = re.match(r"(MOSFET_\d+_\d+)_([LWM])_(\w+?)_([NP])MOS$", p)
        if m:
            g.setdefault("%s_%s" % (m.group(3), m.group(4)), collections.OrderedDict()).setdefault(m.group(1), {})[m.group(2)] = A["default"][p]
    n = sum(len(v) for v in g.values())
    col = {o: list(v) for o, v in g.items() if len(v) > 1}
    print("%-22s groups %2d names %2d lost %d  %s" % (amp, n, len(g), n - len(g), "; ".join("%s: %s (kept %s)" % (o, ",".join(v), v[-1]) for o, v in col.items())))

def walk(x, st):
    if isinstance(x, dict):
        if "op" in x and "metrics" in x and "errors" in x:
            st["op_nonempty" if x["op"] else "op_empty"] += 1
            st["err_nan" if any("NAN" in str(e) for e in x["errors"]) else "err_other" if x["errors"] else "err_none"] += 1
        for k, v in x.items():
            if k != "witnesses_private":
                walk(v, st)
    elif isinstance(x, list):
        for v in x:
            walk(v, st)

tot = collections.Counter()
for d in sys.argv[1:]:
    st, nf = collections.Counter(), 0
    for f in sorted(glob.glob(d)):
        nf += 1
        for l in open(f, errors="replace"):
            if '"op"' in l:
                st["lines_with_table_text"] += "OPERATING POINT (unity-gain" in l
                try:
                    walk(json.loads(l), st)
                except ValueError:
                    st["bad_line"] += 1
            else:
                st["lines_with_table_text"] += "OPERATING POINT (unity-gain" in l
    print(d.replace(R9, "R9"), "files", nf, dict(st)); tot += st
print("TOTAL", dict(tot))
