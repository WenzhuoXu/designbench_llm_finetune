"""EngiBench harness records: objective.direction 'minimize' -> 'min' (the harness reads 'min'/'max')."""
import json, sys
for p in sys.argv[1:]:
    rows = [json.loads(l) for l in open(p) if l.strip()]
    n = 0
    for r in rows:
        d = r["objective"]["direction"]
        if d in ("minimize", "min"):
            n += d != "min"
            r["objective"]["direction"] = "min"
        else:
            raise SystemExit(f"{p}: unexpected direction {d!r}")
    with open(p + ".tmp", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    import os
    os.replace(p + ".tmp", p)
    print(p, len(rows), "rows,", n, "fixed")
