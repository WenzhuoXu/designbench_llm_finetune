import collections, csv, glob, os, re, sys
R = "/trace/scratch/biosimmlab/wxu2/dopt/inv/lb_release"; T = "/trace/scratch/biosimmlab/wxu2/dopt/data/loadbench_tb"
ex = 0
for s in ("TwoStageOpAmps", "ThreeStageOpAmps"):
    for d in sorted(glob.glob(f"{R}/{s}/*")):
        if not os.path.exists(d + "/FinalPOFtest.csv"):
            continue
        top = os.path.basename(d)
        tie, free, const = {}, [], {}
        for line in open(f"{T}/{s}/{top}/example_run/params.cir"):
            m = re.match(r"\s*\.param\s+(\w+)\s*=\s*(\S+)", line)
            if not m:
                continue
            a, b = m.groups()
            if b.lower() == "error":
                free.append(a)
            else:
                try:
                    const[a] = float(b)
                except ValueError:
                    tie[a] = b.strip("'{}")
        if ex < 2:
            ex += 1; print(top, "free", free[:50], "const", const, "ties", tie)
        bad, n, miss = collections.Counter(), 0, set()
        for sp in ("test", "train"):
            for row in csv.DictReader(open(f"{d}/FinalPOF{sp}.csv")):
                n += 1
                cols = {k for k in row if k.startswith("param_")}
                miss |= {k for k in free if k not in cols}
                extra = cols - set(free) - set(tie) - set(const)
                if extra: bad["extra " + ",".join(sorted(extra))[:80]] += 1
                for a, b in tie.items():
                    if a in cols:
                        if b not in cols: bad["tie to " + b] += 1
                        elif abs(float(row[a]) - float(row[b])) > 1e-9 * abs(float(row[b])): bad["tie %s=%s" % (a, b)] += 1
                for a, v in const.items():
                    if a in cols and abs(float(row[a]) - v) > 1e-9 * max(abs(v), 1e-30): pass
        print(top, "rows", n, "free", len(free), "ties", len(tie), "const", len(const), "missing", sorted(miss), "bad", dict(bad))
