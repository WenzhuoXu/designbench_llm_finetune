import re, sys, json
def steps(path):
    out = {}
    for l in open(path, errors="replace"):
        m = re.search(r"step:(\d+) - (.*)", l)
        if not m: continue
        d = {}
        for kv in m.group(2).split(" - "):
            i = kv.rfind(":")
            if i < 0: continue
            try: d[kv[:i].strip()] = float(re.sub(r"\x1b\[[0-9;]*m.*", "", kv[i+1:]).replace("np.float64(", "").rstrip(")\n "))
            except ValueError: pass
        out[int(m.group(1))] = d
    return out
if __name__ == "__main__":
    for p in sys.argv[1:]:
        s = steps(p); print(p, len(s), min(s), max(s))
        f, l = s[min(s)], s[max(s)]
        for k in sorted(l):
            if k.startswith(("timing", "global_seqlen", "perf", "gpk_pool", "gpk/rows", "training/")): continue
            print("%s=%.4g|%.4g" % (k, f.get(k, float("nan")), l[k]), end="; ")
        print()
