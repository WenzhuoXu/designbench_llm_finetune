"""Think budget reached, think tokens per decision and forced-close share by family and update (reads only).
usage: think_read.py ROLLOUT_DIR  (step00001 ... under it)"""
import glob, json, os, sys
root = sys.argv[1]
q = lambda v, p: (sorted(v)[min(len(v) - 1, int(p * len(v)))] if v else float("nan"))
print("update family sessions decisions | budget_share forced_close_share im_end_share | think tok/dec mean med p90 | mean when closed | "
      "prompt tok/dec | answer tok/dec | think_budget values | budget share at own decision 1 / 2+ | sessions with >=1 budget end")
for d in sorted(glob.glob(os.path.join(root, "step*"))):
    R = []
    for f in glob.glob(os.path.join(d, "*.jsonl")):
        L = [json.loads(l) for l in open(f)]
        h = L[0]
        at = int((h.get("branch") or {}).get("at_decision") or 0)
        k = 0
        for r in L:
            if r.get("type") != "decision" or int(r.get("t", 0)) < at:
                continue
            k += 1
            rp = r["reply"]
            R.append((h.get("family"), f, k, rp.get("think_end"), bool(rp.get("forced_close")), int(rp.get("think_tokens") or 0),
                      int(rp.get("prompt_tokens") or 0), int(rp.get("answer_tokens") or 0), rp.get("think_budget")))
    for fam in sorted(set(x[0] for x in R)) + ["ALL"]:
        X = [x for x in R if fam == "ALL" or x[0] == fam]
        n = max(1, len(X))
        th = [x[5] for x in X]
        cl = [x[5] for x in X if x[3] == "closed"]
        b1 = [x for x in X if x[2] == 1]; b2 = [x for x in X if x[2] > 1]
        sb = len(set(x[1] for x in X if x[3] == "budget")); ns = len(set(x[1] for x in X))
        print("%s %s %d %d | %.3f %.3f %.3f | %.0f %.0f %.0f | %.0f | %.0f | %.0f | %s | %.3f (%d) / %.3f (%d) | %d of %d" % (
            os.path.basename(d)[-2:], fam, ns, len(X), sum(x[3] == "budget" for x in X) / n, sum(x[4] for x in X) / n,
            sum(x[3] == "im_end" for x in X) / n, sum(th) / n, q(th, .5), q(th, .9), sum(cl) / max(1, len(cl)),
            sum(x[6] for x in X) / n, sum(x[7] for x in X) / n, sorted(set(x[8] for x in X)),
            sum(x[3] == "budget" for x in b1) / max(1, len(b1)), len(b1), sum(x[3] == "budget" for x in b2) / max(1, len(b2)), len(b2), sb, ns))
