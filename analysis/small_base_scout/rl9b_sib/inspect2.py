"""Per family: problem keys (bounds?), design param shape, branch-decision verbs/kinds, parent choice, one example."""
import collections, glob, json

RUN = "/project/community/wxu2/dopt_b1_9b/run2"
files = sorted(glob.glob(f"{RUN}/rollouts_gpg/step00005/*.jsonl"))
seen = {}
verbs = collections.defaultdict(collections.Counter)
kinds = collections.defaultdict(collections.Counter)
for f in files:
    recs = [json.loads(l) for l in open(f)]
    h = recs[0]
    fam = h["family"][:2]
    at = int((h.get("branch") or {}).get("at_decision", 0))
    decs = [r for r in recs if r.get("type") == "decision"]
    if at < len(decs):
        d = decs[at]
        o = d.get("outcome") or {}
        a = o.get("action")
        if isinstance(a, dict):
            v = "+".join(sorted({x[0] for x in a.get("bundle", [])})) + f"[x{len(a.get('bundle', []))}]"
        else:
            v = a[0] if a else None
        verbs[fam][v] += 1
        kinds[fam][o.get("kind")] += 1
    if fam in seen:
        continue
    seen[fam] = f
    p = h["problem"]
    print("=" * 30, fam, f)
    print("header keys", sorted(h.keys()))
    print("branch", h.get("branch"))
    print("problem keys", sorted(p.keys()))
    for k in ("objective", "constraints", "start", "scenario", "grammar_id"):
        print(" ", k, json.dumps(p.get(k))[:600])
    print("  brief", (p.get("brief_text") or "")[:500])
    sup = [r for r in recs if r.get("type") == "supplied"]
    print("n supplied", len(sup), "n decisions", len(decs), "at", at)
    if sup:
        print("design0", json.dumps(sup[0]["node"]["design"])[:700])
    for d in decs[max(0, at - 2):at + 2]:
        o = d.get("outcome") or {}
        print("  dec t", d.get("t"), "kind", o.get("kind"), "charged", o.get("charged"), "call", o.get("call"),
              "parent", o.get("parent"), "node", o.get("node"), "action", o.get("action"),
              "think", (d.get("reply") or {}).get("think_tokens"), "forced", (d.get("reply") or {}).get("forced_close"))
    foot = recs[-1]
    
for fam in sorted(verbs):
    print(fam, "verbs", verbs[fam].most_common(20))
    print(fam, "kinds", kinds[fam].most_common())
