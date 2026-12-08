"""Print the structure of one run2 rollout session file (keys, decision record shape), text fields truncated."""
import glob, json, sys

RUN = sys.argv[1] if len(sys.argv) > 1 else "/project/community/wxu2/dopt_b1_9b/run2"
fam = sys.argv[2] if len(sys.argv) > 2 else None


def trunc(o, n=160):
    if isinstance(o, str):
        return o if len(o) <= n else o[:n] + f"...<{len(o)} chars>"
    if isinstance(o, dict):
        return {k: trunc(v, n) for k, v in o.items()}
    if isinstance(o, list):
        return [trunc(v, n) for v in o[:6]] + ([f"...<{len(o)} items>"] if len(o) > 6 else [])
    return o


files = sorted(glob.glob(f"{RUN}/rollouts_gpg/step00003/*.jsonl"))
print("files in step3:", len(files))
for f in files:
    recs = [json.loads(l) for l in open(f)]
    if fam and not recs[0]["family"].startswith(fam):
        continue
    print("FILE", f)
    print("types", [r.get("type") for r in recs])
    print("HEADER", json.dumps(trunc(recs[0]), indent=1)[:6000])
    decs = [r for r in recs if r.get("type") == "decision"]
    sup = [r for r in recs if r.get("type") == "supplied"]
    if sup:
        print("SUPPLIED[0]", json.dumps(trunc(sup[0]), indent=1)[:2500])
    at = int((recs[0].get("branch") or {}).get("at_decision", 0))
    for d in decs[max(0, at - 1):at + 2]:
        print("DECISION", json.dumps(trunc(d), indent=1)[:5000])
    break
