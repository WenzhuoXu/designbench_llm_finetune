import sys, torch, math
from transformers import AutoTokenizer
g = torch.load(sys.argv[1], weights_only=False); T = torch.load(sys.argv[2], weights_only=False)
tok = AutoTokenizer.from_pretrained(sys.argv[3]); STOP = tok.convert_tokens_to_ids("</think>")
idx = {k: i for i, k in enumerate(g["keys"])}
n = 0
for k, o in T.items():
    r = g["rows"][idx[k]]; ids = r["responses"].tolist(); m = r["response_mask"].tolist()
    L = sum(m)
    tc = next((p for p, x in enumerate(ids) if x == STOP), None)
    if tc is None:
        continue
    lp, ps = o["lp"], o["pstop"]
    print(k, "resp", len(ids), "mask", L, "tc", tc, "len lp", len(lp), "offset", o.get("offset"),
          "lpT[tc-2:tc+2]", [round(x, 3) if isinstance(x, float) and math.isfinite(x) else x for x in lp[max(0, tc - 2):tc + 2]],
          "pT[tc-3:tc+2]", [round(float(x), 5) if x == x else "nan" for x in ps[max(0, tc - 3):tc + 2]],
          "lpS[tc]", round(float(r["rollout_log_probs"][tc]), 4), "text before", repr(tok.decode(ids[max(0, tc - 25):tc]))[-160:])
    n += 1
    if n >= 8:
        break
nan_ps = sum(1 for o in T.values() for x in o["pstop"] if x != x); tot = sum(len(o["pstop"]) for o in T.values())
print("nan pstop", nan_ps, "of", tot)
