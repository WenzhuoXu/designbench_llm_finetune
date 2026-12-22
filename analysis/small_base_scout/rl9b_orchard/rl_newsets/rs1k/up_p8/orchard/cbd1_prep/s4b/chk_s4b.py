# import + offsets check of cbd1_s4b code on stored 98v4 units (read only)
import json, os, sys, glob, collections
sys.path.insert(0, sys.argv[1])
import cbd_common as C, cbd_gen as G
from dopt.llm import load_tokenizer
tok = load_tokenizer("/project/community/wxu2/dopt_b1_9b/merged_fcr1g17")
D = "/project/community/wxu2/dopt_b1_9b/cbd1_s4/gen/turns"
bad = n = 0; st = collections.Counter()
for p in sorted(glob.glob(D + "/*.json"))[:40]:
    u = json.load(open(p))
    if u.get("error") or "neg" not in u: continue
    ti = u["neg"]["token_ids"]; ids = list(ti["think"]) + list(ti["close"]) + list(ti["answer"])
    text, rng = C.token_char_ranges(tok, ids)
    n += 1; bad += text != tok.decode(ids, skip_special_tokens=False)
    sd = C.side(list(ti["think"]), u["neg"]["think_end"] == "closed", [0] * len(ti["close"]), 0, list(ti["answer"]))
    sd["ids"] = ids
    fm = C.forecast_mask(u["family"], sd, tok)
    st["tok"] += len(fm); st["masked"] += len(fm) - sum(fm)
    for c in u.get("candidates") or []:
        if c.get("kind") != "z27b" and c.get("answer") is not None:
            from dopt.parse import parse_answer
            pa = parse_answer(c["answer"])
            st["cand"] += 1
            st["hint_ref_in_answer"] += bool(C.hint_reference(pa.get("rationale") or ""))
print("units", n, "decode mismatches", bad, dict(st))
