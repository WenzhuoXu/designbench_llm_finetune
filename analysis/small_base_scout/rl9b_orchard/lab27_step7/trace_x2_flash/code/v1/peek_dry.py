"""Read-only look at the dry units and rows (format vetting): python peek_dry.py DRY_DIR 9B_DIR"""
import glob, json, sys
from transformers import AutoTokenizer
D, M9 = sys.argv[1:3]
tok = AutoTokenizer.from_pretrained(M9)
for p in sorted(glob.glob(D + "/run/C/*.jsonl")):
    recs = [json.loads(l) for l in open(p, encoding="utf-8")]
    h = recs[0]
    decs = [r for r in recs if r.get("type") == "decision"]
    at = (h.get("branch") or {}).get("at_decision")
    new = decs[at:]
    print("\n##", p.split("/")[-1], "| header actor:", json.dumps({k: h["actor"].get(k) for k in ("kind", "actor_id", "sampling", "think_mode")}),
          "| think_budget", h.get("think_budget_tokens"), "| branch", h.get("branch"), "| new decisions", len(new))
    for r in new:
        rep = r["reply"]; api = rep.get("api") or {}; o = r["outcome"]
        print("  t", r["t"], o["kind"], "call", o.get("call"), "| think_9b", api.get("think_qwen_tokens"), "over", api.get("over_think_budget"),
              "| ans_9b", api.get("answer_qwen_tokens"), "| finish", rep.get("finish_reason"), "| fc", rep.get("forced_close"),
              "| provider", api.get("provider"), "| model", api.get("model"), "| types", sorted(set(api.get("reasoning_types") or [])),
              "| withheld", api.get("reasoning_withheld"), "| ctx", (r.get("context") or {}).get("k_used"), (r.get("context") or {}).get("prompt_len"),
              "| cost", (rep["usage"][0] or {}).get("cost"), "| lat", rep.get("latency_s"))
    print("  reply keys:", sorted(new[0]["reply"].keys()) if new else None)
    print("  raw_response keys:", sorted((new[0]["reply"].get("raw_response") or {}).keys()) if new else None)
rows = [json.loads(l) for l in open(D + "/score/rows_g27_win.jsonl", encoding="utf-8")]
print("\nrows_g27_win:", len(rows))
for r in rows[:1] + rows[-1:]:
    m = r["messages"]
    print("\n== row", r["sid"], "sample", r["sample"], "j", r["j"], "| teacher_model:", r["teacher_model"], "| provider:", r.get("teacher_provider"),
          "| request model:", r.get("teacher_request_model"), "| kind", r["kind"], "| forced_close", r["forced_close"], "| think_tokens", r["think_tokens"])
    print("keys:", sorted(k for k in r if k not in ("messages", "prompt_ids", "completion_ids", "mask", "printout")))
    print("roles:", [x["role"] for x in m], "| prompt ids", len(r["prompt_ids"]), "| completion ids", len(r["completion_ids"]))
    print("prompt tail:", repr(tok.decode(r["prompt_ids"][-12:])))
    comp = tok.decode(r["completion_ids"])
    print("completion head:", repr(comp[:500]))
    print("completion tail:", repr(comp[-600:]))
    a = m[-1]
    print("target == reasoning + close + content + im_end:", comp == a["reasoning_content"] + "\n</think>\n\n" + a["content"] + "<|im_end|>")
    print("last history assistant turn:", repr(next((x["content"] for x in reversed(m[:-1]) if x["role"] == "assistant"), None))[:400])
