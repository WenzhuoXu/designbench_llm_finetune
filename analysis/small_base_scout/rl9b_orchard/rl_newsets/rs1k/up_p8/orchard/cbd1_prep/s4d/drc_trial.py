# send the finished 98v4d requests to the running Stream 1 27B server, parse and check (thought length not checked here)
import json, sys, urllib.request, concurrent.futures as cf
sys.path.insert(0, sys.argv[1])
import cbd_cond as K
from cbd_common import names_edit
url = sys.argv[3]
R = json.load(open(sys.argv[2]))
def one(r):
    body = {"model": "rl9b", "messages": [{"role": "user", "content": r["content"]}, {"role": "assistant", "content": K.PREFILL}],
            "add_generation_prompt": False, "continue_final_message": True, "max_tokens": r["cap"] + 1024, "seed": 1,
            **K.D_SAMPLING, "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(url + "/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    ch = json.loads(urllib.request.urlopen(req, timeout=3000).read())["choices"][0]
    o = ch["message"].get("content") or ""
    if not o.lstrip().startswith("THOUGHT:"):
        o = K.PREFILL + o
    th, rat = K.parse(o)
    f = []
    if not th: f.append("no thought")
    elif not names_edit(r["family"], th, r["action"]): f.append("naming")
    if not rat: f.append("no rationale")
    if K._ACT_LINE.search(th or "") or K._ACT_LINE.search(rat or ""): f.append("ACTION/PARENT line")
    h = K.cond_reference_v2(th or "") or K.cond_reference_v2(rat)
    if h: f.append("reference (%s)" % h)
    return r, o, ch.get("finish_reason"), th, rat, f
with cf.ThreadPoolExecutor(int(sys.argv[4])) as ex:
    res = list(ex.map(one, R))
for r, o, fin, th, rat, f in res:
    print("#### %s %s %s %s | finish %s | words %d | %s" % (r["family"], r["end"], r["side"], r["turn_id"], fin, len((th or "").split()), f or "PASS"))
for r, o, fin, th, rat, f in res:
    if f:
        print("\n==== FAIL %s %s %s %s\n%s\n...\n%s" % (r["family"], r["side"], r["action"][:200], f, o[:500], o[-700:]))
print("\n==== sample PASS outputs (head/tail)")
seen = set()
for r, o, fin, th, rat, f in res:
    if not f and r["family"] not in seen:
        seen.add(r["family"]); print("\n---- %s %s %s a=%s\n%s\n...\n%s" % (r["family"], r["end"], r["side"], r["action"][:160], o[:700], o[-700:]))
