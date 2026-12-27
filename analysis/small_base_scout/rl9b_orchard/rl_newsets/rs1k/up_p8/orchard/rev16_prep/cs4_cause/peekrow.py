import glob, json, sys
corp, fam, writer, phase, idx = sys.argv[1:6]
cap = int(sys.argv[6]) if len(sys.argv) > 6 else 1500
n = 0
for p in sorted(glob.glob(f"x/{corp}.*")):
    for l in open(p):
        r = json.loads(l)
        if r["fam"] != fam or r.get("phase") != phase or (writer != "-" and r.get("writer") != writer): continue
        if n == int(idx):
            print({k: v for k, v in r.items() if k != "messages" and not isinstance(v, (list, dict))})
            m = r["messages"]
            for i, x in enumerate(m):
                if 6 < i < len(m) - 5: continue
                print(f"===== {i} {x['role']} len {len(x['content'])}")
                if x.get("reasoning_content"): print("[THINK]", x["reasoning_content"][:cap * 2], "\n...\n", x["reasoning_content"][-cap:])
                c = x["content"]; print(c if len(c) < 2 * cap else c[:cap] + "\n.....\n" + c[-cap:])
            sys.exit()
        n += 1
