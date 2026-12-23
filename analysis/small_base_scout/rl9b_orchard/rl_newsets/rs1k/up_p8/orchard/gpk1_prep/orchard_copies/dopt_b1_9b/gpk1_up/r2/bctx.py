import json, re, sys
B = sys.argv[1]
b = [json.loads(l) for l in open(B + "/bridges.jsonl")]
LEAK2 = re.compile(r"propos|suggest|the (given|chosen|stated|planned|decided) (action|move|call)|the action (is|was) |"
                   r"go with (it|the action|this action)|note says|predetermined|pre-?decided|the answer is", re.I)
for i, e in enumerate(b):
    for k, g in enumerate(e["guided"]):
        z = g["z"]
        for m in LEAK2.finditer(z):
            s = z[max(0, m.start() - 110):m.end() + 70].replace("\n", " ")
            print(f"{i+1}.{k} | ...{s}...")
