import json, re, sys
B = sys.argv[1]
b = [json.loads(l) for l in open(B + "/bridges.jsonl")]
LEAK2 = re.compile(r"propos|suggest|the (given|chosen|stated|planned|decided) (action|move|call)|the action (is|was) |"
                   r"go with (it|the action|this action)|note says|predetermined|pre-?decided|the answer is", re.I)
NUM = re.compile(r"-?\d+(?:\.\d+)?")
n = 0
for i, e in enumerate(b):
    act_nums = set(NUM.findall(e["a_action"]))
    for k, g in enumerate(e["guided"]):
        n += 1
        z = g["z"]
        hits = sorted({m.group(0).lower() for m in LEAK2.finditer(z)})
        tail = z[-600:]
        # numbers in the last 600 chars of the thinking and in the rationale that equal an action argument
        nz = set(NUM.findall(tail)) & act_nums
        rat = g["answer"].split("\nACTION:")[0]
        nr = set(NUM.findall(rat)) & act_nums
        args = sorted({x for x in act_nums if "." in x or len(x) > 1})
        print(f"{i+1:2d}.{k} {e['cell']:14s} {e['problem_id']:20s} leak={hits} action_args={args[:6]} "
              f"args_in_think_tail={sorted(nz)[:6]} args_in_rationale={sorted(nr)[:6]}")
print("texts", n)
