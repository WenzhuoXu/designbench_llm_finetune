"""Prints the ACTIONS section and the OBJECTIVE / CONSTRAINTS lines of the system prompt of one row per family in rows_r3
(T1, T2) and of one stored episode prompt for T1pub and T2pub (first decision's context.messages[0]).
  python3 sys_sections.py ROWS_R3_DIR T1PUB_EPISODE T2PUB_EPISODE"""
import ast, json, re, sys

def sections(name, text):
    print("=" * 30, name, len(text))
    for l in text.splitlines():
        if l.startswith(("OBJECTIVE", "CONSTRAINTS", "REQUIREMENTS")):
            print(l[:600])
    m = re.search(r"\n(ACTIONS|EDITS|ACTION GRAMMAR)[^\n]*\n(.*?)(\nCALLS|\nREPLY FORMAT)", text, re.S)
    print(m.group(0)[:4500] if m else text[-4500:])

rows = sys.argv[1]
for fam in ("T1", "T2"):
    with open(f"{rows}/rows_{fam}.jsonl") as f:
        r = json.loads(f.readline())
    sections(f"rows_r3 {fam} {r['problem_id']}", r["messages"][0]["content"])
for p in sys.argv[2:]:
    for l in open(p):
        d = json.loads(l)
        if d.get("type") == "decision" and (d.get("context") or {}).get("messages"):
            ms = d["context"]["messages"]
            ms = ast.literal_eval(ms) if isinstance(ms, str) else ms
            sections(p.split("/")[-1], ms[0]["content"])
            break
