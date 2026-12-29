"""The think-budget stop of JOB1_SPEC_final.md 2A for a running diag1 arm: think_budget above the line on the last two updates -> RUN/STOP_REQUEST,
the stage's own stop file. The stage's test looks for records of mode gpg_diag1; the trainer writes gpg_tlc17, so that test never fires.
Reads RUN/progress.jsonl only; writes RUN/STOP_REQUEST and nothing else. Ends when the arm is done or stopped. argv: RUN [LINE]"""
import json, os, sys, time
RUN, LINE = sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 0.15
def last_two():
    d = {}
    try:
        for ln in open(RUN + "/progress.jsonl"):
            try: r = json.loads(ln)
            except ValueError: continue
            if r.get("mode") in ("gpg_tlc17", "gpg_diag1") and r.get("think_budget") is not None: d[int(r["step"])] = float(r["think_budget"])
    except OSError: pass
    return [(k, d[k]) for k in sorted(d)[-2:]]
seen = None
while not os.path.exists(RUN + "/DONE") and not os.path.exists(RUN + "/STOP_REQUEST"):
    v = last_two()
    if v != seen: print(time.strftime("%F %T"), v, flush=True); seen = v
    if len(v) == 2 and v[1][0] == v[0][0] + 1 and all(x > LINE for _, x in v):
        t = "think stop: think_budget %.3f, %.3f > %g at updates %d, %d" % (v[0][1], v[1][1], LINE, v[0][0], v[1][0])
        with open(RUN + "/STOP_REQUEST.tmp", "w") as f: f.write(t + "\n")
        os.replace(RUN + "/STOP_REQUEST.tmp", RUN + "/STOP_REQUEST"); print(time.strftime("%F %T"), t, flush=True); break
    time.sleep(60)
print(time.strftime("%F %T"), "watch ends", flush=True)
