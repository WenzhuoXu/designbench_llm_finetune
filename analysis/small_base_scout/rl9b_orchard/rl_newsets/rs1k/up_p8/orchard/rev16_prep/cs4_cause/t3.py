"""t3.py: T3. Held-out: moves after the first feasible design (part (b)) by verb, size, outcome, think. Corpus: the same for the taught moves, by source and phase."""
import collections, glob, json, os, re, statistics as S
import e1
med = lambda v: S.median(v) if v else float("nan"); mean = lambda v: sum(v) / len(v) if v else float("nan")
R9 = e1.R9
V = re.compile(r"(SET_RADIUS|SET_MATERIAL|INSTALL_MEMBER|REMOVE_MEMBER|MOVE_JOINT|SCALE_\w+)\(")
AR = {"cs3": R9 + "/rs1_prep/start_ref/cs3/T3", "cs4": R9 + "/cs4_eval/meas/runs/sft/episodes_T3/cs4_qwen35_9b_ft1", "fcr1g17": R9 + "/fcr1_eval/meas/runs/sft/episodes_T3/fcr1_qwen35_9b_g17"}
def tab(name, s):
    n = len(s); c = sum((collections.Counter(x["v"]) for x in s), collections.Counter()); t = sum(c.values()) or 1
    o = f"{name:28s} n {n:5d} | edits per move med {med([sum(x['v'].values()) for x in s]):.0f} mean {mean([sum(x['v'].values()) for x in s]):.1f} | moves with " + " ".join(f"{k.split('_')[-1].lower()} {mean([x['v'].get(k, 0) > 0 for x in s]):.2f}" for k in ("SET_RADIUS", "SET_MATERIAL", "INSTALL_MEMBER", "REMOVE_MEMBER", "MOVE_JOINT")) + f" | newest {mean([x['newest'] for x in s]):.2f} | think {med([x['think'] for x in s if x['think'] is not None]):.0f}"
    return o
if __name__ == "__main__":
    P = collections.defaultdict(list); E = collections.defaultdict(list); O = open("t3.jsonl", "w")
    for a, d in AR.items():
        for p in sorted(glob.glob(d + "/*.jsonl")):
            H, N, D = e1.load(p) if False else (None, None, None)
            recs = [json.loads(l) for l in open(p)]
            N = {}; inc = None; o0 = None; curve = []; ff = None; solves = 0
            for r in recs[1:]:
                n = r.get("node")
                if r["type"] != "decision":
                    if n: N[n["id"]] = n
                    if n and n.get("result") and n["result"].get("feasible"): inc = o0 = n["result"]["objective"]; ff = 0
                    continue
                q = r["reply"]; q = q["draws"][r.get("executed_draw") or 0] if "draws" in q else q
                o = r["outcome"]; at = o.get("action_text") or ""
                x = dict(arm=a, ep=os.path.basename(p)[:-6], call=o.get("call"), kind=o["kind"], think=q.get("think_tokens"), after=inc is not None, v=dict(collections.Counter(V.findall(at))), action=at, shown=r.get("shown"), parent=o.get("parent"))
                if n and n["id"] not in N and n.get("result"):
                    par = N.get(o["parent"]); res = n["result"]
                    x.update(newest=o["parent"] == max(N), pfeas=bool(par and par["result"] and par["result"]["feasible"]), feas=bool(res["feasible"]), obj=res["objective"], pobj=par["result"]["objective"] if par and par.get("result") else None, inc=inc)
                    x["fails"] = [c["name"] for c in res["constraints"] if c["margin"] is None or c["margin"] < 0]
                    x["better"] = bool(res["feasible"] and (inc is None or res["objective"] < inc))
                    x["gain"] = (inc - res["objective"]) / inc if x["better"] and inc else 0.0
                    N[n["id"]] = n
                    if x["better"]:
                        inc = res["objective"]
                        if ff is None: ff = x["call"]
                    if n: solves += 1
                P[a].append(x); O.write(json.dumps(x) + "\n")
            E[a].append(dict(ep=os.path.basename(p)[3:-6], ff=ff, inc=inc, n=solves))
    for lab, f in (("after the first feasible design", lambda x: x["after"]), ("before it", lambda x: not x["after"])):
        print("== held-out,", lab)
        for a, s in P.items():
            s = [x for x in s if f(x)]; k = [x for x in s if "feas" in x]
            print(tab(a, k))
            print(f"    other kinds {dict(collections.Counter(x['kind'] for x in s if 'feas' not in x))} | feasible result {mean([x['feas'] for x in k]):.3f} | better {mean([x['better'] for x in k]):.3f}, gain when better med {med([x['gain'] for x in k if x['better']]):.4f} mean {mean([x['gain'] for x in k if x['better']]):.4f} | parent feasible {mean([x['pfeas'] for x in k]):.2f}; from feasible parent: feasible {mean([x['feas'] for x in k if x['pfeas']]):.2f}; from infeasible parent: feasible {mean([x['feas'] for x in k if not x['pfeas']]):.2f} | asked cut from feasible parent med {med([(x['pobj'] - x['obj']) / x['pobj'] for x in k if x['pfeas'] and x['obj'] and x['pobj']]):.3f}")
            print("    broken specs:", dict(collections.Counter(tuple(x["fails"]) for x in k).most_common(5)))
    print("== better moves by what they contain (after first feasible): share of moves, share better, sum of gains per episode")
    for a, s in P.items():
        k = [x for x in s if x["after"] and "feas" in x]
        for nm, f in (("joint", lambda v: v.get("MOVE_JOINT")), ("install/remove, no joint", lambda v: (v.get("INSTALL_MEMBER") or v.get("REMOVE_MEMBER")) and not v.get("MOVE_JOINT")), ("material, none of these", lambda v: v.get("SET_MATERIAL") and not (v.get("INSTALL_MEMBER") or v.get("REMOVE_MEMBER") or v.get("MOVE_JOINT"))), ("radius only", lambda v: set(v) == {"SET_RADIUS"})):
            z = [x for x in k if f(x["v"])]
            print(f"  {a:8s} {nm:26s} {len(z) / len(k):.2f} better {mean([x['better'] for x in z]):.3f} gain sum/episode {sum(x['gain'] for x in z) / 30:.4f}")
    print("== incumbent mass relative to cs3 arm's at calls after first feasible; by call band: better share, think")
    for a, s in P.items():
        for lo, hi in ((1, 5), (6, 10), (11, 20), (21, 40)):
            k = [x for x in s if x["after"] and "feas" in x and lo <= x["call"] <= hi]
            print(f"  {a:8s} calls {lo}-{hi}: n {len(k)} better {mean([x['better'] for x in k]):.3f} gain sum/ep {sum(x['gain'] for x in k) / 30:.4f} think {med([x['think'] for x in k]):.0f} edits {mean([sum(x['v'].values()) for x in k]):.1f} joint {mean([bool(x['v'].get('MOVE_JOINT')) for x in k]):.2f} topo {mean([bool(x['v'].get('INSTALL_MEMBER') or x['v'].get('REMOVE_MEMBER')) for x in k]):.2f}")
    # corpus
    from c3 import w
    G = collections.defaultdict(list); TOK = collections.Counter(); AP = re.compile(r"ACTION:\s*(.*?)\s*\n\s*PARENT:\s*#(\d+)", re.S)
    for f in sorted(glob.glob("x/*")):
        n = f.split("/")[-1].split(".")[0]
        for l in open(f):
            r = json.loads(l); TOK[n] += r["sup"]
            if r["fam"] != "T3": continue
            ms = r["messages"]; m = AP.search(ms[-1]["content"])
            if not m: continue
            ids = [int(i) for x in ms[1:-1] if x["role"] == "user" for i in re.findall(r"(?:design #|^#)(\d+)(?: =| \()", x["content"], re.M)]
            nofe = "no feasible design yet" in ms[-2]["content"]
            ls = ms[-2]["content"].split("INCUMBENT")[0]
            G[(n, w(r), "before feasible" if nofe else "after feasible")].append(dict(v=dict(collections.Counter(V.findall(m[1]))), newest=int(m[2]) == max(ids or [0]), think=r["sup"], sup=r["sup"], call=r.get("call") or 0, prob=r["problem_id"], last="yes" if "FEASIBLE: yes" in ls else "no", h=r.get("h"), key=(r["problem_id"], r.get("episode_id"), r.get("j"), m[1])))
    print("== corpus T3 rows (think column = supervised tokens of the row)")
    for k, s in sorted(G.items()):
        print(tab(" ".join(k), s)); print(f"    share of the corpus' supervised tokens {sum(x['sup'] for x in s) / TOK[k[0]]:.3f}; problems {len({x['prob'] for x in s})}; distinct moves {len({x['key'] for x in s})}; call med {med([x['call'] for x in s])} <=5 {mean([x['call'] <= 5 for x in s]):.2f}; last reading feasible {mean([x['last'] == 'yes' for x in s]):.2f}")
