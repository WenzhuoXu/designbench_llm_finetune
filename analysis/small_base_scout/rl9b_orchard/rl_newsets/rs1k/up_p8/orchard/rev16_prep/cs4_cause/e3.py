"""e3.py: every stored checkpoint on the same 12 held-out T1pub episodes: feasible episodes, first feasible call, think median; by problem."""
import glob, os, statistics as S, collections
import e1
R9 = e1.R9
A = dict(e1.ARMS)
for d in sorted(glob.glob(R9 + "/*_eval/meas/runs/sft/episodes_T1pub/*") + glob.glob(R9 + "/path_eval/meas_ref_lab27s8/**/episodes_T1pub/*", recursive=True) + glob.glob(R9 + "/rs1_prep/start_ref/*/T1pub")):
    if os.path.isdir(d) and d not in A.values(): A[d.replace(R9 + "/", "").split("/")[0] + ":" + (os.path.basename(d) if "episodes" in d else d.split("/")[-2])] = d
for a, d in A.items():
    F, T, n1, nch = collections.defaultdict(list), [], [], []
    P = sorted(glob.glob(d + "/*.jsonl"))
    if len(P) != 12: print(a, len(P), "files"); continue
    for p in P:
        H, N, D = e1.load(p)
        ff = next((x["call"] for x in D if x.get("feas")), None)
        F[os.path.basename(p)[6:-10]].append(ff)
        pr = [x for x in D if ff is None or (x["call"] or 0) <= ff]
        T += [x["think"] for x in pr if x["think"]]
        nch += [x["nch"] for x in pr if "nch" in x]
        n1.append(next(x["nv"] for x in D if "nv" in x))
    k = [f for v in F.values() for f in v]
    print(f"{a:40s} feasible {sum(f is not None for f in k):2d}/12 think {S.median(T):6.0f} nch mean {sum(nch)/len(nch):.2f} multi {sum(x>1 for x in nch)/len(nch):.2f} nv1 {sum(n1)/12:.1f}", dict(F))
