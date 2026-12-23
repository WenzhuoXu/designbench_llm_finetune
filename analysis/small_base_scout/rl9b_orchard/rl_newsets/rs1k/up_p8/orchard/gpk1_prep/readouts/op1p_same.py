"""op1p_same.py OLD_IMPL NEW_IMPL: one_pass of both t1tree.py files on random deterministic landscapes (stand-in solver, no
ngspice): the new file under 8 concurrent runs sharing 48 slots, the old file sequential. Same path, best, calls, end design."""
import importlib.util
import multiprocessing as mp
import os
import random
import sys
import tempfile
import time


def load(p, name):
    s = importlib.util.spec_from_file_location(name, os.path.join(p, "dopt_rl", "t1tree.py"))
    m = importlib.util.module_from_spec(s)
    sys.modules[name] = m
    s.loader.exec_module(m)
    return m


sys.path[:0] = [sys.argv[2], os.environ["HARN"]]
from dopt.env import Result  # noqa: E402
old, new = load(sys.argv[1], "t1_old"), load(sys.argv[2], "t1_new")


class E:
    verb = "SET_W"

    def __init__(self, i, v):
        self.args, self.v = (f"M{i}", v), v

    def text(self):
        return f"SET_W({self.args[0]}, {self.v})"


class Env:
    def __init__(self, seed, n, zz):
        self.seed, self.n, self.zz = seed, n, zz

    def legal_edits(self, d, rng=None):
        return [E(i, round(d[i] * f, 6)) for i in range(self.n) for f in (0.8, 1.25) if 0.3 < d[i] * f < 3.0]

    def key(self, d):
        return repr(d)

    def apply(self, d, e):
        x = list(d)
        x[int(e.args[0][1:])] = e.v
        return x, None

    def solve(self, d):
        time.sleep(self.zz)
        r = random.Random(f"{self.seed}|{d}")
        bad = r.random() < 0.1
        return Result(None if bad else 100 + 10 * r.random() + 3 * sum(d), [], not bad and r.random() < 0.8, {}, "x" if bad else None, 0.0)


def run(a):
    seed, zz = a
    n = random.Random(seed).randint(3, 28)
    env = Env(seed, n, zz)
    d = [1.0] * n
    st = env.solve(d)
    k = ("path", "best_obj", "calls", "best_design", "params")
    old._PAR.clear()
    o = old.one_pass(env, d, st, "max")
    new._PAR.clear()
    new._PAR.update(env=env, w=15)
    q = new.one_pass(env, d, st, "max")
    if new._PAR.get("pool"):
        new._PAR["pool"].terminate()
    new._share_end()
    return all(o[x] == q[x] for x in k), q["spec_w_max"], q["solves_run"] / max(1, q["calls"]), o["calls"], len(o["path"])


if __name__ == "__main__":
    t = tempfile.mkdtemp()
    os.environ.update(DOPT_LS_SLOT_DIR=t, DOPT_LS_SLOTS="48")
    ps = []
    q = mp.Queue()

    def w(k):
        for s in range(k, 160, 8):
            q.put(run((s, 0.002)))
    for k in range(8):
        p = mp.Process(target=w, args=(k,))
        p.start()
        ps.append(p)
    r = [q.get(timeout=240) for _ in range(160)]
    [p.join() for p in ps]
    print("same", sum(x[0] for x in r), "of", len(r), "| widest round", max(x[1] for x in r), "min", min(x[1] for x in r),
          "| solves per counted", round(sum(x[2] for x in r) / len(r), 2), "| calls", min(x[3] for x in r), max(x[3] for x in r),
          "| accepted", sum(x[4] for x in r), "| run files left", len([f for f in os.listdir(t) if f.startswith("op1p_")]))
