"""Time build_sgo_pools.one_stage on single stored windows (pool-build speed readout; no output besides stdout).
usage (as run_pools.sh, env + PYTHONPATH): python probe_pool_one.py STAGE_JSON [STAGE_JSON ...]"""
import json
import os
import sys
import time

import build_sgo_pools as B


def main():
    for sj in sys.argv[1:]:
        st = json.load(open(sj))
        t0 = time.time()
        from dopt_rl import t1tree
        s0 = dict(t1tree.STATS)
        r = B.one_stage({"stage": st, "root": os.path.basename(os.path.dirname(sj)), "src": "probe", "pm": []})
        out = r[0]
        print(json.dumps({"stage": sj[-60:], "mode": st.get("mode"), "branches": len(st.get("branches") or []),
                          "wall_s": round(time.time() - t0, 1), "t1stats": {k: t1tree.STATS[k] - s0.get(k, 0) for k in t1tree.STATS},
                          "skip": out.get("skip"), "R_T": (out.get("entry") or {}).get("R_T"),
                          "cell": (out.get("entry") or {}).get("cell"), "error": (out.get("error") or "")[-600:]}), flush=True)


if __name__ == "__main__":
    main()
