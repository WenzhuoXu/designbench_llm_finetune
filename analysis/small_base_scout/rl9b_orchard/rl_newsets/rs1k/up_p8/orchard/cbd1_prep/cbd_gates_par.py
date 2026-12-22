"""cbd1: Gates 1-3 over many roots at once (cbd_gates.do_root, unchanged, one root per process).

  python cbd_gates_par.py --stream s1 --roots-dir DIR [DIR ...] --out OUT [--seed SEED ...] [--procs 32]

Per root: OUT/per/<root>.json = {"rec": the root record, "turns": [its turn lines]} (written when the root is done; a
rerun skips it; a root of a --seed dir's per/ is copied instead of recomputed, the same code having made it). At the end
OUT/turns.jsonl and OUT/roots.jsonl hold every root, sorted by root id, as cbd_gates.py would have written them;
cbd_gates.py --out OUT then skips every root already there and writes the summary. OUT/roots.jsonl must not exist yet
(a serial pass owns it once written).
"""
import argparse
import json
import multiprocessing as mp
import os
import shutil
import sys
import tempfile
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed


def _one(rd, stream, tmp_root):
    import cbd_gates
    td = tempfile.mkdtemp(dir=tmp_root)
    try:
        try:
            rec = cbd_gates.do_root(rd, stream, td)
        except Exception:                                   # noqa: BLE001  as cbd_gates.main records it
            rec = {"root": os.path.basename(rd), "stream": stream, "error": traceback.format_exc()[-1500:]}
        tf = os.path.join(td, "turns.jsonl")
        turns = [json.loads(x) for x in open(tf)] if os.path.exists(tf) else []
        return rec, turns
    finally:
        shutil.rmtree(td, ignore_errors=True)


def _write(path, obj):
    tmp = path + ".tmp%d" % os.getpid()
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stream", required=True)
    ap.add_argument("--roots-dir", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", nargs="*", default=[])
    ap.add_argument("--procs", type=int, default=32)
    a = ap.parse_args()
    if os.path.exists(os.path.join(a.out, "roots.jsonl")):
        print("roots.jsonl exists: a serial pass owns", a.out)
        return 0
    per = os.path.join(a.out, "per")
    os.makedirs(per, exist_ok=True)
    tmp_root = os.path.join(a.out, "tmp")
    os.makedirs(tmp_root, exist_ok=True)
    todo = []
    for d in a.roots_dir:
        for rid in sorted(os.listdir(d)):
            rd = os.path.join(d, rid)
            dp = os.path.join(rd, "DONE.json")
            if not os.path.exists(dp):
                continue
            try:
                if json.load(open(dp)).get("stop") == "assigned_orchard":
                    continue
            except Exception:                               # noqa: BLE001  a DONE.json being written: next pass
                continue
            pf = os.path.join(per, rid + ".json")
            if os.path.exists(pf):
                continue
            src = next((os.path.join(s, "per", rid + ".json") for s in a.seed
                        if os.path.exists(os.path.join(s, "per", rid + ".json"))), None)
            if src is not None:
                shutil.copy(src, pf + ".cp")
                os.replace(pf + ".cp", pf)
                continue
            todo.append((rid, rd))
    print(f"gates {a.stream}: {len(todo)} roots to gate", flush=True)
    stop = os.environ.get("CBD_STOP_FILE")
    with ProcessPoolExecutor(a.procs, mp_context=mp.get_context("spawn")) as ex:
        futs = {ex.submit(_one, rd, a.stream, tmp_root): rid for rid, rd in todo}
        for f in as_completed(futs):
            rid = futs[f]
            try:
                rec, turns = f.result()
            except Exception:                               # noqa: BLE001  a worker that died: next pass retries
                print("worker failed", rid, traceback.format_exc()[-600:], flush=True)
                continue
            _write(os.path.join(per, rid + ".json"), {"rec": rec, "turns": turns})
            print(json.dumps({k: rec.get(k) for k in ("root", "admitted", "crossed", "basin_gain", "labels", "skip",
                                                       "error")}), flush=True)
            if stop and os.path.exists(stop):
                for g in futs:
                    g.cancel()
                return 0
    T, R = [], []
    for fn in sorted(os.listdir(per)):
        if fn.endswith(".json"):
            x = json.load(open(os.path.join(per, fn)))
            R.append(x["rec"])
            T.extend(x["turns"])
    for name, rows in (("turns.jsonl", T), ("roots.jsonl", R)):     # roots.jsonl last: its presence means both exist
        tmp = os.path.join(a.out, name + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        os.replace(tmp, os.path.join(a.out, name))
    shutil.rmtree(tmp_root, ignore_errors=True)
    print(f"gates {a.stream}: {len(R)} roots, {len(T)} turns written to {a.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
