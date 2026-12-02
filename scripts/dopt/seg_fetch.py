"""Segmented, resumable download of a Zenodo record's large files (Zenodo caps each connection near 1 MB/s; parallel
byte ranges add up). Each file: SEG-byte ranges fetched by a thread pool into <dir>/.seg/<file>/<index>, a segment is
complete when its size matches; the segments are joined into <dir>/<file> and checked against Zenodo's md5.
fetch_sources.py then finds the finished files, re-checks them and writes the source's _files.tsv / _source.json.

    python3 seg_fetch.py --rec 21759759 --dir DIR [--workers 24] [--seg 67108864] [--only NAME ...]
"""
import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import subprocess
import time
import urllib.request

UA = "dopt-ingest/0.1"


def get_json(url):
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read().decode())


def fetch_range(url, a, b, out):
    want = b - a + 1
    if os.path.exists(out) and os.path.getsize(out) == want:
        return
    for i in range(12):
        have = os.path.getsize(out) if os.path.exists(out) else 0
        if have > want:
            os.remove(out)
            have = 0
        if have == want:
            return
        rc = subprocess.call(["curl", "-fsSL", "-A", UA, "--connect-timeout", "60", "--speed-time", "120",
                              "--speed-limit", "10000", "-r", "%d-%d" % (a + have, b), "-o", out + ".tmp", url])
        if rc == 0 and os.path.exists(out + ".tmp"):
            with open(out, "ab") as fo, open(out + ".tmp", "rb") as fi:
                while True:
                    buf = fi.read(1 << 22)
                    if not buf:
                        break
                    fo.write(buf)
            os.remove(out + ".tmp")
            continue
        time.sleep(10 * (i + 1))
    if not (os.path.exists(out) and os.path.getsize(out) == want):
        raise RuntimeError("segment failed %s %d-%d" % (url, a, b))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rec", required=True)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--seg", type=int, default=64 << 20)
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    rec = get_json("https://zenodo.org/api/records/%s" % a.rec)
    files = sorted(rec["files"], key=lambda f: -f["size"])
    if a.only:
        files = [f for f in files if f["key"] in a.only]
    jobs = []
    for f in files:
        out = os.path.join(a.dir, f["key"])
        if os.path.exists(out) and os.path.getsize(out) == f["size"]:
            continue
        sd = os.path.join(a.dir, ".seg", f["key"])
        os.makedirs(sd, exist_ok=True)
        for i, s in enumerate(range(0, f["size"], a.seg)):
            jobs.append((f["links"]["self"], s, min(s + a.seg, f["size"]) - 1, os.path.join(sd, "%06d" % i)))
    print("segments to fetch: %d" % len(jobs), flush=True)
    t0 = time.time()
    with cf.ThreadPoolExecutor(a.workers) as ex:
        for k, _ in enumerate(ex.map(lambda j: fetch_range(*j), jobs)):
            if (k + 1) % 50 == 0:
                print("  %d / %d segments, %.0f s" % (k + 1, len(jobs), time.time() - t0), flush=True)
    for f in files:
        out = os.path.join(a.dir, f["key"])
        if os.path.exists(out) and os.path.getsize(out) == f["size"]:
            print("[%s] present" % f["key"], flush=True)
            continue
        sd = os.path.join(a.dir, ".seg", f["key"])
        segs = sorted(os.listdir(sd))
        h = hashlib.md5()
        with open(out + ".join", "wb") as fo:
            for s in segs:
                with open(os.path.join(sd, s), "rb") as fi:
                    while True:
                        buf = fi.read(1 << 22)
                        if not buf:
                            break
                        h.update(buf)
                        fo.write(buf)
        algo, exp = f["checksum"].split(":", 1)
        ok = h.hexdigest() == exp and os.path.getsize(out + ".join") == f["size"]
        print("[%s] joined %d segments, md5 %s" % (f["key"], len(segs), "ok" if ok else "MISMATCH"), flush=True)
        if ok:
            os.replace(out + ".join", out)
            for s in segs:  # segment files of a verified file are this script's own scratch
                os.remove(os.path.join(sd, s))
    print("SEG_FETCH_DONE %.0f s" % (time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
