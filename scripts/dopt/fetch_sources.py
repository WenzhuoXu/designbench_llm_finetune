"""W1 data ingest, step 1 (spec_v1 §§1-2, §9): download the open sources at pinned revisions and record, per file,
the url, size, sha256 and the publisher's own checksum check; save each source's licence text.

    python3 fetch_sources.py [--root /project/community/wxu2/dopt] SOURCE [SOURCE ...]   (stdlib only; uses curl, git)

Layout under ROOT/data:
  raw/<source>/...                 training-side sources (T1, T2)
  heldout_sim/raw/<source>/...     EngiBench, evaluation side only; never under raw/
  licences/<source>/...            licence texts as published (plus the generic legal code where the source names a
                                   standard licence without shipping its text)
  <dest>/<source>/_files.tsv       path, url, bytes, sha256, publisher checksum, check result
  <dest>/<source>/_source.json     source metadata (revision, licence id, publisher record), written when complete
Downloads resume (curl -C -) and a finished file is never fetched again, so a requeued job continues where it stopped.
"""
import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.request

UA = "dopt-ingest/0.1"
CC = {"cc-by-4.0": "https://creativecommons.org/licenses/by/4.0/legalcode.txt",
      "cc-by-nc-sa-4.0": "https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode.txt"}

SOURCES = {
    "loadbench": dict(kind="zenodo", rec="21759759", dest="raw", family="T1",
                      role="T1 shared prior evaluations and witnesses (measured ngspice/Sky130 op-amp archives)"),
    "rae2822": dict(kind="zenodo", rec="18958555", dest="raw", family="T2",
                    role="T2 witnesses and failure prior only (spec_v1 §10; XFOIL configurations)"),
    "slic": dict(kind="hf", repo="slic-agent/slic-data", rev="55645752eee51f059a71dc3c248608814dc428ac", dest="raw",
                 family="T1", role="T1 problems: SLIC training cohort only (standard/train, hard/train; validation = half of test_iid); its test cohorts "
                                   "are the SLIC benchmark (spec §8b) and never enter a record",
                 licence_files=["LICENSE.md", "ptm-cards/README.md"]),
    "sky130": dict(kind="hf", repo="pphilip/analog-circuits-sky130", rev="5a859d4c4376b6641367b66f5b125750819f985b",
                   dest="raw", family="T1", role="T1 amplifier rows only (spec_v1 §10; sky130 netlists with ngspice metrics)",
                   licence_files=["LICENSE", "NOTICE", "LICENSES/LICENSE-AnalogGym", "LICENSES/LICENSE-AnalogToBi",
                                  "LICENSES/LICENSE-OCB"]),
    "analoggym": dict(kind="git", url="https://github.com/CODA-Team/AnalogGym",
                      rev="0a9d1390ade361e2b4a2d33181e22367edbb8afc", dest="raw", family="T1",
                      role="T1 problems (AnalogGym topologies and testbenches); no GitHub release exists, so the "
                           "default-branch commit is pinned", licence_files=["LICENSE"]),
    "airfrans": dict(kind="url", url="https://data.isir.upmc.fr/extrality/NeurIPS_2022/Dataset.zip",
                     code=("https://github.com/Extrality/AirfRANS", "6acde648d5a9d81a3a90366abb6c04b7b02fe2a8"),
                     licence="odbl-1.0", dest="raw", family="T2",
                     # the server has no revision: the file is pinned by the sha256 of the 12-02 download
                     sha256="6b301d75dee77fc6c7de6e551c44332be4acc84e30b253e9c60cfa756f6c96db",
                     role="T2 condition ranges only (spec_v1 §10; NACA cases, geometry and condition)"),
    "airfoil_v0": dict(kind="hf", repo="IDEALLab/airfoil_v0", rev="8c97a4306cb7246deb3ec560f0c15d9d1eb66e48",
                       dest="raw", family="T2", role="EXCLUDED (spec_v1 §10: CC BY-NC-SA, transonic, EngiBench data); file kept"),
    "engibench_beams2d": dict(kind="hf", repo="IDEALLab/beams_2d_50_100_v0",
                              rev="ccb64d4f09cf66a5ed9ba2081438d695b9e2438d", dest="heldout_sim", family="heldout_sim",
                              role="EngiBench Beams2D: evaluation side only (split heldout_sim); never in a training path"),
    "engibench_heat2d": dict(kind="hf", repo="IDEALLab/heat_conduction_2d_v0",
                             rev="9f07c1e70d244f783e34a71c96db621173871dc1", dest="heldout_sim", family="heldout_sim",
                             role="EngiBench HeatConduction2D: evaluation side only (split heldout_sim); never in a "
                                  "training path"),
}


def get_json(url):
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    for i in range(6):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return json.loads(r.read().decode())
        except Exception as e:  # transient network errors: retry
            err = e
            time.sleep(15 * (i + 1))
    raise err


def digest(path, algo):
    h = hashlib.new(algo)
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def curl(url, out):
    """Resumable download to out (via out.part); returns when complete. A finished file is kept as is."""
    if os.path.exists(out):
        return
    os.makedirs(os.path.dirname(out), exist_ok=True)
    part = out + ".part"
    for i in range(10):
        rc = subprocess.call(["curl", "-fsSL", "-A", UA, "-C", "-", "--retry", "5", "--retry-delay", "30",
                              "--connect-timeout", "60", "-o", part, url])
        if rc == 0:
            os.replace(part, out)
            return
        if rc == 33:  # server refused the range: start over
            os.remove(part)
        time.sleep(30 * (i + 1))
    raise RuntimeError("download failed: %s" % url)


def fetch_list(items, threads):
    """items: [(url, out, algo, expected)] -> rows [rel-less dicts]."""
    def one(it):
        url, out, algo, expected = it
        for attempt in range(2):
            curl(url, out)
            got = digest(out, algo) if algo else None
            if expected is None or got == expected:
                break
            os.replace(out, out + ".bad%d" % attempt)
        sha = got if algo == "sha256" else digest(out, "sha256")
        return {"url": url, "path": out, "bytes": os.path.getsize(out), "sha256": sha,
                "publisher_checksum": ("%s:%s" % (algo, expected)) if expected else "",
                "check": ("ok" if got == expected else "MISMATCH") if expected else "none published"}
    with cf.ThreadPoolExecutor(threads) as ex:
        return list(ex.map(one, items))


def save_licence(root, name, url, fname):
    d = os.path.join(root, "data", "licences", name)
    os.makedirs(d, exist_ok=True)
    out = os.path.join(d, fname.replace("/", "__"))
    curl(url, out)
    return out


def run(root, name, threads):
    S = SOURCES[name]
    base = os.path.join(root, "data", "raw" if S["dest"] == "raw" else "heldout_sim/raw", name)
    if os.path.exists(os.path.join(base, "_source.json")):
        print("[%s] complete already" % name, flush=True)
        return
    os.makedirs(base, exist_ok=True)
    meta = {"source": name, "kind": S["kind"], "family": S["family"], "role": S["role"], "dest": S["dest"]}
    lic_paths = []
    if S["kind"] == "zenodo":
        rec = get_json("https://zenodo.org/api/records/%s" % S["rec"])
        m = rec["metadata"]
        meta.update(url="https://zenodo.org/records/%s" % S["rec"], doi=rec.get("doi"), title=m.get("title"),
                    version=m.get("version"), licence=(m.get("license") or {}).get("id"),
                    publication_date=m.get("publication_date"), record=rec)
        items = []
        for f in rec["files"]:
            algo, exp = f["checksum"].split(":", 1)
            items.append((f["links"]["self"], os.path.join(base, f["key"]), algo, exp))
        rows = fetch_list(items, threads)
        lic_paths.append(save_licence(root, name, CC[meta["licence"]], meta["licence"] + ".legalcode.txt"))
    elif S["kind"] == "hf":
        info = get_json("https://huggingface.co/api/datasets/%s/revision/%s?blobs=true" % (S["repo"], S["rev"]))
        meta.update(url="https://huggingface.co/datasets/%s/tree/%s" % (S["repo"], S["rev"]), repo=S["repo"],
                    revision=S["rev"], licence=(info.get("cardData") or {}).get("license"),
                    last_modified=info.get("lastModified"), gated=info.get("gated"))
        items = []
        for s in info["siblings"]:
            p = s["rfilename"]
            url = "https://huggingface.co/datasets/%s/resolve/%s/%s" % (S["repo"], S["rev"], p)
            lfs = (s.get("lfs") or {}).get("sha256")
            items.append((url, os.path.join(base, p), "sha256" if lfs else None, lfs))
        rows = fetch_list(items, threads)
        for p in S.get("licence_files", []):
            lic_paths.append(save_licence(root, name, "https://huggingface.co/datasets/%s/resolve/%s/%s" % (
                S["repo"], S["rev"], p), p))
        if meta["licence"] in CC:
            lic_paths.append(save_licence(root, name, CC[meta["licence"]], meta["licence"] + ".legalcode.txt"))
    elif S["kind"] == "git":
        co = os.path.join(base, "checkout")
        if not os.path.isdir(os.path.join(co, ".git")):
            subprocess.check_call(["git", "clone", "-q", S["url"], co])
        subprocess.check_call(["git", "-C", co, "checkout", "-q", S["rev"]])
        tar = os.path.join(base, "%s-%s.tar" % (name, S["rev"][:12]))
        with open(tar, "wb") as fo:
            subprocess.check_call(["git", "-C", co, "archive", "--format=tar", S["rev"]], stdout=fo)
        rows = [{"url": "%s/tree/%s" % (S["url"], S["rev"]), "path": tar, "bytes": os.path.getsize(tar),
                 "sha256": digest(tar, "sha256"), "publisher_checksum": "git:%s" % S["rev"],
                 "check": "commit checked out"}]
        meta.update(url=S["url"], revision=S["rev"], licence="bsd-3-clause")
        for p in S.get("licence_files", []):
            lic_paths.append(save_licence(root, name, "https://raw.githubusercontent.com/%s/%s/%s" % (
                S["url"].split("github.com/")[1], S["rev"], p), p))
    elif S["kind"] == "url":
        rows = fetch_list([(S["url"], os.path.join(base, os.path.basename(S["url"])),
                            "sha256" if S.get("sha256") else None, S.get("sha256"))], 1)
        curl_head = subprocess.run(["curl", "-sSI", "-A", UA, S["url"]], capture_output=True, text=True).stdout
        meta.update(url=S["url"], licence=S["licence"], http_head=curl_head, code_repo=S["code"][0],
                    code_revision=S["code"][1])
        lic_paths.append(save_licence(root, name, "https://raw.githubusercontent.com/%s/%s/LICENSE" % (
            S["code"][0].split("github.com/")[1], S["code"][1]), "LICENSE"))
    meta["licence_texts"] = [{"path": p, "sha256": digest(p, "sha256"), "bytes": os.path.getsize(p)} for p in lic_paths]
    with open(os.path.join(base, "_files.tsv"), "w") as fo:
        fo.write("path\turl\tbytes\tsha256\tpublisher_checksum\tcheck\n")
        for r in rows:
            fo.write("%s\t%s\t%d\t%s\t%s\t%s\n" % (os.path.relpath(r["path"], root), r["url"], r["bytes"], r["sha256"],
                                                   r["publisher_checksum"], r["check"]))
    bad = [r for r in rows if r["check"] == "MISMATCH"]
    meta.update(n_files=len(rows), bytes=sum(r["bytes"] for r in rows), mismatches=len(bad),
                finished=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    tmp = os.path.join(base, "_source.json.tmp")
    with open(tmp, "w") as fo:
        json.dump(meta, fo, indent=1)
    os.replace(tmp, os.path.join(base, "_source.json"))
    print("[%s] %d files, %.3f GB, checksum mismatches %d" % (name, len(rows), meta["bytes"] / 1e9, len(bad)),
          flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/project/community/wxu2/dopt")
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("sources", nargs="+")
    a = ap.parse_args()
    failed = []
    for s in a.sources:
        try:
            run(a.root, s, a.threads)
        except Exception as e:  # keep going with the other sources; report at the end
            print("[%s] FAILED: %r" % (s, e), flush=True)
            failed.append(s)
    print("FETCH_DONE failed=%s" % failed, flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
