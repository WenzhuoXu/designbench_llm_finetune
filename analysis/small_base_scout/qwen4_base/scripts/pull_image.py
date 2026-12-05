"""Pull one image manifest (by digest) from Docker Hub into a root filesystem, without docker (drc has none).
Qwen4 base measurement (coordinator 12-05): vllm/vllm-openai:qwen4, linux/amd64 digest
sha256:5db74326d369be645e368454e81e0fd46e5bc0b383996254838bd776ebcd88ae (the image PR #71847 pins).
Layers are fetched from registry-1.docker.io only, sha256-checked, then applied in order with OCI whiteouts.
Device nodes are skipped; ownership is not kept (the rootfs runs under bwrap as the invoking user).
usage: python -I pull_image.py <repo> <manifest digest> <out dir>   -> <out>/rootfs, <out>/config.json, <out>/blobs
"""
import hashlib, json, os, shutil, sys, tarfile, urllib.request

REPO, DIGEST, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
REG = "https://registry-1.docker.io/v2/" + REPO
ACCEPT = ", ".join(["application/vnd.oci.image.manifest.v1+json",
                    "application/vnd.docker.distribution.manifest.v2+json"])


def token():
    u = ("https://auth.docker.io/token?service=registry.docker.io&scope=repository:%s:pull" % REPO)
    return json.loads(urllib.request.urlopen(u, timeout=60).read())["token"]


def get(path, accept=None, stream_to=None):
    req = urllib.request.Request(REG + path, headers={"Authorization": "Bearer " + token(),
                                                      **({"Accept": accept} if accept else {})})
    r = urllib.request.urlopen(req, timeout=600)
    if stream_to is None:
        return r.read()
    h = hashlib.sha256()
    with open(stream_to + ".part", "wb") as f:
        while True:
            b = r.read(1 << 22)
            if not b:
                break
            h.update(b); f.write(b)
    return h.hexdigest()


os.makedirs(OUT + "/blobs", exist_ok=True)
man_raw = get("/manifests/" + DIGEST, ACCEPT)
assert "sha256:" + hashlib.sha256(man_raw).hexdigest() == DIGEST, "manifest digest mismatch"
man = json.loads(man_raw)
open(OUT + "/manifest.json", "wb").write(man_raw)
cfg_raw = get("/blobs/" + man["config"]["digest"])
assert "sha256:" + hashlib.sha256(cfg_raw).hexdigest() == man["config"]["digest"], "config digest mismatch"
open(OUT + "/config.json", "wb").write(cfg_raw)
layers = man["layers"]
print(f"{len(layers)} layers, {sum(l['size'] for l in layers):,} bytes", flush=True)
for i, l in enumerate(layers):
    d = l["digest"]; p = OUT + "/blobs/" + d.replace(":", "_")
    if os.path.exists(p) and os.path.getsize(p) == l["size"]:
        continue
    for attempt in range(5):
        try:
            got = get("/blobs/" + d, stream_to=p)
            if "sha256:" + got == d:
                os.replace(p + ".part", p); break
            print(f"layer {i} digest mismatch (attempt {attempt})", flush=True)
        except Exception as e:  # network: retry
            print(f"layer {i} attempt {attempt}: {type(e).__name__}: {e}", flush=True)
    else:
        sys.exit(f"layer {i} {d} failed")
    print(f"layer {i + 1}/{len(layers)} {l['size']:,} ok", flush=True)

root = OUT + "/rootfs.tmp"
shutil.rmtree(root, ignore_errors=True); os.makedirs(root)


def rm(path):
    if os.path.islink(path) or os.path.isfile(path):
        os.unlink(path)
    elif os.path.isdir(path):
        shutil.rmtree(path)


def safe(name):
    n = os.path.normpath(name.lstrip("/"))
    return None if n.startswith("..") or n == "." else n


for i, l in enumerate(layers):
    p = OUT + "/blobs/" + l["digest"].replace(":", "_")
    with tarfile.open(p, "r:*") as tf:
        for m in tf:
            n = safe(m.name)
            if n is None:
                continue
            d, b = os.path.split(n)
            if b == ".wh..wh..opq":                       # opaque dir: drop what lower layers put there
                full = os.path.join(root, d)
                if os.path.isdir(full) and not os.path.islink(full):
                    for c in os.listdir(full):
                        rm(os.path.join(full, c))
                continue
            if b.startswith(".wh."):                      # whiteout of one entry
                rm(os.path.join(root, d, b[4:]))
                continue
            if m.ischr() or m.isblk() or m.isfifo():
                continue
            full = os.path.join(root, n)
            if os.path.lexists(full) and not (m.isdir() and os.path.isdir(full) and not os.path.islink(full)):
                rm(full)
            m.name = n
            if m.islnk():
                m.linkname = safe(m.linkname) or m.linkname
            m.mode = (m.mode | 0o200) & 0o7777            # keep files writable by the owner
            if m.isdir():
                m.mode |= 0o700
            try:
                tf.extract(m, root, set_attrs=not m.issym(), numeric_owner=True, filter="fully_trusted")
            except PermissionError:
                pass
            except OSError as e:
                if m.islnk():                             # hard link to a whited-out target
                    print(f"hardlink skipped {m.name} -> {m.linkname}: {e}", flush=True)
                else:
                    raise
    print(f"applied layer {i + 1}/{len(layers)}", flush=True)
if os.path.exists(OUT + "/rootfs"):
    shutil.rmtree(OUT + "/rootfs")
os.replace(root, OUT + "/rootfs")
print("rootfs ready", OUT + "/rootfs", flush=True)
