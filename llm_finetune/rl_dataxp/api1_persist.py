"""api1's one persistent checkpoint, written IN PLACE into fixed slot files (parent's order 11-29: con1_reserve
slots B.bin, F1.bin, F2.bin, F3.bin on /project/community, whose space must never be released: no rm, no truncate,
no re-create; only dd conv=notrunc oflag=dsync).

Bundle (an uncompressed tar): the checkpoint's fp32 adapter as it is, the optimizer with Adam's exp_avg and
exp_avg_sq cast to bf16 (cast back to fp32 on restore), scheduler, state.json, the rank RNG states, COMPLETE; and
optionally bf16 copies of other adapters (extra/<name>/: those of unfinished background dev reads / refreshes; vLLM
serves LoRA weights in bf16 anyway). The tar is spread over the slot files in order; then the first L bytes of their
concatenation are read back and their sha1 compared; only then the meta file is written:
    <label> <step> <L> <sha1> <time> [extra names]
While a write is in flight the meta file says WRITING (a reader refuses it), so an interrupted write is never
restored; there is only one persistent copy, so the trainer writes it every few steps and pauses before its job's
time limit with a final verified write.

    python -m llm_finetune.rl_dataxp.api1_persist write --ckpt DIR --step N --slots F... --meta META --label L
        [--extra NAME=ADAPTER_DIR ...] [--work DIR] [--copy-meta PATH] [--drop-meta F ...]
    python -m llm_finetune.rl_dataxp.api1_persist restore --slots F... --meta META --label L --dest CKPT_ROOT
        [--extra-dest DIR] [--work DIR]
    python -m llm_finetune.rl_dataxp.api1_persist check --slots F... --meta META
    python -m llm_finetune.rl_dataxp.api1_persist init --slots F... --size BYTES   (new files only, from urandom)
Train env (torch) for write / restore.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import tarfile
import time

CHUNK = 64 << 20


def sha1_file(path: str, limit: int | None = None) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        left = limit
        while left is None or left > 0:
            b = f.read(CHUNK if left is None else min(CHUNK, left))
            if not b:
                break
            h.update(b)
            if left is not None:
                left -= len(b)
    return h.hexdigest()


def sha1_slots(slots: list, length: int) -> str:
    h = hashlib.sha1()
    left = length
    for s in slots:
        with open(s, "rb") as f:
            while left > 0:
                b = f.read(min(CHUNK, left))
                if not b:
                    break
                h.update(b)
                left -= len(b)
        if left <= 0:
            break
    if left > 0:
        raise RuntimeError("slots hold fewer than %d bytes" % length)
    return h.hexdigest()


def write_meta(path: str, text: str) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        f.write(text.rstrip("\n") + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def read_meta(path: str):
    try:
        parts = open(path).read().split()
    except OSError:
        return None
    if len(parts) < 5 or parts[1] == "WRITING":
        return None
    return {"label": parts[0], "step": int(parts[1]), "length": int(parts[2]), "sha1": parts[3], "time": parts[4],
            "extra": parts[5:]}


def cmd_write(a) -> int:
    import torch
    from safetensors.torch import load_file, save_file
    sizes = [os.path.getsize(s) for s in a.slots]
    cap = sum(sizes)
    work = a.work or os.path.dirname(os.path.abspath(a.ckpt))
    stage = os.path.join(work, "persist_stage_%05d" % a.step)
    shutil.rmtree(stage, ignore_errors=True)
    os.makedirs(stage)
    t0 = time.time()
    shutil.copytree(os.path.join(a.ckpt, "adapter"), os.path.join(stage, "adapter"))
    for f in os.listdir(a.ckpt):
        if f in ("scheduler.pt", "state.json", "COMPLETE") or f.startswith("rng_rank"):
            shutil.copy2(os.path.join(a.ckpt, f), os.path.join(stage, f))
    opt = torch.load(os.path.join(a.ckpt, "optimizer.pt"), map_location="cpu", weights_only=False)
    n_cast = 0
    for st in opt.get("state", {}).values():
        for k in ("exp_avg", "exp_avg_sq"):
            if k in st and torch.is_tensor(st[k]) and st[k].dtype == torch.float32:
                st[k] = st[k].to(torch.bfloat16)
                n_cast += 1
    torch.save(opt, os.path.join(stage, "optimizer_bf16.pt"))
    del opt
    names = []
    for spec in a.extra or []:
        name, src = spec.split("=", 1)
        d = os.path.join(stage, "extra", name, "adapter")
        os.makedirs(d)
        sd = load_file(os.path.join(src, "adapter_model.safetensors"))
        save_file({k: v.to(torch.bfloat16) if v.is_floating_point() else v for k, v in sd.items()},
                  os.path.join(d, "adapter_model.safetensors"))
        shutil.copy2(os.path.join(src, "adapter_config.json"), os.path.join(d, "adapter_config.json"))
        names.append(name)
    tar = os.path.join(work, "persist_%05d.tar" % a.step)
    with tarfile.open(tar, "w") as tf:
        tf.add(stage, arcname="step_%05d" % a.step)
    L = os.path.getsize(tar)
    digest = sha1_file(tar)
    shutil.rmtree(stage)
    print("bundle step %d: %d bytes (%.3f GB; capacity %d = %.3f GB), %d moments cast to bf16, extra %s, sha1 %s, "
          "built in %.0f s" % (a.step, L, L / 1e9, cap, cap / 1e9, n_cast, names or "-", digest, time.time() - t0),
          flush=True)
    if L > cap:
        os.remove(tar)
        print("PERSIST_TOO_BIG %d > %d" % (L, cap), flush=True)
        return 3
    for m in a.drop_meta or []:
        if os.path.exists(m):
            os.remove(m)
            print("removed %s" % m, flush=True)
    write_meta(a.meta, "%s WRITING %d" % (a.label, a.step))
    t1 = time.time()
    off = 0
    for s, size in zip(a.slots, sizes):
        n = min(size, L - off)
        if n <= 0:
            break
        subprocess.run(["dd", "if=%s" % tar, "of=%s" % s, "bs=4M", "iflag=skip_bytes,count_bytes", "skip=%d" % off,
                        "count=%d" % n, "conv=notrunc", "oflag=dsync", "status=none"], check=True)
        off += n
    if [os.path.getsize(s) for s in a.slots] != sizes:
        raise RuntimeError("slot sizes changed: %s -> %s" % (sizes, [os.path.getsize(s) for s in a.slots]))
    back = sha1_slots(a.slots, L)
    if back != digest:
        print("PERSIST_VERIFY_FAILED wrote %s read %s" % (digest, back), flush=True)
        return 4
    stamp = time.strftime("%Y-%m-%d_%H:%M:%S")
    text = "%s %d %d %s %s %s" % (a.label, a.step, L, digest, stamp, " ".join(names))
    write_meta(a.meta, text)
    if a.copy_meta:
        write_meta(a.copy_meta, text)
    os.remove(tar)
    print("PERSIST_OK step %d length %d sha1 %s (written and read back in %.0f s)" % (a.step, L, digest, time.time() - t1),
          flush=True)
    return 0


def cmd_restore(a) -> int:
    import torch
    m = read_meta(a.meta)
    if m is None or m["label"] != a.label:
        print("RESTORE_NONE (meta %s: %s)" % (a.meta, open(a.meta).read().strip() if os.path.exists(a.meta) else "missing"))
        return 2
    work = a.work or a.dest
    os.makedirs(work, exist_ok=True)
    tar = os.path.join(work, "restore_%05d.tar" % m["step"])
    left = m["length"]
    h = hashlib.sha1()
    with open(tar, "wb") as fo:
        for s in a.slots:
            with open(s, "rb") as f:
                while left > 0:
                    b = f.read(min(CHUNK, left))
                    if not b:
                        break
                    fo.write(b)
                    h.update(b)
                    left -= len(b)
            if left <= 0:
                break
    if left > 0 or h.hexdigest() != m["sha1"]:
        print("RESTORE_SHA1_MISMATCH meta %s read %s" % (m["sha1"], h.hexdigest()))
        os.remove(tar)
        return 4
    out = os.path.join(work, "restore_tmp")
    shutil.rmtree(out, ignore_errors=True)
    with tarfile.open(tar) as tf:
        tf.extractall(out)
    os.remove(tar)
    src = os.path.join(out, "step_%05d" % m["step"])
    opt = torch.load(os.path.join(src, "optimizer_bf16.pt"), map_location="cpu", weights_only=False)
    for st in opt.get("state", {}).values():
        for k in ("exp_avg", "exp_avg_sq"):
            if k in st and torch.is_tensor(st[k]) and st[k].dtype == torch.bfloat16:
                st[k] = st[k].to(torch.float32)
    torch.save(opt, os.path.join(src, "optimizer.pt"))
    os.remove(os.path.join(src, "optimizer_bf16.pt"))
    extra = os.path.join(src, "extra")
    if os.path.isdir(extra):
        if a.extra_dest:
            os.makedirs(a.extra_dest, exist_ok=True)
            for name in os.listdir(extra):
                d = os.path.join(a.extra_dest, name)
                shutil.rmtree(d, ignore_errors=True)
                shutil.move(os.path.join(extra, name), d)
        shutil.rmtree(extra, ignore_errors=True)
    dst = os.path.join(a.dest, "step_%05d" % m["step"])
    os.makedirs(a.dest, exist_ok=True)
    shutil.rmtree(dst, ignore_errors=True)
    shutil.move(src, dst)
    shutil.rmtree(out, ignore_errors=True)
    print("RESTORE_OK step %d from %d bytes sha1 %s -> %s" % (m["step"], m["length"], m["sha1"], dst))
    return 0


def cmd_init(a) -> int:
    """Create NEW slot files of --size bytes filled from /dev/urandom (incompressible, so the filesystem holds their
    blocks); a file that exists is kept as it is."""
    for s in a.slots:
        if os.path.exists(s):
            print("kept %s (%d bytes)" % (s, os.path.getsize(s)), flush=True)
            continue
        tmp = s + ".init"
        t = time.time()
        with open(tmp, "wb") as fo:
            subprocess.run(["head", "-c", str(a.size), "/dev/urandom"], stdout=fo, check=True)
            fo.flush()
            os.fsync(fo.fileno())
        if os.path.getsize(tmp) != a.size:
            raise RuntimeError("%s holds %d bytes, not %d" % (tmp, os.path.getsize(tmp), a.size))
        os.replace(tmp, s)
        print("created %s (%d bytes) in %.0f s" % (s, a.size, time.time() - t), flush=True)
    return 0


def cmd_check(a) -> int:
    m = read_meta(a.meta)
    if m is None:
        print("no valid meta")
        return 2
    ok = sha1_slots(a.slots, m["length"]) == m["sha1"]
    print("meta %s | slots sha1 %s" % (m, "matches" if ok else "DIFFERS"))
    return 0 if ok else 4


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("write")
    w.add_argument("--ckpt", required=True)
    w.add_argument("--step", type=int, required=True)
    w.add_argument("--slots", nargs="+", required=True)
    w.add_argument("--meta", required=True)
    w.add_argument("--label", default="api1")
    w.add_argument("--extra", nargs="*", default=None)
    w.add_argument("--work", default=None)
    w.add_argument("--copy-meta", default=None)
    w.add_argument("--drop-meta", nargs="*", default=None)
    r = sub.add_parser("restore")
    r.add_argument("--slots", nargs="+", required=True)
    r.add_argument("--meta", required=True)
    r.add_argument("--label", default="api1")
    r.add_argument("--dest", required=True)
    r.add_argument("--extra-dest", default=None)
    r.add_argument("--work", default=None)
    c = sub.add_parser("check")
    c.add_argument("--slots", nargs="+", required=True)
    c.add_argument("--meta", required=True)
    i = sub.add_parser("init")
    i.add_argument("--slots", nargs="+", required=True)
    i.add_argument("--size", type=int, required=True)
    a = ap.parse_args(argv)
    return {"write": cmd_write, "restore": cmd_restore, "check": cmd_check, "init": cmd_init}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
