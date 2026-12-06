#!/usr/bin/env python3
"""Trace side of the Colab train-pool endpoints (colab/colab_side.py), one or more Colab runtimes.
Nothing secret is printed or logged.

Files on trace:
  ~/.colab_pair   one line per runtime: "<tunnel URL> <one-time pairing code>", both printed by that runtime's cell
                  (written by the coordinating session). After a tunnel restart the line's URL is replaced.
  ~/.colab_vllm   line 1: the serving URLs, comma-separated (dopt/llm.py dispatches each decision to the least-loaded
                  one); line 2: the API key, generated here (newkey) and handed to every runtime once through
                  /dopt/pair; chmod 600. dopt/llm.py reads the key from it through DOPT_ENDPOINT_FILE.
One merge only: the first runtime gets the adapter (<run>/final/*) and merges; its merged dir (merged/*) is copied to trace (--merged-dir,
verified against its SHA1SUMS) and uploaded to any further runtime, so every runtime serves byte-identical weights.

  colab_ctl.py newkey --marker PATH        new key in ~/.colab_vllm unless PATH exists (then touches PATH)
  colab_ctl.py ensure [--quick] --adapter DIR --merge-script PATH --want-sha1 SHA1 --merged-dir DIR
                     [--wait-min N] [--sums-out PATH]
      one pass (--quick) or passes until >= 1 runtime serves: pair, upload (adapter to the first runtime, the merged
      dir to the others), copy the merged dir to trace (--quick passes only), write ~/.colab_vllm line 1.
      Exit 0 >= 1 serving, 4 none serving (timeout / quick), 5 the first runtime reports an error.
  colab_ctl.py status       one line per runtime
  colab_ctl.py shutdown     every runtime stops vLLM and the tunnel and deletes itself
"""
import argparse, hashlib, json, os, secrets, sys, time, urllib.error, urllib.request

PAIRF = os.path.expanduser("~/.colab_pair")
EPF = os.path.expanduser("~/.colab_vllm")
PART = 64 * 1024 * 1024
RANGE = 256 * 1024 * 1024


def say(msg):
    print(time.strftime("%F %T ") + msg, flush=True)


def lines(p):
    try:
        return [l.strip() for l in open(p).read().splitlines()]
    except OSError:
        return []


def pairs():
    out = []
    for l in lines(PAIRF):
        f = l.split()
        if f and f[0].startswith("https://"):
            out.append((f[0].rstrip("/"), f[1] if len(f) > 1 else ""))
    return out


def get_key():
    e = lines(EPF)
    return e[1] if len(e) > 1 and len(e[1]) >= 24 else None


def write_ep(urls, key):
    tmp = EPF + ".tmp"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(",".join(urls) + "\n" + key + "\n")
    os.chmod(tmp, 0o600)
    os.replace(tmp, EPF)


def call(url, path, key=None, data=None, timeout=120, raw=False, ctype="application/json", headers=None):
    h = {"Content-Type": ctype, **(headers or {})}
    if key:
        h["Authorization"] = "Bearer " + key
    body = data if (data is None or isinstance(data, bytes)) else json.dumps(data).encode()
    req = urllib.request.Request(url + path, data=body, headers=h, method="POST" if body is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            b = r.read()
            return r.status, (b if raw else json.loads(b or b"{}"))
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read() or b"{}")
        except ValueError:
            return e.code, {}


def authorise(url, code, key):
    """Status of one runtime with our key, pairing it first when it is unpaired; None when unusable."""
    try:
        c, st = call(url, "/dopt/status", key, timeout=30)
        if c == 200:
            return st
        if c == 401 and code:
            c, r = call(url, "/dopt/pair", data={"code": code, "key": key}, timeout=30)
            if c == 200 and r.get("ok"):
                say("paired %s" % url)
                c, st = call(url, "/dopt/status", key, timeout=30)
                return st if c == 200 else None
            say("pairing %s refused (HTTP %d): the line needs that runtime's current pairing code" % (url, c))
    except (urllib.error.URLError, OSError, ValueError) as ex:
        say("%s not answering: %s" % (url, type(ex).__name__))
    return None


def push(url, key, files):
    """files: {remote name: local path}; 64 MB parts with sha256 (the quick tunnel caps bodies at 100 MB), then a
    manifest; Colab assembles in a thread and reports through /dopt/status."""
    man = {}
    for name, path in files.items():
        h, i = hashlib.sha1(), 0
        with open(path, "rb") as f:
            while True:
                b = f.read(PART)
                if not b and i > 0:
                    break
                h.update(b)
                q = "/dopt/upload?name=%s&part=%d&sha256=%s" % (name, i, hashlib.sha256(b).hexdigest())
                for attempt in range(6):
                    try:
                        c, r = call(url, q, key, data=b, timeout=600, ctype="application/octet-stream")
                        if c == 200:
                            break
                        say("upload %s part %d: HTTP %d %s" % (name, i, c, str(r)[:200]))
                    except (urllib.error.URLError, OSError) as ex:
                        say("upload %s part %d: %s" % (name, i, type(ex).__name__))
                    time.sleep(10 * (attempt + 1))
                else:
                    return False
                i += 1
                if not b:
                    break
        man[name] = {"parts": i, "sha1": h.hexdigest()}
    c, r = call(url, "/dopt/manifest", key, data={"files": man}, timeout=120)
    say("manifest to %s: HTTP %d %s (%d files)" % (url, c, json.dumps(r)[:200], len(man)))
    return c == 200 and r.get("ok")


def parse_sums(text):
    out = {}
    for l in text.splitlines():
        f = l.split(None, 1)
        if len(f) == 2:
            rel = f[1].strip()
            out[rel[2:] if rel.startswith("./") else rel] = f[0]
    return out


def pull(url, key, dst, sums_out):
    """Copies the runtime's served merged dir to dst (256 MB ranges), each file checked against its SHA1SUMS."""
    c, b = call(url, "/dopt/sums", key, raw=True, timeout=60)
    if c != 200:
        return False
    text = b.decode()
    sums = parse_sums(text)
    os.makedirs(dst, exist_ok=True)
    t0, total = time.time(), 0
    for rel, want in sorted(sums.items()):
        p = os.path.join(dst, rel)
        if os.path.exists(p) and hashlib.sha1(open(p, "rb").read()).hexdigest() == want:
            continue
        os.makedirs(os.path.dirname(p), exist_ok=True)
        h, off = hashlib.sha1(), 0
        with open(p + ".tmp", "wb") as f:
            while True:
                ok = False
                for attempt in range(6):
                    try:
                        c, chunk = call(url, "/dopt/merged?name=%s" % rel, key, raw=True, timeout=900,
                                        headers={"Range": "bytes=%d-%d" % (off, off + RANGE - 1)})
                        if c in (200, 206):
                            ok = True
                            break
                        if c == 416:            # past the end
                            chunk, ok = b"", True
                            break
                        say("pull %s @%d: HTTP %d" % (rel, off, c))
                    except (urllib.error.URLError, OSError) as ex:
                        say("pull %s @%d: %s" % (rel, off, type(ex).__name__))
                    time.sleep(10 * (attempt + 1))
                if not ok:
                    return False
                if c == 200 and off > 0:        # server ignored Range: it sent the whole file again
                    say("pull %s: Range not honoured" % rel)
                    return False
                f.write(chunk)
                h.update(chunk)
                off += len(chunk)
                total += len(chunk)
                if c == 200 or len(chunk) < RANGE:
                    break
        if h.hexdigest() != want:
            say("pull %s: sha1 %s != %s" % (rel, h.hexdigest(), want))
            os.remove(p + ".tmp")
            return False
        os.replace(p + ".tmp", p)
    open(sums_out, "w").write(text)
    open(os.path.join(dst, ".complete"), "w").write(hashlib.sha1(text.encode()).hexdigest() + "\n")
    say("merged dir copied to %s: %d files, %.1f GB in %.0f s; SHA1SUMS sha1 %s" % (
        dst, len(sums), total / 1e9, time.time() - t0, hashlib.sha1(text.encode()).hexdigest()[:12]))
    return True


def line(url, st):
    if not st:
        return "%s: no authorised status" % url
    keys = ("phase", "gpu", "max_num_seqs", "vllm_version", "vllm_args", "merge", "sha1sums_sha1", "serving", "kv",
            "gpu_mem_mib", "gpu_mem_peak_mib", "gen_tokens_total", "inflight",
            "requests", "keepalive_requests", "upload_error", "error")
    return url + " | " + " | ".join("%s=%s" % (k, str(st.get(k))[:200]) for k in keys if st.get(k) not in (None, ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["newkey", "ensure", "status", "shutdown"])
    ap.add_argument("--marker")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--adapter")
    ap.add_argument("--merge-script")
    ap.add_argument("--want-sha1")
    ap.add_argument("--merged-dir")
    ap.add_argument("--wait-min", type=float, default=180)
    ap.add_argument("--sums-out")
    a = ap.parse_args()
    if a.cmd == "newkey":
        if a.marker and os.path.exists(a.marker):
            return 0
        write_ep([], secrets.token_urlsafe(32))
        if a.marker:
            open(a.marker, "w").write(time.strftime("%F %T\n"))
        say("new key written to ~/.colab_vllm")
        return 0
    key = get_key()
    if not key:
        say("no key in ~/.colab_vllm (run newkey)")
        return 4
    if a.cmd == "status":
        for url, code in pairs():
            print(line(url, authorise(url, code, key)))
        return 0
    if a.cmd == "shutdown":
        rc = 0
        for url, code in pairs():
            try:
                c, r = call(url, "/dopt/shutdown", key, data={}, timeout=30)
                say("shutdown %s: HTTP %d" % (url, c))
                rc = rc if c == 200 else 5
            except (urllib.error.URLError, OSError) as ex:
                say("shutdown %s: %s (runtime already gone?)" % (url, type(ex).__name__))
        return rc
    t_end = time.time() + 60 * a.wait_min
    complete = lambda: a.merged_dir and os.path.exists(os.path.join(a.merged_dir, ".complete"))
    while True:
        eps = [(u, authorise(u, c, key)) for u, c in pairs()]
        eps = [(u, s) for u, s in eps if s]
        serving = [u for u, s in eps if s.get("serving")]
        if serving and not a.quick:
            write_ep(serving, key)
            say("serving: " + " ; ".join(line(u, s) for u, s in eps if s.get("serving")))
            return 0
        if a.quick:
            src = next((u for u, s in eps if s.get("merge") == "ok" and s.get("serving")), None)
            if src and not complete():
                pull(src, key, a.merged_dir, a.sums_out)
        for u, s in eps:
            if s.get("upload") or s.get("assembling") or s.get("phase") == "error":
                continue
            if complete():
                files = {"merged/" + rel: os.path.join(a.merged_dir, rel)
                         for rel in sorted(parse_sums(open(a.sums_out).read()))}
                say("uploading the merged dir (%d files) to %s" % (len(files), u))
                push(u, key, files)
            elif not any(s2.get("upload") or s2.get("assembling") for u2, s2 in eps):
                got = hashlib.sha1(open(os.path.join(a.adapter, "adapter_model.safetensors"), "rb").read()).hexdigest()
                if got != a.want_sha1:
                    say("ABORT: local adapter sha1 %s != READY %s" % (got, a.want_sha1))
                    return 5
                run = os.path.basename(os.path.dirname(os.path.abspath(a.adapter)))   # run2 / run3 (MERGE.json records it)
                say("uploading merge script + adapter %s (sha1 %s) to %s" % (run, got, u))
                push(u, key, {"merge_sft_adapter.py": a.merge_script,
                              run + "/final/adapter_config.json": os.path.join(a.adapter, "adapter_config.json"),
                              run + "/final/adapter_model.safetensors": os.path.join(a.adapter, "adapter_model.safetensors")})
            break                               # one upload per pass; statuses are re-read next pass
        first = eps[0][1] if eps else None
        if first and first.get("phase") == "error" and not serving:
            say("Colab error: " + line(eps[0][0], first))
            return 5
        if serving:
            write_ep(serving, key)
            return 0
        if a.quick or time.time() > t_end:
            if not a.quick:
                say("timeout after %.0f min: %s" % (a.wait_min, " ; ".join(line(u, s) for u, s in eps) or "no runtime"))
            return 4
        time.sleep(30)


if __name__ == "__main__":
    sys.exit(main())
