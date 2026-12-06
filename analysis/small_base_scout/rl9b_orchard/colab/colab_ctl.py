#!/usr/bin/env python3
"""Trace side of the Colab train-pool endpoint (colab/colab_side.py). Nothing secret is printed or logged.

Files on trace:
  ~/.colab_pair   line 1 tunnel URL, line 2 the one-time pairing code (both printed by the Colab cell; written here
                  by the coordinating session). A new URL after a tunnel restart goes to line 1 again.
  ~/.colab_vllm   line 1 URL, line 2 API key, chmod 600 (analysis/colab_infra format; dopt/llm.py reads the key from it
                  through DOPT_ENDPOINT_FILE). The key is generated HERE and handed to Colab once through /dopt/pair.

  colab_ctl.py ensure --adapter DIR --merge-script PATH --want-sha1 SHA1 [--wait-min N] [--sums-out PATH]
      waits until the endpoint answers, pairs if needed, uploads merge_sft_adapter.py and the adapter when Colab lacks
      them, waits until vLLM serves, saves the merged dir's SHA1SUMS. Exit 0 serving, 4 timeout, 5 Colab-side error.
  colab_ctl.py status      one line: phase, GPU, vLLM, merge, SHA1SUMS sha1, KV, load, error
  colab_ctl.py shutdown    Colab stops vLLM and the tunnel and deletes its runtime
"""
import argparse, hashlib, json, os, secrets, sys, time, urllib.error, urllib.request

PAIRF = os.path.expanduser("~/.colab_pair")
EPF = os.path.expanduser("~/.colab_vllm")
PART = 64 * 1024 * 1024


def say(msg):
    print(time.strftime("%F %T ") + msg, flush=True)


def lines(p):
    try:
        return [l.strip() for l in open(p).read().splitlines()]
    except OSError:
        return []


def write_ep(url, key):
    tmp = EPF + ".tmp"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(url + "\n" + key + "\n")
    os.chmod(tmp, 0o600)
    os.replace(tmp, EPF)


def call(url, path, key=None, data=None, method=None, timeout=120, raw=False, ctype="application/json"):
    h = {"Content-Type": ctype}
    if key:
        h["Authorization"] = "Bearer " + key
    body = data if (data is None or isinstance(data, bytes)) else json.dumps(data).encode()
    req = urllib.request.Request(url + path, data=body, headers=h, method=method or ("POST" if body is not None else "GET"))
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            b = r.read()
            return r.status, (b if raw else json.loads(b or b"{}"))
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read() or b"{}")
        except ValueError:
            return e.code, {}


def endpoint():
    """(url, key, status) once an authorised status answers; pairs with a fresh key when Colab is unpaired."""
    p, e = lines(PAIRF), lines(EPF)
    url = (p[0] if p else "") or (e[0] if e else "")
    if not url.startswith("https://"):
        return None, None, None
    key = e[1] if (len(e) > 1 and e[0] == url) else (e[1] if len(e) > 1 else "")
    try:
        if key:
            c, st = call(url, "/dopt/status", key, timeout=30)
            if c == 200:
                if not e or e[0] != url:
                    write_ep(url, key)
                return url, key, st
        code = p[1] if len(p) > 1 else ""
        if code:
            new = secrets.token_urlsafe(32)
            c, r = call(url, "/dopt/pair", data={"code": code, "key": new}, timeout=30)
            if c == 200 and r.get("ok"):
                write_ep(url, new)
                say("paired with %s" % url)
                c, st = call(url, "/dopt/status", new, timeout=30)
                return url, new, (st if c == 200 else None)
            say("pairing refused (HTTP %d): needs the current pairing code in ~/.colab_pair" % c)
    except (urllib.error.URLError, OSError, ValueError) as ex:
        say("endpoint %s not answering: %s" % (url, type(ex).__name__))
    return None, None, None


def push(url, key, files):
    """files: {remote name: local path}; 64 MB parts with sha256, then a manifest with each file's sha1."""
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
                for attempt in range(5):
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
    c, r = call(url, "/dopt/manifest", key, data={"files": man}, timeout=600)
    say("manifest: HTTP %d %s" % (c, json.dumps(r)[:400]))
    return c == 200 and r.get("ok")


def line(st):
    if not st:
        return "no authorised status"
    keys = ("phase", "gpu", "max_num_seqs", "vllm_version", "merge", "sha1sums_sha1", "serving", "kv", "inflight",
            "requests", "keepalive_requests", "error")
    return " | ".join("%s=%s" % (k, str(st.get(k))[:220]) for k in keys if st.get(k) not in (None, ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["ensure", "status", "shutdown"])
    ap.add_argument("--adapter")
    ap.add_argument("--merge-script")
    ap.add_argument("--want-sha1")
    ap.add_argument("--wait-min", type=float, default=180)
    ap.add_argument("--sums-out")
    a = ap.parse_args()
    if a.cmd == "status":
        print(line(endpoint()[2]))
        return 0
    if a.cmd == "shutdown":
        url, key, st = endpoint()
        if not url:
            say("shutdown: endpoint not reachable")
            return 4
        c, r = call(url, "/dopt/shutdown", key, data={})
        say("shutdown: HTTP %d %s" % (c, r))
        return 0 if c == 200 else 5
    t_end, pushed_for = time.time() + 60 * a.wait_min, None
    while time.time() < t_end:
        url, key, st = endpoint()
        if not st:
            time.sleep(30)
            continue
        if st.get("phase") == "error":
            say("Colab error: " + line(st))
            return 5
        if not st.get("upload") and pushed_for != url + key:
            got = hashlib.sha1(open(os.path.join(a.adapter, "adapter_model.safetensors"), "rb").read()).hexdigest()
            if got != a.want_sha1:
                say("ABORT: local adapter sha1 %s != READY %s" % (got, a.want_sha1))
                return 5
            say("uploading merge script + adapter (sha1 %s) to %s" % (got, url))
            ok = push(url, key, {"merge_sft_adapter.py": a.merge_script,
                                 "final/adapter_config.json": os.path.join(a.adapter, "adapter_config.json"),
                                 "final/adapter_model.safetensors": os.path.join(a.adapter, "adapter_model.safetensors")})
            pushed_for = url + key if ok else None
            continue
        if st.get("serving"):
            if a.sums_out:
                c, b = call(url, "/dopt/sums", key, raw=True)
                if c == 200:
                    open(a.sums_out, "wb").write(b)
            say("serving: " + line(st))
            return 0
        time.sleep(30)
    say("timeout after %.0f min: %s" % (a.wait_min, line(endpoint()[2])))
    return 4


if __name__ == "__main__":
    sys.exit(main())
