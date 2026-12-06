# %% [CELL 1] What this notebook does, settings, shared state
# dopt 9B train-pool episodes on the owner's Colab GPU (owner 12-05 ~23:40, via the coordinator).
# This runtime serves Qwen3.5-9B + an SFT adapter (merged here) with vLLM. The dopt client and every solver run on trace
# (scripts/trainpool_9b_colab_trace.sh) and reach this runtime through a cloudflared quick tunnel.
# Source: branch claude/upbeat-bassi-bb4a89, analysis/small_base_scout/rl9b_orchard/colab/colab_side.py. The notebook is
# that file cut at its "# %% [CELL n]" lines (make_notebook.py); "Run all" runs exactly the file.
#
# Order of events:
#   1. this cell + cells 2-4 start: GPU check, gateway on 127.0.0.1:8000, vLLM install, base download, tunnel.
#      Cell 4 prints the tunnel URL and a one-time PAIRING CODE (both go to trace ~/.colab_pair).
#   2. trace pairs: it posts its own random API key with the pairing code. No key is ever typed or printed here.
#   3. trace uploads the adapter (or another runtime's merged weights) through the tunnel, in 64 MB parts.
#   4. cell 3 merges the adapter into the base (merge_sft_adapter.py, uploaded by trace), starts vLLM on the merged dir.
#   5. trace runs the episodes; every request passes the gateway (cell 2).
#   6. the runtime deletes itself (google.colab.runtime.unassign) when trace posts /dopt/shutdown, or when no request
#      has arrived for 15 min while serving, or no upload within 30 min of start, or 10 min after an error.
import asyncio, hashlib, hmac, json, os, re, secrets, shutil, subprocess, sys, threading, time, urllib.request

REV = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"          # Qwen/Qwen3.5-9B snapshot of every 9B run
ROOT = "/content/dopt"
UP, LOGD, OUT = ROOT + "/up", ROOT + "/logs", ROOT + "/merged"   # uploads, logs, the merged model this runtime makes
IDLE_SERVING_S, NO_UPLOAD_S, AFTER_ERROR_S = 15 * 60, 30 * 60, 10 * 60      # automatic deletion rules (see above)
for _d in (ROOT, UP, UP + "/parts", LOGD):
    os.makedirs(_d, exist_ok=True)
PAIR = secrets.token_hex(4)                                # one-time pairing code (useless once trace has paired)
ST = {"phase": "start", "started": time.strftime("%F %T"), "gpu": None, "max_num_seqs": None, "vllm_version": None,
      "paired": False, "base": None, "upload": None, "merge": None, "sha1sums_sha1": None, "serving": False,
      "kv": None, "error": None, "inflight": 0, "requests": 0, "keepalive_requests": 0, "url": None,
      "assembling": False, "upload_error": None, "gpu_mem_mib": None, "gpu_mem_peak_mib": 0, "vllm_args": None}
G = {"key": None, "last_req": time.time(), "err_t": None, "shutdown": False, "vllm": None, "session": None, "out": None}


def log(msg):
    with open(LOGD + "/colab_side.log", "a") as f:
        f.write(time.strftime("%F %T ") + msg + "\n")


def redact(s):                                             # the key never leaves this runtime in any reply or log tail
    return s.replace(G["key"], "***") if (G["key"] and isinstance(s, str)) else s


_gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                      capture_output=True, text=True).stdout.strip()
ST["gpu"] = _gpu
_m = re.search(r"(\d+) MiB", _gpu)
_mib = int(_m.group(1)) if _m else 0
# vLLM --max-num-seqs by card: drc's 96 GB card held 2.09 M tokens of Qwen3.5-9B KV at 0.90 (~90 sequences at ~23k)
ST["max_num_seqs"] = 88 if _mib >= 90000 else (64 if _mib >= 75000 else 24)
print("GPU", _gpu, "| max-num-seqs", ST["max_num_seqs"], flush=True)


# %% [CELL 2] Gateway on 127.0.0.1:8000 (the tunnel's origin)
# Routes (all need "Authorization: Bearer <trace's key>" except /dopt/pair):
#   POST /dopt/pair      {"code", "key"}: sets the key once; needs the pairing code printed by cell 4
#   POST /dopt/upload    ?name=&part=&sha256=: one part (<= 64 MB; quick tunnels cap request bodies at 100 MB)
#   POST /dopt/manifest  {"files": {name: {"parts", "sha1"}}}: assembles the parts in a thread, checks each sha1.
#                        Names <run>/final/* = an adapter: this runtime merges it. Names merged/* = another runtime's
#                        merged dir: served as is, so every runtime serves byte-identical weights.
#   GET  /dopt/status    phase, GPU, GPU memory (now / peak), vLLM version and args, merge, SHA1SUMS sha1, load, error
#   GET  /dopt/sums      SHA1SUMS of the served merged dir (same command as merge_run3_orchard.sh)
#   GET  /dopt/merged    ?name=: one file of the served merged dir (Range-capable; trace copies the dir out)
#   GET  /dopt/log       ?name=vllm|merge|pip|tunnel|colab_side: last 200 lines, key redacted
#   POST /dopt/shutdown  stop vLLM and the tunnel, delete the runtime (cell 4)
#   anything else        proxied to vLLM on 127.0.0.1:8001. A quick tunnel answers 524 when the origin sends no response
#                        within 100 s, and think requests run for minutes, so a request vLLM has not answered in 45 s
#                        gets status 200 and a space every 15 s, then vLLM's JSON (the harness's json.loads skips the
#                        spaces). Fast answers, errors included, pass through unchanged.
import aiohttp
from aiohttp import web

NAME_OK = re.compile(r"^[A-Za-z0-9_.-]+(/[A-Za-z0-9_.-]+)*$")


@web.middleware
async def auth(req, handler):
    if req.path == "/dopt/pair":
        return await handler(req)
    k = G["key"]
    if not k or not hmac.compare_digest(req.headers.get("Authorization", ""), "Bearer " + k):
        return web.json_response({"error": "unauthorized"}, status=401)
    return await handler(req)


def safe(name):
    if not NAME_OK.match(name) or ".." in name.split("/"):
        raise web.HTTPBadRequest(text="bad name")
    return name


async def h_pair(req):
    m = await req.json()
    if G["key"] or not hmac.compare_digest(str(m.get("code", "")), PAIR) or len(str(m.get("key", ""))) < 24:
        return web.json_response({"ok": False}, status=403)
    G["key"] = str(m["key"])
    ST["paired"] = True
    log("paired")
    return web.json_response({"ok": True})


def _part(name, i):
    return "%s/parts/%s.%05d" % (UP, name.replace("/", "__"), i)


async def h_upload(req):
    name, part, sha = safe(req.query["name"]), int(req.query["part"]), req.query["sha256"]
    data = await req.read()
    if hashlib.sha256(data).hexdigest() != sha:
        return web.json_response({"ok": False, "error": "sha256 mismatch"}, status=400)
    p = _part(name, part)
    with open(p + ".tmp", "wb") as f:
        f.write(data)
    os.replace(p + ".tmp", p)
    G["last_req"] = time.time()                            # an upload in progress is not idle time
    return web.json_response({"ok": True, "bytes": len(data)})


def _assemble(files):
    """Runs in a thread (a 19 GB merged dir takes minutes, past the tunnel's 100 s): parts -> files, sha1 each."""
    try:
        got = {}
        for name, info in files.items():
            name = safe(name)
            dst = UP + "/" + name
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            h = hashlib.sha1()
            with open(dst + ".tmp", "wb") as f:
                for i in range(int(info["parts"])):
                    p = _part(name, i)
                    if not os.path.exists(p):
                        raise RuntimeError("missing part %s %d" % (name, i))
                    with open(p, "rb") as g:
                        b = g.read()
                    h.update(b)
                    f.write(b)
                    os.remove(p)
            if h.hexdigest() != info["sha1"]:
                raise RuntimeError("sha1 mismatch " + name)
            os.replace(dst + ".tmp", dst)
            got[name] = info["sha1"]
        with open(UP + "/MANIFEST.json", "w") as f:
            json.dump(got, f)
        ST["upload"] = {"files": len(got)}
        ST["upload_error"] = None
        log("upload complete: %d files" % len(got))
    except Exception as e:
        ST["upload_error"] = repr(e)[-500:]
        log("upload error: " + ST["upload_error"])
    finally:
        ST["assembling"] = False


async def h_manifest(req):
    m = await req.json()
    if ST.get("assembling"):
        return web.json_response({"ok": False, "error": "assembly running"}, status=409)
    ST["assembling"], ST["upload_error"] = True, None
    threading.Thread(target=_assemble, args=(m["files"],), daemon=True).start()
    return web.json_response({"ok": True, "accepted": len(m["files"])})


async def h_status(req):
    return web.json_response({k: redact(v) for k, v in ST.items()})


async def h_sums(req):
    p = ROOT + "/merged.SHA1SUMS"
    if not os.path.exists(p):
        return web.json_response({"error": "no SHA1SUMS yet"}, status=404)
    return web.Response(text=open(p).read())


async def h_merged(req):
    if not G.get("out"):
        return web.json_response({"error": "no merged dir yet"}, status=404)
    p = os.path.join(G["out"], safe(req.query["name"]))
    if not os.path.isfile(p):
        return web.json_response({"error": "no such file"}, status=404)
    return web.FileResponse(p)


async def h_log(req):
    name = req.query.get("name", "colab_side")
    if name not in ("vllm", "merge", "pip", "tunnel", "colab_side"):
        return web.json_response({"error": "unknown log"}, status=404)
    p = "%s/%s.log" % (LOGD, name)
    text = open(p, errors="replace").read() if os.path.exists(p) else ""
    return web.Response(text=redact("\n".join(text.splitlines()[-200:])))


async def h_shutdown(req):
    G["shutdown"] = True
    log("shutdown requested")
    return web.json_response({"ok": True})


async def _fetch(method, url, headers, body):
    try:
        async with G["session"].request(method, url, headers=headers, data=body) as r:
            return r.status, r.headers.get("Content-Type", "application/json"), await r.read()
    except asyncio.CancelledError:
        raise
    except Exception as e:
        return 502, "application/json", json.dumps({"error": "gateway: vLLM unreachable: %r" % e}).encode()


async def proxy(req):
    body = await req.read()
    hdr = {k: v for k, v in req.headers.items() if k.lower() in ("authorization", "content-type", "accept")}
    task = asyncio.ensure_future(_fetch(req.method, "http://127.0.0.1:8001" + req.rel_url.path_qs, hdr, body))
    ST["inflight"] += 1
    ST["requests"] += 1
    G["last_req"] = time.time()
    try:
        done, _ = await asyncio.wait({task}, timeout=45)
        if task in done:                                   # answered within 45 s: passed through unchanged
            st, ct, data = task.result()
            return web.Response(status=st, body=data, headers={"Content-Type": ct})
        ST["keepalive_requests"] += 1                      # long request: 200 now, a space every 15 s, then the JSON
        resp = web.StreamResponse(status=200, headers={"Content-Type": "application/json"})
        await resp.prepare(req)
        while True:
            done, _ = await asyncio.wait({task}, timeout=15)
            if task in done:
                break
            await resp.write(b" ")
        st, ct, data = task.result()
        if st != 200:
            log("late non-200 from vLLM (%d) after keep-alive: %s" % (st, redact(data[:300].decode(errors="replace"))))
        await resp.write(data)
        await resp.write_eof()
        return resp
    finally:
        if not task.done():
            task.cancel()                                  # the client went away: abort the generation in vLLM
        ST["inflight"] -= 1
        G["last_req"] = time.time()


def gateway():
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    app = web.Application(middlewares=[auth], client_max_size=128 * 1024 * 1024)
    app.router.add_post("/dopt/pair", h_pair)
    app.router.add_post("/dopt/upload", h_upload)
    app.router.add_post("/dopt/manifest", h_manifest)
    app.router.add_get("/dopt/status", h_status)
    app.router.add_get("/dopt/sums", h_sums)
    app.router.add_get("/dopt/merged", h_merged)
    app.router.add_get("/dopt/log", h_log)
    app.router.add_post("/dopt/shutdown", h_shutdown)
    app.router.add_route("*", "/{tail:.*}", proxy)

    async def start():
        G["session"] = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None, connect=30, sock_read=None))
        runner = web.AppRunner(app, access_log=None)
        await runner.setup()
        await web.TCPSite(runner, "127.0.0.1", 8000).start()

    loop.run_until_complete(start())
    loop.run_forever()


threading.Thread(target=gateway, daemon=True).start()


# %% [CELL 3] vLLM install, base download, merge, vLLM start (background thread)
# vLLM flags (as trainpool_9b_orchard.sh): bf16, TP 1, max-model-len 131072, gpu-memory-utilization 0.90,
# max-num-seqs by card (cell 1), prefix caching, no image/video inputs, served name "base", 127.0.0.1:8001.
# The API key reaches vLLM through VLLM_API_KEY, never its command line.
def start_vllm(model):
    ST["phase"] = "vllm_start"
    cmd = [sys.executable, "-m", "vllm.entrypoints.openai.api_server", "--model", model, "--served-model-name", "base",
           "--host", "127.0.0.1", "--port", "8001", "--dtype", "bfloat16", "--tensor-parallel-size", "1",
           "--max-model-len", "131072", "--gpu-memory-utilization", "0.90", "--max-num-seqs", str(ST["max_num_seqs"]),
           "--enable-prefix-caching", "--limit-mm-per-prompt", '{"image":0,"video":0}']
    ST["vllm_args"] = " ".join(cmd[3:])
    env = dict(os.environ, VLLM_API_KEY=G["key"], VLLM_NO_USAGE_STATS="1")
    G["vllm"] = subprocess.Popen(cmd, stdout=open(LOGD + "/vllm.log", "w"), stderr=subprocess.STDOUT, env=env)
    for _ in range(360):
        if G["vllm"].poll() is not None:
            raise RuntimeError("vLLM exited: " + redact(open(LOGD + "/vllm.log").read()[-1500:]))
        try:
            r = urllib.request.Request("http://127.0.0.1:8001/v1/models", headers={"Authorization": "Bearer " + G["key"]})
            urllib.request.urlopen(r, timeout=5).read()
            break
        except Exception:
            time.sleep(5)
    else:
        raise RuntimeError("vLLM not ready in 30 min")
    kv = [l for l in open(LOGD + "/vllm.log").read().splitlines() if "KV cache" in l]
    ST["kv"] = redact(kv[-1][-200:]) if kv else None
    ST["serving"], ST["phase"] = True, "serving"
    G["last_req"] = time.time()
    log("serving: " + str(ST["kv"]))


def prep():
    try:
        ST["phase"] = "install"
        r = subprocess.run([sys.executable, "-m", "pip", "-q", "install", "vllm"], capture_output=True, text=True)
        open(LOGD + "/pip.log", "w").write(r.stdout + r.stderr)
        if r.returncode:
            raise RuntimeError("pip install vllm rc %d: %s" % (r.returncode, r.stderr[-800:]))
        ST["vllm_version"] = subprocess.run([sys.executable, "-c", "import vllm, torch; print(vllm.__version__, torch.__version__)"],
                                            capture_output=True, text=True).stdout.strip()
        dl = {}

        def download():          # the base, in parallel with the wait for trace's upload
            r = subprocess.run([sys.executable, "-c", "from huggingface_hub import snapshot_download as s; "
                                "print(s('Qwen/Qwen3.5-9B', revision='%s', cache_dir='%s/hf'))" % (REV, ROOT)],
                               capture_output=True, text=True)
            dl["rc"], dl["out"], dl["err"] = r.returncode, r.stdout, r.stderr

        th = threading.Thread(target=download, daemon=True)
        th.start()
        ST["phase"] = "wait_upload"
        while not os.path.exists(UP + "/MANIFEST.json"):
            time.sleep(10)
        if os.path.exists(UP + "/merged/MERGE.json"):
            # another runtime's merged dir, copied by trace: served as is (one merge, identical weights everywhere)
            out = UP + "/merged"
            ST["merge"] = "received"
        else:
            adapters = sorted(d for d in (os.path.join(UP, x, "final") for x in os.listdir(UP))
                              if os.path.exists(os.path.join(d, "adapter_config.json")))
            if len(adapters) != 1:
                raise RuntimeError("expected one uploaded adapter <run>/final, found %s" % adapters)
            ST["phase"] = "download"
            th.join()
            if dl["rc"]:
                raise RuntimeError("base download rc %d: %s" % (dl["rc"], dl["err"][-800:]))
            ST["base"] = dl["out"].strip().splitlines()[-1]
            ST["phase"] = "merge"
            out = OUT
            if not os.path.exists(out + "/MERGE.json"):
                shutil.rmtree(out, ignore_errors=True)
                r = subprocess.run([sys.executable, "-I", UP + "/merge_sft_adapter.py", "--base", ST["base"],
                                    "--adapter", adapters[0], "--out", out], capture_output=True, text=True)
                open(LOGD + "/merge.log", "w").write(r.stdout + r.stderr)
                if r.returncode:
                    raise RuntimeError("merge rc %d: %s" % (r.returncode, (r.stdout + r.stderr)[-800:]))
            ST["merge"] = "ok"
        sums = subprocess.run("cd %s && find . -type f | LC_ALL=C sort | xargs sha1sum" % out, shell=True,
                              capture_output=True, text=True).stdout
        open(ROOT + "/merged.SHA1SUMS", "w").write(sums)
        ST["sha1sums_sha1"] = hashlib.sha1(sums.encode()).hexdigest()
        G["out"] = out
        start_vllm(out)
    except Exception as e:
        ST["error"], ST["phase"] = redact(repr(e))[-1500:], "error"
        G["err_t"] = time.time()
        log("error: " + ST["error"])


threading.Thread(target=prep, daemon=True).start()


# %% [CELL 4] Tunnel, status every 10 min, automatic deletion of the runtime
def tunnel():
    cf = "/content/cloudflared"
    if not os.path.exists(cf) or os.path.getsize(cf) < 10_000_000:
        urllib.request.urlretrieve(
            "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64", cf)
    os.chmod(cf, 0o755)
    lf = LOGD + "/tunnel.log"
    p = subprocess.Popen([cf, "tunnel", "--no-autoupdate", "--url", "http://127.0.0.1:8000"],
                         stdout=open(lf, "w"), stderr=subprocess.STDOUT)
    for _ in range(90):
        m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", open(lf).read())
        if m:
            return p, m.group(0)
        time.sleep(2)
    return p, None


def vllm_load():
    try:
        r = urllib.request.urlopen("http://127.0.0.1:8001/metrics", timeout=5).read().decode()
        val = lambda pre: sum(float(l.split()[-1]) for l in r.splitlines() if l.startswith(pre))
        ST["gen_tokens_total"], ST["gen_tokens_t"] = val("vllm:generation_tokens_total"), time.time()
        return "running %d waiting %d generated %d" % (val("vllm:num_requests_running"),
                                                      val("vllm:num_requests_waiting"), ST["gen_tokens_total"])
    except Exception:
        return "metrics n/a"


def gpu_mem():
    try:
        used = int(subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                  capture_output=True, text=True, timeout=10).stdout.split()[0])
        ST["gpu_mem_mib"], ST["gpu_mem_peak_mib"] = used, max(used, ST["gpu_mem_peak_mib"])
    except Exception:
        pass


TUN, URL = tunnel()
ST["url"] = URL
print("ENDPOINT", URL, flush=True)
print("PAIR", PAIR, flush=True)
last = 0.0
while True:
    time.sleep(20)
    now = time.time()
    gpu_mem()
    if ST["serving"]:
        vllm_load()
    if G["shutdown"]:
        print(time.strftime("%H:%M:%S"), "shutdown requested by trace", flush=True)
        break
    if TUN.poll() is not None:
        TUN, URL = tunnel()
        ST["url"] = URL
        print(time.strftime("%H:%M:%S"), "tunnel restarted: ENDPOINT", URL, flush=True)
    if ST["serving"] and G["vllm"] is not None and G["vllm"].poll() is not None:
        ST["serving"], ST["phase"] = False, "error"
        ST["error"] = "vLLM exited: " + redact(open(LOGD + "/vllm.log").read()[-1200:])
        G["err_t"] = now
        print(time.strftime("%H:%M:%S"), "vLLM exited", flush=True)
    if ST["serving"] and ST["inflight"] == 0 and now - G["last_req"] > IDLE_SERVING_S:
        print(time.strftime("%H:%M:%S"), "no requests for %d min: deleting the runtime" % (IDLE_SERVING_S // 60), flush=True)
        break
    if not ST["upload"] and not ST["assembling"] and now - G["last_req"] > NO_UPLOAD_S:
        print(time.strftime("%H:%M:%S"), "no upload within %d min: deleting the runtime" % (NO_UPLOAD_S // 60), flush=True)
        break
    if G["err_t"] and now - G["err_t"] > AFTER_ERROR_S:
        print(time.strftime("%H:%M:%S"), "error for %d min: deleting the runtime (" % (AFTER_ERROR_S // 60),
              str(ST["error"])[:200], ")", flush=True)
        break
    if now - last > 600:
        last = now
        print(time.strftime("%H:%M:%S"), ST["phase"], "| paired", ST["paired"], "| in-flight", ST["inflight"],
              "| requests", ST["requests"], "| keep-alive", ST["keepalive_requests"], "|", vllm_load(),
              "| GPU MiB", ST["gpu_mem_mib"], "peak", ST["gpu_mem_peak_mib"], "|", (ST["error"] or "")[:120], flush=True)
for p in (G["vllm"], TUN):
    try:
        p.terminate()
    except Exception:
        pass
time.sleep(5)
from google.colab import runtime
runtime.unassign()
