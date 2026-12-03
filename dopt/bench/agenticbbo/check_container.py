"""Launch the agent image exactly as the harness does, through the docker shim.

Uses the repository's own IsolatedDockerRuntime (bbo/algorithms/agentic/isolated_docker.py)
to build the `docker run` argv, so the shim receives the real flag list. Instead of the
Codex command the container runs a short probe that reports: the Codex ELF version,
the scientific stack, the model path (container 127.0.0.1:38080 -> relay -> host Unix
socket -> ModelGateway -> a local stub that only echoes), network isolation, the visible
filesystem, and writability of / and /workspace. No model, evaluator or objective is called.
Usage: python check_container.py RESULT_JSON
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from bbo.algorithms.agentic.general_agent_engines import _native_isolation_backend, _native_black_box_error
from bbo.algorithms.agentic.isolated_docker import IsolatedDockerRuntime, native_codex_binary

PROBE = r'''
import json, os, socket, subprocess, sys, urllib.request
out = {}
out["uid_gid"] = [os.getuid(), os.getgid()]
out["cwd"] = os.getcwd()
out["home_env"] = os.environ.get("HOME")
out["path_env"] = os.environ.get("PATH")
out["codex_home_env"] = os.environ.get("CODEX_HOME")
out["codex_version"] = subprocess.run(["/opt/native-agent", "--version"], capture_output=True, text=True).stdout.strip()
import numpy, scipy, sklearn, joblib, rdkit
out["stack"] = dict(python=sys.version.split()[0], numpy=numpy.__version__, scipy=scipy.__version__,
                    sklearn=sklearn.__version__, joblib=joblib.__version__, rdkit=rdkit.__version__)
out["procps"] = subprocess.run(["sh", "-c", "command -v ps pgrep pkill setsid timeout"], capture_output=True, text=True).stdout.split()
req = urllib.request.Request("http://127.0.0.1:38080/v1/responses", data=b'{"probe":1}',
                             headers={"Content-Type": "application/json"}, method="POST")
try:
    out["model_path_reply"] = urllib.request.urlopen(req, timeout=20).read().decode()
except Exception as exc:
    out["model_path_reply"] = "ERROR " + repr(exc)
def reach(host, port):
    try:
        socket.create_connection((host, port), timeout=5).close(); return "reachable"
    except Exception as exc:
        return "blocked: " + type(exc).__name__ + ": " + str(exc)
out["net_1.1.1.1:443"] = reach("1.1.1.1", 443)
out["net_github.com:443"] = reach("github.com", 443)
out["interfaces"] = sorted(os.listdir("/sys/class/net")) if os.path.isdir("/sys/class/net") else None
out["root_listing"] = sorted(os.listdir("/"))
out["trace_visible"] = os.path.exists("/trace")
def writable(p):
    try:
        f = os.path.join(p, ".w"); open(f, "w").write("x"); os.remove(f); return True
    except Exception:
        return False
out["writable"] = {p: writable(p) for p in ("/", "/usr", "/workspace", "/state", "/tmp", "/opt")}
out["workspace_listing"] = sorted(os.listdir("/workspace"))
print("PROBE_JSON " + json.dumps(out))
'''


class Stub(BaseHTTPRequestHandler):
    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
        reply = json.dumps({"stub": "host-loopback", "path": self.path, "auth_seen": self.headers.get("Authorization"),
                            "body": body.decode()}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(reply)))
        self.end_headers()
        self.wfile.write(reply)

    def log_message(self, *a):
        pass


def main():
    result = {}
    result["docker_on_path"] = shutil.which("docker")
    result["isolation_backend"] = _native_isolation_backend()
    result["black_box_preflight_error"] = _native_black_box_error(
        {"black_box_required": True, "docker_image": "agentic-bbo-frontier-agent:v2"}, framework="Codex")
    stub = ThreadingHTTPServer(("127.0.0.1", 0), Stub)
    threading.Thread(target=stub.serve_forever, daemon=True).start()
    root = Path(tempfile.mkdtemp(prefix="abbo-check-", dir=os.environ.get("ABBO_RUNS")))
    workspace, state = root / "workspace", root / "state"
    workspace.mkdir(); state.mkdir()
    (workspace / "probe.py").write_text(PROBE)
    config = state / "config.toml"
    config.write_text('model = "probe"\n')
    runtime = IsolatedDockerRuntime(state_dir=state, config_path=config,
                                    target=f"http://127.0.0.1:{stub.server_address[1]}/v1",
                                    api_key="STUB_KEY", timeout=60)
    try:
        executable = native_codex_binary(os.environ["BBO_CODEX_BIN"])
        env = {"HOME": "/state/home", "CODEX_HOME": "/state", "PATH": "/runtime/bin:/usr/local/bin:/usr/bin:/bin",
               "LANG": "C.UTF-8", "LC_ALL": "C.UTF-8", "TMPDIR": "/tmp", "BBO_MODEL_API_KEY": "HOST_GATEWAY_ONLY"}
        argv = runtime.command(["python3", "/workspace/probe.py"], workspace=workspace, executable=executable,
                               image="agentic-bbo-frontier-agent:v2", env=env, tool_socket=None, cpus=32.0)
        result["docker_argv"] = argv
        proc = subprocess.run(argv, capture_output=True, text=True, timeout=300, start_new_session=True)
        result["returncode"] = proc.returncode
        result["stderr_tail"] = proc.stderr[-3000:]
        for line in proc.stdout.splitlines():
            if line.startswith("PROBE_JSON "):
                result["probe"] = json.loads(line[len("PROBE_JSON "):])
        result["container_launches_jsonl"] = (state / "container_launches.jsonl").read_text()
    finally:
        runtime.close()
        stub.shutdown()
    result["state_dir_after"] = sorted(str(p.relative_to(root)) for p in root.rglob("*"))
    Path(sys.argv[1]).write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    ok = result.get("returncode") == 0 and "probe" in result and "host-loopback" in result["probe"]["model_path_reply"]
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
