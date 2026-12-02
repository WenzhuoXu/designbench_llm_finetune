"""Record the exact Chat Completions request the harness sends upstream, with no model.

Starts a loopback stub that stores every POST body and answers HTTP 400, writes a copy of
the Qwen endpoint profile whose api_base points at the stub, and runs one frontier case
(bbob_f15_d10, seed 2) through the full path: host round guard -> Responses-to-Chat bridge
-> model gateway -> agent container (apptainer via the docker shim) -> Codex 0.153.4.
The first upstream request fails at the stub, so the run stops before any submission:
no objective evaluation happens. Usage: python capture_wire_request.py PROFILE OUT_DIR
"""
import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

profile_path, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
captured = out / "captured_upstream_requests.jsonl"


class Stub(BaseHTTPRequestHandler):
    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
        headers = {k: v for k, v in self.headers.items() if k.lower() != "authorization"}
        with captured.open("a") as handle:
            handle.write(json.dumps({"path": self.path, "headers": headers,
                                     "authorization_present": "Authorization" in self.headers,
                                     "body": json.loads(body)}) + "\n")
        reply = json.dumps({"error": {"message": "capture stub: request recorded; no model behind this endpoint",
                                      "type": "invalid_request_error"}}).encode()
        self.send_response(400)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(reply)))
        self.end_headers()
        self.wfile.write(reply)

    def log_message(self, *args):
        pass


server = ThreadingHTTPServer(("127.0.0.1", 0), Stub)
threading.Thread(target=server.serve_forever, daemon=True).start()
profile = json.loads(profile_path.read_text())
profile["api_base"] = f"http://127.0.0.1:{server.server_address[1]}/v1"
(out / "profile.capture.json").write_text(json.dumps(profile, indent=2))
env = {**os.environ, profile["api_key_env"]: "capture-stub-key"}
proc = subprocess.run([sys.executable, "-m", "bbo.frontier.run", "--task", "bbob_f15_d10", "--seed", "2",
                       "--model-profile", str(out / "profile.capture.json"), "--output", str(out / "run")],
                      env=env, capture_output=True, text=True, timeout=900)
server.shutdown()
(out / "runner.stdout").write_text(proc.stdout)
(out / "runner.stderr").write_text(proc.stderr)
rows = [json.loads(line) for line in captured.read_text().splitlines()] if captured.exists() else []
summary = {"runner_returncode": proc.returncode, "runner_stderr_tail": proc.stderr[-1500:], "upstream_requests": len(rows)}
if rows:
    first = rows[0]
    body = first["body"]
    summary.update({
        "path": first["path"],
        "authorization_present": first["authorization_present"],
        "top_level_keys": sorted(body),
        "model": body.get("model"),
        "stream": body.get("stream"), "stream_options": body.get("stream_options"),
        "tool_choice": body.get("tool_choice"), "parallel_tool_calls": body.get("parallel_tool_calls"),
        "reasoning_effort": body.get("reasoning_effort"), "thinking": body.get("thinking"),
        "max_tokens": body.get("max_tokens"), "temperature": body.get("temperature"), "top_p": body.get("top_p"),
        "message_roles": [m.get("role") for m in body.get("messages", [])],
        "system_prompt_chars": sum(len(m.get("content") or "") for m in body.get("messages", []) if m.get("role") == "system"),
        "tools": [{"name": t["function"]["name"], "strict": t["function"].get("strict"),
                   "parameters": t["function"].get("parameters")} for t in body.get("tools", [])],
    })
(out / "summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
