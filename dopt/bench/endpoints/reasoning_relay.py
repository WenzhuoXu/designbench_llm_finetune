"""OpenAI-compatible pass-through that also exposes vLLM's reasoning under `reasoning_content`.

vLLM >= 0.20 (Orchard runs 0.29.0) returns thinking as `reasoning` (stream: `delta.reasoning`;
non-stream: `message.reasoning`). Harnesses written against older servers read only
`reasoning_content` (AgenticBBO-Bench's Codex bridge, `codex_responses_compat.py:341`), so
the thinking is silently dropped. This relay forwards every request unchanged and, in each
JSON body or SSE `data:` event, copies `reasoning` to `reasoning_content` where the latter is
absent. Nothing else is altered. Standard library only.

  python reasoning_relay.py --listen 127.0.0.1:8001 --upstream http://127.0.0.1:8000
"""

from __future__ import annotations

import argparse
import http.client
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

HOP = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailers", "transfer-encoding", "upgrade", "content-length"}


def _copy_reasoning(obj: object) -> None:
    if isinstance(obj, dict):
        for key in ("delta", "message"):
            part = obj.get(key)
            if isinstance(part, dict) and part.get("reasoning") is not None and part.get("reasoning_content") is None:
                part["reasoning_content"] = part["reasoning"]
        for v in obj.values():
            if isinstance(v, (dict, list)):
                _copy_reasoning(v)
    elif isinstance(obj, list):
        for v in obj:
            _copy_reasoning(v)


def _rewrite_json(raw: bytes) -> bytes:
    try:
        obj = json.loads(raw)
    except ValueError:
        return raw
    _copy_reasoning(obj)
    return json.dumps(obj, separators=(",", ":")).encode()


class Relay(BaseHTTPRequestHandler):
    upstream = urlsplit("http://127.0.0.1:8000")
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args: object) -> None:  # quiet
        return

    def _forward(self) -> None:
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length) if length else None
        conn = http.client.HTTPConnection(self.upstream.hostname, self.upstream.port or 80, timeout=3600)
        headers = {k: v for k, v in self.headers.items() if k.lower() not in HOP and k.lower() != "host"}
        conn.request(self.command, self.path, body=body, headers=headers)
        resp = conn.getresponse()
        ctype = resp.getheader("Content-Type", "")
        self.send_response(resp.status, resp.reason)
        for k, v in resp.getheaders():
            if k.lower() not in HOP:
                self.send_header(k, v)
        if "text/event-stream" in ctype:
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            while True:
                line = resp.readline()
                if not line:
                    break
                if line.startswith(b"data:") and line.strip() != b"data: [DONE]":
                    payload = line[5:].strip()
                    line = b"data: " + _rewrite_json(payload) + b"\n"
                self.wfile.write(b"%x\r\n%s\r\n" % (len(line), line))
                self.wfile.flush()
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
        else:
            data = resp.read()
            if "application/json" in ctype:
                data = _rewrite_json(data)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        conn.close()

    do_GET = do_POST = do_PUT = do_DELETE = _forward


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--listen", default="127.0.0.1:8001")
    ap.add_argument("--upstream", default="http://127.0.0.1:8000")
    a = ap.parse_args()
    Relay.upstream = urlsplit(a.upstream)
    host, port = a.listen.rsplit(":", 1)
    srv = ThreadingHTTPServer((host, int(port)), Relay)
    print(f"reasoning relay {a.listen} -> {a.upstream}", file=sys.stderr, flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
