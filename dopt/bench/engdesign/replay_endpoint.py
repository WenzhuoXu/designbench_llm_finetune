#!/usr/bin/env python3
"""Replay endpoint: an OpenAI-compatible /v1/chat/completions stub that returns a FIXED answer
per task (no model). It lets the official CLI (evaluation/evaluate_llm.py + the Qwen/vLLM patch)
run end to end on CPU: request -> instructor MD_JSON parse -> task evaluator -> log file.

answers.json (written by score_saved.py) maps task -> {prompt_sha256, answer_json}; the task is
recognised by the sha256 of the first user message text (= LLM_prompt.txt stripped, as the
official extract_prompt returns it, once instructor's appended MD_JSON request is removed). Every request is logged (roles, model, which OpenAI
fields were sent) to --request_log.

  python3 replay_endpoint.py --answers answers.json --port 8011 --request_log req.jsonl
"""
import argparse
import hashlib
import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MD_JSON_SUFFIX = "Return the correct JSON response within a ```json codeblock. not the JSON_SCHEMA"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8011)
    ap.add_argument("--request_log", required=True)
    args = ap.parse_args()

    answers = json.load(open(args.answers))
    by_sha = {v["prompt_sha256"]: (task, v["answer_json"]) for task, v in answers.items()}
    logf = open(args.request_log, "a", buffering=1)

    class H(BaseHTTPRequestHandler):
        def _send(self, code, obj):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

        def do_GET(self):
            if self.path.rstrip("/").endswith("/models"):
                self._send(200, {"object": "list", "data": [{"id": "replay", "object": "model"}]})
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            msgs = req.get("messages", [])
            user = next((m for m in msgs if m.get("role") == "user"), {})
            c = user.get("content", "")
            n_images = 0
            if isinstance(c, list):       # [prompt text, images..., instructor suffix]
                n_images = sum(1 for p in c if p.get("type") == "image_url")
                c = next((p.get("text", "") for p in c if p.get("type") == "text"), "")
            # instructor MD_JSON merges its own request into the same user message
            c = c.strip()
            if c.endswith(MD_JSON_SUFFIX):
                c = c[: -len(MD_JSON_SUFFIX)]
            sha = hashlib.sha256(c.strip().encode()).hexdigest()
            task, ans = by_sha.get(sha, (None, None))
            logf.write(json.dumps({
                "t": time.time(), "task": task, "model": req.get("model"),
                "roles": [m.get("role") for m in msgs], "n_images": n_images,
                "fields": sorted(k for k in req if k != "messages"),
                "chat_template_kwargs": req.get("chat_template_kwargs"),
                "max_tokens": req.get("max_tokens"),
                "system_head": next((m["content"][:160] for m in msgs if m.get("role") == "system"
                                     and isinstance(m.get("content"), str)), None),
                "last_user": (msgs[-1].get("content") if isinstance(msgs[-1].get("content"), str) else None)
                             if msgs else None,
            }) + "\n")
            if ans is None:
                self._send(404, {"error": {"message": "no fixed answer for this prompt"}})
                return
            content = "```json\n" + ans + "\n```"
            self._send(200, {
                "id": "replay-" + sha[:12], "object": "chat.completion", "created": int(time.time()),
                "model": req.get("model"),
                "choices": [{"index": 0, "finish_reason": "stop",
                             "message": {"role": "assistant", "content": content,
                                         "reasoning_content": "(replay: no model)"}}],
                "usage": {"prompt_tokens": 0, "completion_tokens": len(content) // 4,
                          "total_tokens": len(content) // 4},
            })

    ThreadingHTTPServer((args.host, args.port), H).serve_forever()


if __name__ == "__main__":
    main()
