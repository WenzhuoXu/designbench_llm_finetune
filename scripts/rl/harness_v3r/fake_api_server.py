"""A scripted stand-in for the vLLM server, for plumbing tests of harness v3ra (--budget): chat completions with
token ids, /v1/completions on token ids (the forced close of a capped think block) and /tokenize. No model.

The reply is chosen by the variant (the system prompt's DOMAIN line, mapped by --moves), the turn j (commits already in
the first user message's API LOG) and the reply n of the turn (user messages so far). moves.json:
{variant: {"domain": DOMAIN line, "moves": [move text, ...]}}.
  j % 3 == 2: reply 1 commits moves[j+1] uncalled;
  otherwise:  reply 1 calls NOT_A_VERB(1) (unreadable: charged 0), reply 2 calls moves[j], reply 3+ commits moves[j]
              (cached: free).
  j % 4 == 1, reply 1: the think block runs to max_tokens without a close (finish length): the harness must append
              the /tokenize ids of the close and continue through /v1/completions, whose reply calls NOT_A_VERB(1).
Every request is appended to --log as one JSON line.

usage: python fake_api_server.py --port 8798 --log requests.jsonl --moves moves.json
"""
import argparse
import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

LOCK = threading.Lock()
CLOSE_IDS = [151668, 198, 271]               # what /tokenize answers for the close (any fixed ids do)
COMMIT = re.compile(r"^\s+\d+\. design \d+, commit ", re.M)


def log(obj):
    with LOCK, open(ARGS.log, "a", encoding="utf-8") as fo:
        fo.write(json.dumps(obj) + "\n")


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, obj):
        b = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        self._send({"data": [{"id": "fake"}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path.endswith("/tokenize"):
            log({"kind": "tokenize", "prompt": body.get("prompt")})
            return self._send({"tokens": CLOSE_IDS, "count": len(CLOSE_IDS)})
        if self.path.endswith("/completions") and "prompt" in body:
            p = body["prompt"]
            ok = isinstance(p, list) and p[-len(CLOSE_IDS):] == CLOSE_IDS
            log({"kind": "completions", "n_prompt": len(p), "ends_with_close": ok, "max_tokens": body.get("max_tokens"),
                 "temperature": body.get("temperature")})
            return self._send({"choices": [{"index": 0, "finish_reason": "stop", "token_ids": [3] * 5,
                                            "text": "Forced answer.\n<call>NOT_A_VERB(1)</call>"}],
                               "usage": {"prompt_tokens": len(p), "completion_tokens": 5}})
        msgs = body["messages"]
        v = next((k for k, d in MOVES.items() if msgs[0]["content"].startswith(d["domain"])), None)
        users = [m for m in msgs if m["role"] == "user"]
        n = len(users)
        j = len(COMMIT.findall(users[0]["content"]))
        mv = MOVES[v]["moves"] if v else ["NOT_A_VERB(9)"]
        p_ids = [1] * max(1, sum(len(m["content"]) for m in msgs) // 50)
        if j % 4 == 1 and n == 1:
            cap = int(body.get("max_tokens") or 3000)
            content, finish, ids = "<think>\n" + "long thinking " * 40, "length", [7] * cap
        else:
            if j % 3 == 2:
                tag = "<action>%s</action>" % mv[(j + 1) % len(mv)]
            elif n == 1:
                tag = "<call>NOT_A_VERB(1)</call>"
            elif n == 2:
                tag = "<call>%s</call>" % mv[j % len(mv)]
            else:
                tag = "<action>%s</action>" % mv[j % len(mv)]
            content, finish, ids = "<think>\nscripted reasoning %d.%d\n</think>\n\nScripted reply.\n%s" % (j, n, tag), "stop", [2] * 10
        log({"kind": "chat", "variant": v, "turn": j, "n_user": n, "messages": msgs, "reply": content, "finish": finish,
             "max_tokens": body.get("max_tokens"), "temperature": body.get("temperature"), "top_p": body.get("top_p"),
             "top_k": body.get("top_k"), "seed": body.get("seed"), "return_token_ids": body.get("return_token_ids")})
        self._send({"choices": [{"index": 0, "finish_reason": finish, "token_ids": ids,
                                 "message": {"role": "assistant", "content": content}}],
                    "prompt_token_ids": p_ids, "usage": {"prompt_tokens": len(p_ids), "completion_tokens": len(ids)}})


ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, default=8798)
ap.add_argument("--log", required=True)
ap.add_argument("--moves", required=True)
ARGS = ap.parse_args()
MOVES = json.load(open(ARGS.moves))
ThreadingHTTPServer(("127.0.0.1", ARGS.port), H).serve_forever()
