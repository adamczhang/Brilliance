"""pipe_proxy_test.py -- win/tools/pipe_proxy.py (the 2xTP2 pipeline prototype's front) against two
fake stages on loopback: every POST reaches both stages with the same body; the client gets stage
1's answer, streamed (chunked) or whole; /health is 200 only while both stages are; a stage's error
is the client's. No radiance, no GPU."""

import http.client
import http.server
import json
import os
import socket
import socketserver
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PROXY = os.path.join(HERE, "..", "tools", "pipe_proxy.py")


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


class Fake:
    """A stage: records each POST body, answers with its name; /fail answers 500; /stream streams."""

    def __init__(self, name):
        self.name, self.bodies, self.healthy, self.parked_closed = name, [], True, False
        fake = self

        class H(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

            def do_GET(self):
                code = 200 if fake.healthy else 503
                b = b"{}"
                self.send_response(code)
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)

            def do_POST(self):
                n = int(self.headers.get("Content-Length") or 0)
                fake.bodies.append(self.rfile.read(n))
                if self.path == "/refuse0" and fake.name == "stage0":
                    b = b'{"error":"busy"}'
                    self.send_response(429)
                    self.send_header("Content-Length", str(len(b)))
                    self.end_headers()
                    self.wfile.write(b)
                    return
                if self.path == "/refuse0":   # stage 1 parks: no answer until its connection closes
                    try:
                        while self.rfile.read(1):
                            pass
                    except OSError:
                        pass
                    fake.parked_closed = True
                    return
                if self.path == "/fail":
                    b = b'{"error":"no"}'
                    self.send_response(500)
                    self.send_header("Content-Length", str(len(b)))
                    self.end_headers()
                    self.wfile.write(b)
                    return
                if self.path == "/stream":
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Transfer-Encoding", "chunked")
                    self.end_headers()
                    for i in range(3):
                        d = ("data: %s %d\n\n" % (fake.name, i)).encode()
                        self.wfile.write(b"%x\r\n" % len(d) + d + b"\r\n")
                        self.wfile.flush()
                        time.sleep(0.05)
                    self.wfile.write(b"0\r\n\r\n")
                    return
                if self.path == "/v1/logprobs":   # only stage 1 holds the head
                    body = {"stage": fake.name, "choices": [{"logprobs": None}]}
                    if fake.name == "stage1":
                        body["choices"][0]["logprobs"] = {"content": [{"token": "a", "logprob": -0.25}]}
                    b = json.dumps(body).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(b)))
                    self.end_headers()
                    self.wfile.write(b)
                    return
                b = json.dumps({"stage": fake.name}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)

        class S(socketserver.ThreadingMixIn, http.server.HTTPServer):
            daemon_threads = True

        self.port = free_port()
        self.srv = S(("127.0.0.1", self.port), H)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()


def req(port, method, path, body=None):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=20)
    c.request(method, path, body=body, headers={"Content-Type": "application/json"} if body else {})
    r = c.getresponse()
    data = r.read()
    c.close()
    return r.status, data


def main():
    s0, s1 = Fake("stage0"), Fake("stage1")
    port = free_port()
    p = subprocess.Popen([sys.executable, "-I", "-B", PROXY, "--port", str(port), "--first", str(s0.port),
                          "--last", str(s1.port)], stderr=subprocess.DEVNULL)
    fails = []

    def check(cond, what):
        if not cond:
            fails.append(what)

    try:
        for _ in range(100):
            try:
                socket.create_connection(("127.0.0.1", port), timeout=0.2).close()
                break
            except OSError:
                time.sleep(0.05)
        body = b'{"prompt":"hello","max_tokens":4}'
        code, data = req(port, "POST", "/v1/completions", body)
        check(code == 200 and json.loads(data)["stage"] == "stage1", "the answer is stage 1's: %r" % data)
        time.sleep(0.2)
        check(s0.bodies == [body] and s1.bodies == [body], "both stages got the same body")
        code, data = req(port, "POST", "/v1/logprobs", b'{"logprobs":true,"top_logprobs":1}')
        lp = json.loads(data)["choices"][0]["logprobs"] if code == 200 else None
        check(code == 200 and lp and lp["content"][0]["logprob"] == -0.25,
              "logprobs come from stage 1 (stage 0's answer has none): %d %r" % (code, data))
        code, data = req(port, "POST", "/stream", b"{}")
        check(code == 200 and b"stage1 0" in data and b"stage1 2" in data and b"stage0" not in data,
              "a stream is stage 1's: %r" % data)
        code, data = req(port, "POST", "/fail", b"{}")
        check(code == 500, "a stage's error is the client's (%d)" % code)
        t0 = time.time()
        code, data = req(port, "POST", "/refuse0", b"{}")
        check(code == 429 and time.time() - t0 < 5, "a stage-0 refusal is the client's at once (%d)" % code)
        time.sleep(0.3)
        check(s1.parked_closed, "the request parked at stage 1 was closed")
        code, _ = req(port, "GET", "/health")
        check(code == 200, "health while both are up (%d)" % code)
        s0.healthy = False
        code, data = req(port, "GET", "/health")
        check(code == 503 and b'"stage0":503' in data, "health with stage 0 down: %d %r" % (code, data))
    finally:
        p.terminate()
        p.wait(10)
    for f in fails:
        print("FAIL:", f)
    print("pipe_proxy_test: %s" % ("ok" if not fails else "%d failure(s)" % len(fails)))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
