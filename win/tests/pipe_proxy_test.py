"""pipe_proxy_test.py -- win/tools/pipe_proxy.py (the 2xTP2 pipeline prototype's front) against two
fake stages on loopback: every POST reaches both stages with the same body; the client gets stage
1's answer, streamed (chunked) or whole; /health is 200 only while both stages are; a stage's error
is the client's. Then the proxy's bounds, under tiny limits: connections, POSTs at once, body bytes
(one and all together), slow clients, the API key before the body, and that every refusal or
departed client gives its room back. Then what a stage is told about who is asking: the client's own
Host and Origin, a mark on a client from another machine, and no header that came twice. No radiance,
no GPU."""

import http.client
import http.server
import importlib.util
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
    """A stage: records each POST body, answers with its name; /fail answers 500; /stream streams;
    /hold streams one piece, then waits for `release`. With a `key`, all but /ping needs it."""

    def __init__(self, name):
        self.name, self.bodies, self.healthy, self.parked_closed = name, [], True, False
        self.key, self.finished, self.release = None, [], threading.Event()
        self.heads = []   # (method, path, headers) of every request
        fake = self

        class H(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

            def refused(self):
                fake.heads.append((self.command, self.path, self.headers))
                if fake.key is None or self.path in ("/ping", "/health") or \
                        self.headers.get("Authorization") == "Bearer " + fake.key:
                    return False
                b = b'{"error":{"message":"invalid api key"}}'
                self.send_response(401)
                self.send_header("Content-Length", str(len(b)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(b)
                return True

            def do_GET(self):
                if self.refused():
                    return
                code = 200 if fake.healthy else 503
                b = b"{}"
                self.send_response(code)
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)

            def do_POST(self):
                n = int(self.headers.get("Content-Length") or 0)
                fake.bodies.append(self.rfile.read(n))
                if self.refused():
                    return
                if self.path == "/hold":
                    self.send_response(200)
                    self.send_header("Transfer-Encoding", "chunked")
                    self.end_headers()
                    self.wfile.write(b"5\r\nfirst\r\n")
                    self.wfile.flush()
                    fake.release.wait(20)
                    self.connection.setblocking(False)
                    try:
                        cut = self.connection.recv(1, socket.MSG_PEEK) == b""
                    except BlockingIOError:   # open and quiet: the proxy still wants the answer
                        cut = False
                    except OSError:
                        cut = True
                    self.connection.setblocking(True)
                    if not cut:
                        self.wfile.write(b"4\r\nlast\r\n0\r\n\r\n")
                        fake.finished.append(1)
                    self.close_connection = True
                    return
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


class Proxy:
    """pipe_proxy.py in front of the two stages, with `flags`; ended on leaving the block."""

    def __init__(self, s0, s1, *flags):
        self.port = free_port()
        self.p = subprocess.Popen([sys.executable, "-I", "-B", PROXY, "--port", str(self.port),
                                   "--first", str(s0.port), "--last", str(s1.port)] + list(flags),
                                  stderr=subprocess.DEVNULL)

    def __enter__(self):
        for _ in range(200):
            try:
                if req(self.port, "GET", "/health")[0]:
                    break
            except OSError:
                time.sleep(0.05)
        return self.port

    def __exit__(self, *exc):
        self.p.terminate()
        self.p.wait(10)


def raw(port, data):
    """A client that sends exactly `data` and goes on holding its connection."""
    s = socket.create_connection(("127.0.0.1", port), timeout=15)
    s.sendall(data)
    return s


def head(path, *lines):
    return ("\r\n".join(("POST %s HTTP/1.1" % path, "Host: x") + lines) + "\r\n\r\n").encode()


def answer(s):
    """(status, headers in lower case, body) of the answer on a raw socket, read to its end."""
    r = http.client.HTTPResponse(s, method="POST")
    r.begin()
    out = r.status, {k.lower(): v for k, v in r.getheaders()}, r.read()
    r.close()
    s.close()
    return out


def until(what, seconds=10):
    """Whether what() comes true in time."""
    end = time.time() + seconds
    while time.time() < end:
        if what():
            return True
        time.sleep(0.05)
    return False


def served(port, headers=None):
    """Whether an ordinary POST is answered by stage 1."""
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=20)
    try:
        c.request("POST", "/v1/completions", body=b"{}", headers=headers or {})
        r = c.getresponse()
        return r.status == 200 and json.loads(r.read())["stage"] == "stage1"
    except (OSError, http.client.HTTPException):
        return False
    finally:
        c.close()


def bounds(check):
    s0, s1 = Fake("stage0"), Fake("stage1")

    def posts():
        return len(s0.bodies) + len(s1.bodies)

    # Declared lengths, and the total over all bodies. Nothing refused reaches a stage.
    with Proxy(s0, s1, "--max-body-bytes", "4096", "--max-buffered-bytes", "6000") as port:
        for what, lines, want in (
                ("a body over the limit", ["Content-Length: 4097"], 413),
                ("a length of 5,000 digits", ["Content-Length: " + "9" * 5000], 413),
                ("a negative length", ["Content-Length: -1"], 400),
                ("a length that is no number", ["Content-Length: 1_0"], 400),
                ("two different lengths", ["Content-Length: 1", "Content-Length: 2"], 400),
                ("no body length", [], 411),
                ("a chunked body", ["Transfer-Encoding: chunked"], 411)):
            t0 = time.time()
            code, _, _ = answer(raw(port, head("/v1/completions", *lines)))
            check(code == want and time.time() - t0 < 5, "%s: %d, not %d" % (what, code, want))
        check(posts() == 0, "a refused length reached a stage")
        check(req(port, "POST", "/v1/completions", b"x" * 4096)[0] == 200, "a body at the limit is served")
        time.sleep(0.2)   # stage 0 may have been sent its copy a moment after stage 1 answered

        a = raw(port, head("/v1/completions", "Content-Length: 4000", "Expect: 100-continue"))
        got = b""
        while not got.endswith(b"\r\n\r\n"):
            piece = a.recv(4096)
            if not piece:
                break
            got += piece
        check(got.startswith(b"HTTP/1.1 100"), "Expect: 100-continue is answered: %r" % got)
        a.sendall(b"x" * 3999)
        code, h, _ = answer(raw(port, head("/v1/completions", "Content-Length: 4000") + b"y" * 4000))
        check(code == 429 and h.get("retry-after"), "a body over the total is refused for now (%d)" % code)
        a.sendall(b"x")
        code, _, data = answer(a)
        check(code == 200 and json.loads(data)["stage"] == "stage1", "the body being read is served (%d)" % code)
        check(until(lambda: req(port, "POST", "/v1/completions", b"y" * 4000)[0] == 200),
              "the total is given back")

    # Slow clients: a head and a body that trickle past their time.
    s0.bodies, s1.bodies = [], []
    with Proxy(s0, s1, "--read-timeout", "1", "--body-timeout", "1.5", "--max-buffered-bytes", "100") as port:
        def trickle(s, seconds):
            """A byte every 0.2 s; how long the proxy took to answer or close."""
            t0 = time.time()
            s.settimeout(0.2)
            while time.time() - t0 < seconds:
                try:
                    s.sendall(b"a")
                    s.recv(1, socket.MSG_PEEK)
                    break
                except socket.timeout:
                    continue
                except OSError:
                    break
            s.settimeout(15)
            return time.time() - t0

        s = raw(port, b"POST /v1/completions HTTP/1.1\r\nX-Slow: ")
        check(trickle(s, 12) < 8, "a head that trickles is cut off")
        s.close()
        s = raw(port, head("/v1/completions", "Content-Length: 90"))
        check(trickle(s, 12) < 8, "a body that trickles is cut off")
        code, _, _ = answer(s)
        check(code == 408, "a body that trickles is answered 408 (%d)" % code)
        s = raw(port, head("/v1/completions", "Content-Length: 90") + b"part")
        s.close()
        time.sleep(0.2)
        check(posts() == 0, "part of a body reached a stage")
        check(until(lambda: req(port, "POST", "/v1/completions", b"z" * 90)[0] == 200),
              "a body cut off or abandoned gives its bytes back")

    # POSTs at once. The held ones stream; one client leaves, and its request still runs to its end.
    with Proxy(s0, s1, "--max-requests", "2") as port:
        held = [raw(port, head("/hold", "Content-Length: 2") + b"{}") for _ in range(2)]
        for s in held:
            got = b""
            while b"first" not in got:
                piece = s.recv(4096)
                if not piece:
                    break
                got += piece
            check(b"first" in got, "a stream arrives while it runs: %r" % got)
        t0 = time.time()
        code, h, _ = answer(raw(port, head("/v1/completions", "Content-Length: 2") + b"{}"))
        check(code == 429 and h.get("retry-after") and time.time() - t0 < 5,
              "a POST over the cap is refused at once (%d)" % code)
        check(req(port, "GET", "/health")[0] == 200, "health answers while every POST slot is taken")
        held[0].close()
        time.sleep(0.3)
        check(not served(port), "a client that left still holds its slot while the stages run its request")
        s0.release.set()
        s1.release.set()
        check(until(lambda: len(s0.finished) == 2 and len(s1.finished) == 2),
              "both requests ran to their end in both stages (%d, %d)" % (len(s0.finished), len(s1.finished)))
        check(until(lambda: served(port)), "the slots are given back")
        held[1].close()

    # Connections: idle ones fill the cap until their time is up.
    with Proxy(s0, s1, "--max-connections", "2", "--read-timeout", "4") as port:
        # The probe that saw the proxy up may still hold a connection for a moment.
        time.sleep(0.5)
        idle = [raw(port, b"") for _ in range(2)]
        time.sleep(0.2)
        t0 = time.time()
        try:
            code = req(port, "GET", "/health")[0]
        except (OSError, http.client.HTTPException):
            code = 503   # reset before its answer was read: refused all the same
        check(code == 503 and time.time() - t0 < 5, "a connection over the cap is refused (%d)" % code)
        check(until(lambda: served(port)), "idle connections time out and give their place back")
        for s in idle:
            s.close()

    # The stages' API key, before the body: the client declares one and sends none of it.
    s0.key = s1.key = "right"
    s0.bodies, s1.bodies = [], []
    with Proxy(s0, s1) as port:
        for what, lines in (("no key", []), ("a wrong key", ["Authorization: Bearer wrong"])):
            t0 = time.time()
            code, _, data = answer(raw(port, head("/v1/completions", "Content-Length: 1000000", *lines)))
            check(code == 401 and b"invalid api key" in data and time.time() - t0 < 5,
                  "%s is the stage's 401 before the body (%d %r)" % (what, code, data))
        check(posts() == 0, "a request without the key reached a stage's POST")
        check(served(port, {"Authorization": "Bearer right"}), "the right key is served")
        check(req(port, "POST", "/ping", b"{}")[0] == 200, "POST /ping needs no key, as at the stages")
        code, _, _ = answer(raw(port, head("/ping", "Content-Length: 4097")))
        check(code == 413, "POST /ping keeps its own small bound (%d)" % code)


def who_is_asking(check):
    s0, s1 = Fake("stage0"), Fake("stage1")
    with Proxy(s0, s1) as port:
        s0.heads, s1.heads = [], []
        code, _, _ = answer(raw(port, (
            "POST /v1/completions HTTP/1.1\r\nHost: box.lan:8000\r\nOrigin: http://box.lan:8000\r\n"
            "Content-Length: 2\r\n\r\n{}").encode()))
        check(code == 200, "a request with a Host and an Origin is served (%d)" % code)
        check(until(lambda: s0.heads), "stage 0 got the request")
        for m, p, h in s0.heads + s1.heads:
            check(h.get_all("Host") == ["box.lan:8000"] and h.get_all("Origin") == ["http://box.lan:8000"],
                  "a stage gets the client's Host and Origin: %s %s %r" % (m, p, h.items()))
            check(h.get("Via") is None and h.get("X-Forwarded-For") is None,
                  "a client on this machine is not marked: %s %s %r" % (m, p, h.items()))
        s0.heads, s1.heads = [], []
        for name in ("Host", "Authorization", "X-Api-Key", "Origin"):
            for line in ("POST /v1/completions", "GET /v1/models"):
                code, _, _ = answer(raw(port, (
                    "%s HTTP/1.1\r\nHost: x\r\n%s: a\r\n%s: b\r\nContent-Length: 0\r\n\r\n"
                    % (line, name, name.lower())).encode()))
                check(code == 400, "%s with %s twice is refused (%d)" % (line, name, code))
        check(not s0.heads and not s1.heads, "a refused request reached a stage")

    # A client on another machine, which a loopback test cannot be: the headers alone.
    spec = importlib.util.spec_from_file_location("pipe_proxy", PROXY)
    proxy = importlib.util.module_from_spec(spec)
    sys.dont_write_bytecode = True
    spec.loader.exec_module(proxy)

    def forwarded(peer, *pairs):
        m = http.client.HTTPMessage()
        for k, v in pairs:
            m[k] = v
        return proxy.forward_headers(m, peer)

    h = forwarded("192.0.2.7", ("Host", "localhost"), ("X-Forwarded-For", "198.51.100.1"),
                  ("x-forwarded-for", "198.51.100.2"), ("Via", "1.1 a"))
    check(h == {"Host": "localhost", "X-Forwarded-For": "198.51.100.1, 198.51.100.2, 192.0.2.7",
                "Via": "1.1 a, 1.1 pipe-proxy", "Connection": "close"},
          "a client on another machine is marked, whatever Host it names: %r" % h)
    h = forwarded("127.0.0.1")
    check(h and h.get("Via") and "Host" not in h, "a client that names no Host is marked: %r" % h)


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
    bounds(check)
    who_is_asking(check)
    for f in fails:
        print("FAIL:", f)
    print("pipe_proxy_test: %s" % ("ok" if not fails else "%d failure(s)" % len(fails)))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
