"""pipe_proxy.py -- Brilliance (0.4.2): the front of the 2xTP2 pipeline prototype.

The prototype (hugypufy's pp2xtp2, ported to Windows) runs as two radiance servers: stage 0 holds
the model's first layers and plans every step; stage 1 holds the rest, the head and the drafter, and
mirrors stage 0's plans. Both must receive every request: stage 0 admits it, stage 1 parks it until
stage 0's plan admits it. This proxy is the one address clients use:

  POST (completions, chat, messages, ...)  sent to both stages at once; the client gets stage 1's
                                           answer, streamed as it comes; stage 0's is read and
                                           dropped (its tokens are stage 1's anyway).
  A client that goes away does NOT cancel the request in the stages: a cancel reaches the two
  processes at different steps, and stage 1 then builds a step that differs from stage 0's plan,
  which aborts the pipeline. The request runs to its end (max_tokens bounds it) and both answers are
  drained. A request stage 0 refuses (its answer is an error) is closed at stage 1 too, where it is
  still parked waiting for a plan that will never admit it.
  GET /health                              200 only when both stages answer 200
  any other GET                            stage 1's answer

A request that one stage refuses or cannot take is answered with that stage's error (stage 1's
first), and the other stage's connection is closed so it cancels too.

What a client can make the proxy hold is bounded, and a refusal comes before the work it saves:
  connections (--max-connections)          one thread each; over the cap the answer is 503
  POSTs at once (--max-requests)           running, or parked in the stages; over the cap, 429
  the API key                              a POST's credentials are tried on stage 1 (GET /v1/models)
                                           before its body is read, so the stages' own key setting
                                           decides and the proxy holds no key
  a body (--max-body-bytes)                413; a body without a Content-Length is refused with 411
  all bodies held (--max-buffered-bytes)   429; a body counts until both stages have been sent it
  a slow client                            --read-timeout for the request head and for each wait,
                                           --body-timeout for a whole body (408), --write-timeout
                                           for a client that stops taking its answer
GET /health needs a connection, not a POST slot, so it answers while every POST slot is taken.

The stages see the client's own Host and Origin, so their rules for browser pages hold through the
proxy. A client on another machine is marked with Via and X-Forwarded-For: its request reaches a stage
over loopback, and an unmarked one could pass for this machine's operator.

Usage (win\\tools\\serve-pipe.ps1 starts it hidden):
  python pipe_proxy.py --port 8000 --first 8001 --last 8002 [--listen 127.0.0.1] [--log FILE]

Loopback only unless --listen says otherwise. Standard library only.
"""

import argparse
import http.client
import http.server
import io
import json
import socket
import socketserver
import sys
import threading
import time

HOP = {"connection", "keep-alive", "proxy-connection", "transfer-encoding", "te", "trailer",
       "upgrade", "content-length", "host", "expect"}

CHUNK = 65536
HEAD_LIMIT = 128 * 1024   # bytes of request line and headers
PING_LIMIT = 4096         # the stages' own bound on a POST /ping body
KEY_CHECK_S = 10.0        # a stage answers GET /v1/models from memory
LINGER_S = 2.0            # how long a refused client may go on sending before the close


def log(msg):
    sys.stderr.write(time.strftime("%I:%M:%S %p ") + msg + "\n")
    sys.stderr.flush()


def forward_headers(headers, peer):
    """The headers a stage gets for a request from the address `peer`, or None when one that decides
    who is asking came twice (the stages refuse that too, but a dict would keep one copy)."""
    for k in ("Host", "Authorization", "X-Api-Key", "Origin"):
        if len(headers.get_all(k) or []) > 1:
            return None
    h = {k: v for k, v in headers.items() if k.lower() not in HOP}
    host = headers.get("Host")
    if host:
        h["Host"] = host   # http.client then adds none of its own
    if peer not in ("127.0.0.1", "::1", "::ffff:127.0.0.1") or not host:
        for name, own in (("Via", "1.1 pipe-proxy"), ("X-Forwarded-For", peer)):
            said = headers.get_all(name) or []
            h = {k: v for k, v in h.items() if k.lower() != name.lower()}
            h[name] = ", ".join(said + [own])
    h["Connection"] = "close"
    return h


class Budget:
    """The bytes of request bodies the proxy holds, over all requests."""

    def __init__(self, limit):
        self.limit, self.used = limit, 0
        self.lock = threading.Lock()

    def take(self, n):
        with self.lock:
            if self.used + n > self.limit:
                return False
            self.used += n
            return True

    def give(self, n):
        with self.lock:
            self.used -= n


class Body:
    """A request body in pieces, counted against the budget until every stage has been sent it."""

    def __init__(self, budget, size, stages):
        self.budget, self.size, self.left = budget, size, stages
        self.chunks, self.held = [], 0
        self.lock = threading.Lock()

    def hold(self, n):
        if not self.budget.take(n):
            return False
        self.held += n
        return True

    def sent(self):
        """One stage is done with it, sent or failed."""
        with self.lock:
            self.left -= 1
            last = self.left == 0
        if last:
            self.free()

    def free(self):
        with self.lock:
            held, self.held = self.held, 0
            self.chunks = []
        self.budget.give(held)


class ClientReader(io.RawIOBase):
    """The client's socket for reading, with a deadline over the whole phase (the request head, then
    the body) beside the timeout of each wait: a client that sends a byte at a time ends too."""

    def __init__(self, sock, wait):
        super().__init__()
        self.sock, self.wait = sock, wait
        self.deadline, self.limit = 0.0, None

    def phase(self, seconds, limit=None):
        self.deadline, self.limit = time.monotonic() + seconds, limit

    def readable(self):
        return True

    def readinto(self, b):
        left = self.deadline - time.monotonic()
        if left <= 0:
            raise socket.timeout("the client took too long to send")
        if self.limit is not None and self.limit <= 0:
            raise http.client.HTTPException("the request head is over %d bytes" % HEAD_LIMIT)
        self.sock.settimeout(min(self.wait, left))
        n = self.sock.recv_into(b)
        if self.limit is not None:
            self.limit -= n
        return n


class Upstream:
    """One request to one stage, started on a thread so both stages get it at once."""

    def __init__(self, port, method, path, headers, body, timeout):
        self.port, self.method, self.path = port, method, path
        self.headers, self.body, self.timeout = headers, body, timeout
        self.conn = None
        self.sock = None
        self.resp = None
        self.error = None
        self.closed = False
        self.ready = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self.thread.start()
        return self

    def _run(self):
        try:
            self.conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=self.timeout)
            self.conn.connect()
            self.sock = self.conn.sock   # before the body goes, so close() can end the sending too
            if self.closed:
                raise ConnectionAbortedError("closed before it was sent")
            headers, chunks = self.headers, None
            if self.body is not None:
                headers = dict(headers, **{"Content-Length": str(self.body.size)})
                chunks = self.body.chunks
            try:
                self.conn.request(self.method, self.path, body=chunks, headers=headers)
            finally:
                chunks = None
                self._body_done()
            self.resp = self.conn.getresponse()
        except Exception as e:  # noqa: BLE001 -- any failure is the stage's answer
            self.error = e
        finally:
            self._body_done()
            self.ready.set()

    def _body_done(self):
        body, self.body = self.body, None
        if body is not None:
            body.sent()

    def close(self):
        """Closes the connection for real, so the stage sees it go (a response's file keeps the
        socket open past HTTPConnection.close, and a thread may be blocked reading it)."""
        self.closed = True
        try:
            if self.sock is not None:
                self.sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        try:
            if self.conn is not None:
                self.conn.close()
        except Exception:  # noqa: BLE001
            pass


class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "brilliance-pipe-proxy"

    def setup(self):
        super().setup()
        cfg = self.server.cfg
        self.rfile.close()
        self.reader = ClientReader(self.connection, cfg.read_timeout)
        self.reader.phase(cfg.read_timeout, HEAD_LIMIT)
        self.rfile = io.BufferedReader(self.reader, 8192)
        self.expects = False   # the client waits for 100 Continue before it sends its body
        self.linger = False    # refused with some of the request unread

    def finish(self):
        # Closing over unread bytes resets the connection, and the client may lose the refusal.
        if self.linger:
            try:
                self.connection.shutdown(socket.SHUT_WR)
                end = time.monotonic() + LINGER_S
                while True:
                    left = end - time.monotonic()
                    if left <= 0:
                        break
                    self.connection.settimeout(left)
                    if not self.connection.recv(CHUNK):
                        break
            except OSError:
                pass
        super().finish()

    def log_message(self, fmt, *args):  # quiet: one line a request is written by do_*
        pass

    def handle_expect_100(self):
        """Answered in _read_body, once the request may send its body."""
        self.expects = True
        return True

    def send_response(self, code, message=None):
        # Reading left its own, shorter timeout on the socket.
        self.connection.settimeout(self.server.cfg.write_timeout)
        super().send_response(code, message)

    def send_error(self, code, message=None, explain=None):
        """The base class's refusals: a request head it cannot take, a method without a do_*."""
        self.linger = True
        super().send_error(code, message, explain)

    def _forward_headers(self):
        """forward_headers for this client; None once the request is refused."""
        h = forward_headers(self.headers, self.client_address[0])
        if h is None:
            self._refuse(400, "a Host, Authorization, X-Api-Key or Origin header was sent twice")
        return h

    def _send_error(self, code, text, retry_after=None):
        body = json.dumps({"error": {"message": text, "type": "pipeline"}}).encode()
        try:
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            if retry_after is not None:
                self.send_header("Retry-After", str(retry_after))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)
        except OSError:
            pass
        self.close_connection = True

    def _refuse(self, code, text, retry_after=None):
        """The proxy's own refusal of a request whose body is not (all) read."""
        log("%s %s: refused (%d): %s" % (self.command, self.path[:200], code, text))
        self.linger = True
        self._send_error(code, text, retry_after)

    def _relay(self, resp):
        """Stage 1's answer to the client: headers, then the body as it arrives."""
        self.send_response(resp.status, resp.reason)
        length = resp.getheader("Content-Length")
        for k, v in resp.getheaders():
            if k.lower() not in HOP:
                self.send_header(k, v)
        chunked = length is None
        if chunked:
            self.send_header("Transfer-Encoding", "chunked")
        else:
            self.send_header("Content-Length", length)
        self.send_header("Connection", "close")
        self.end_headers()
        while True:
            data = resp.read1(65536) if hasattr(resp, "read1") else resp.read(65536)
            if not data:
                break
            if chunked:
                self.wfile.write(b"%x\r\n" % len(data) + data + b"\r\n")
            else:
                self.wfile.write(data)
            self.wfile.flush()
        if chunked:
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
        self.close_connection = True

    def _body_length(self):
        """The declared length of the body, or None once the request is refused for it."""
        cfg = self.server.cfg
        if self.headers.get_all("Transfer-Encoding") or "Content-Length" not in self.headers:
            self._refuse(411, "a request body needs a Content-Length")
            return None
        said = set(v.strip() for v in self.headers.get_all("Content-Length"))
        text = said.pop()
        if said or not (text.isascii() and text.isdigit()):
            self._refuse(400, "the Content-Length is not one whole number")
            return None
        # A body over the whole budget could never be taken, however long the client retries.
        limit = min(cfg.max_body_bytes, cfg.max_buffered_bytes)
        if self._is_ping():
            limit = min(limit, PING_LIMIT)
        digits = text.lstrip("0") or "0"
        if len(digits) > 18 or int(digits) > limit:
            self._refuse(413, "the request body is over %d bytes" % limit)
            return None
        return int(digits)

    def _is_ping(self):
        return self.path.split("?", 1)[0] == "/ping"

    def _key_accepted(self, headers):
        """Whether stage 1 takes this request's credentials, asked before the body is read. A stage
        without an API key takes any; the stages answer POST /ping without one. The Origin and Host
        go along, so a page the stage refuses is refused here too. False once the client has its
        answer: the stage's own 401 or 403, or a 502 when the stage does not answer."""
        if self._is_ping():
            return True
        h = {k: v for k, v in headers.items() if k.lower() in ("authorization", "x-api-key", "host", "origin")}
        h["Connection"] = "close"
        u = Upstream(self.server.cfg.last, "GET", "/v1/models", h, None, KEY_CHECK_S).start()
        u.ready.wait()
        try:
            if u.error is not None:
                self._refuse(502, "stage 1 did not answer: %r" % (u.error,))
                return False
            if u.resp.status >= 400:
                log("POST %s: refused before its body: stage 1 answered %d" % (self.path[:200], u.resp.status))
                self.linger = True
                self._relay(u.resp)
                return False
            u.resp.read()
            return True
        finally:
            u.close()

    def _read_body(self, n):
        """The body, held in the budget; None once the request is refused or the client is gone."""
        cfg = self.server.cfg
        body = Body(self.server.bodies, n, 2)
        whole = False
        try:
            self.reader.phase(cfg.body_timeout)
            left = n
            while left:
                want = min(CHUNK, left)
                if not body.hold(want):
                    self._refuse(429, "the proxy holds as many request bodies as it may; retry shortly", 5)
                    return None
                if self.expects:
                    self.expects = False
                    self.send_response_only(100)
                    self.end_headers()
                data = self.rfile.read(want)
                if len(data) < want:
                    self.close_connection = True   # the client left partway
                    return None
                body.chunks.append(data)
                left -= want
            whole = True
            return body
        except socket.timeout:
            self._refuse(408, "the request body did not arrive in time")
            return None
        except OSError:
            self.close_connection = True
            return None
        finally:
            if not whole:
                body.free()

    def do_POST(self):
        srv = self.server
        if not srv.requests.acquire(blocking=False):
            return self._refuse(429, "the pipeline has as many requests as it may; retry shortly", 1)
        body = None
        try:
            n = self._body_length()
            if n is None:
                return
            h = self._forward_headers()
            if h is None or not self._key_accepted(h):
                return
            body = self._read_body(n)
            if body is not None:
                self._post_to_stages(h, body)
        finally:
            if body is not None:
                body.free()
            srv.requests.release()

    def _post_to_stages(self, h, body):
        cfg = self.server.cfg
        t0 = time.time()
        first = Upstream(cfg.first, "POST", self.path, h, body, cfg.timeout).start()
        last = Upstream(cfg.last, "POST", self.path, h, body, cfg.timeout).start()
        drain = None
        try:
            # Stage 1 answers once stage 0's plan admits the request; a stage-0 refusal closes it.
            while not last.ready.wait(0.05):
                if first.ready.is_set() and (first.error is not None or
                                             (first.resp is not None and first.resp.status >= 400)):
                    code = first.resp.status if first.resp is not None else 502
                    log("POST %s: stage 0 refused (%s); closing stage 1's" % (self.path, code))
                    last.close()
                    if first.resp is not None:
                        return self._relay(first.resp)
                    return self._send_error(502, "stage 0 did not answer: %r" % (first.error,))
            if last.error is not None:
                first.close()
                log("POST %s: stage 1 failed: %r" % (self.path, last.error))
                return self._send_error(502, "stage 1 did not answer: %r" % (last.error,))
            if last.resp.status >= 400:
                first.close()
                log("POST %s: stage 1 answered %d" % (self.path, last.resp.status))
                return self._relay(last.resp)
            # stage 0's answer is read and dropped beside stage 1's relay
            def drain_first():
                first.ready.wait()
                if first.error is not None:
                    log("POST %s: stage 0 failed: %r; closing stage 1's" % (self.path, first.error))
                    last.close()
                    return
                if first.resp.status >= 400:
                    log("POST %s: stage 0 answered %d; closing stage 1's" % (self.path, first.resp.status))
                    last.close()
                try:
                    while first.resp.read(65536):
                        pass
                except Exception:  # noqa: BLE001
                    pass
            drain = threading.Thread(target=drain_first, daemon=True)
            drain.start()
            try:
                self._relay(last.resp)
            except OSError:
                # The client left: stage 1's answer is drained to its end, not cancelled (above).
                log("POST %s: the client went away; the request runs to its end in both stages" % self.path)
                try:
                    while last.resp.read(65536):
                        pass
                except Exception:  # noqa: BLE001
                    pass
            log("POST %s: %d in %.2f s" % (self.path, last.resp.status, time.time() - t0))
        finally:
            last.close()
            if drain is not None:
                drain.join(timeout=cfg.timeout)
            first.close()

    def do_GET(self):
        cfg = self.server.cfg
        h = self._forward_headers()
        if h is None:
            return
        if self.path.rstrip("/") == "/health":
            ups = [Upstream(p, "GET", self.path, h, None, 10).start() for p in (cfg.first, cfg.last)]
            codes = []
            for u in ups:
                u.ready.wait()
                codes.append(u.resp.status if u.resp is not None else 0)
                if u.resp is not None:
                    u.resp.read()
                u.close()
            ok = all(c == 200 for c in codes)
            body = ('{"status":"%s","stage0":%d,"stage1":%d}' % ("ok" if ok else "down", codes[0], codes[1])).encode()
            self.send_response(200 if ok else 503)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)
            self.close_connection = True
            return
        u = Upstream(cfg.last, "GET", self.path, h, None, cfg.timeout).start()
        u.ready.wait()
        try:
            if u.error is not None:
                return self._send_error(502, "stage 1 did not answer: %r" % (u.error,))
            self._relay(u.resp)
        finally:
            u.close()


class Server(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = False

    BUSY_BODY = b'{"error":{"message":"the proxy has no free connection","type":"pipeline"}}'
    BUSY = (b"HTTP/1.1 503 Service Unavailable\r\nContent-Type: application/json\r\n"
            b"Content-Length: %d\r\nRetry-After: 1\r\nConnection: close\r\n\r\n" % len(BUSY_BODY)
            + BUSY_BODY)

    def __init__(self, address, handler, cfg):
        self.cfg = cfg
        self.connections = threading.BoundedSemaphore(cfg.max_connections)
        self.requests = threading.BoundedSemaphore(cfg.max_requests)
        self.bodies = Budget(cfg.max_buffered_bytes)
        self.busy_logged = None
        super().__init__(address, handler)

    def process_request(self, request, client_address):
        if not self.connections.acquire(blocking=False):
            return self._refuse_connection(request)
        try:
            super().process_request(request, client_address)
        except BaseException:   # no thread was started, so none will release it
            self.connections.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.connections.release()

    def _refuse_connection(self, request):
        """Runs on the accepting thread, so it never waits: a client whose request is still on its
        way may see the connection reset instead of the 503."""
        now = time.monotonic()
        if self.busy_logged is None or now - self.busy_logged >= 10:
            self.busy_logged = now
            log("all %d connections are taken: refusing new ones" % self.cfg.max_connections)
        try:
            request.setblocking(False)
            request.send(self.BUSY)
            request.shutdown(socket.SHUT_WR)
            request.recv(CHUNK)
        except OSError:
            pass
        finally:
            self.shutdown_request(request)

    def handle_error(self, request, client_address):
        e = sys.exc_info()[1]
        if isinstance(e, OSError):   # the client or a stage went away: not worth a traceback
            log("connection ended: %r" % (e,))
        else:
            super().handle_error(request, client_address)


def seconds(text):
    v = float(text)
    if not 0 < v <= 1e6:
        raise argparse.ArgumentTypeError("%s is not a number of seconds above 0" % text)
    return v


def count(text):
    v = int(text)
    if v < 1:
        raise argparse.ArgumentTypeError("%s is not 1 or more" % text)
    return v


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--port", type=int, required=True, help="the port clients use")
    ap.add_argument("--first", type=int, required=True, help="stage 0's port")
    ap.add_argument("--last", type=int, required=True, help="stage 1's port")
    ap.add_argument("--listen", default="127.0.0.1", help="address to bind (loopback by default)")
    ap.add_argument("--timeout", type=float, default=3600.0, help="seconds an upstream may stay silent")
    ap.add_argument("--log", default="", help="append the proxy's lines to this file")
    ap.add_argument("--max-connections", type=count, default=192, help="client connections at once")
    ap.add_argument("--max-requests", type=count, default=128,
                    help="POSTs at once, running or parked in the stages")
    ap.add_argument("--max-body-bytes", type=count, default=512 << 20, help="one request body")
    ap.add_argument("--max-buffered-bytes", type=count, default=1 << 30,
                    help="all request bodies held at once")
    ap.add_argument("--read-timeout", type=seconds, default=30.0,
                    help="seconds for a client's request head, and for each wait on its body")
    ap.add_argument("--body-timeout", type=seconds, default=300.0, help="seconds for a whole request body")
    # Below the stages' own 600 s: a stalled client must end here, where its answer is then drained.
    # At the stage it would cancel the request in stage 1 alone.
    ap.add_argument("--write-timeout", type=seconds, default=300.0,
                    help="seconds a client may take no more of its answer")
    cfg = ap.parse_args()
    if cfg.log:
        sys.stderr = open(cfg.log, "a", buffering=1, encoding="utf-8")
    srv = Server((cfg.listen, cfg.port), Handler, cfg)
    log("pipe proxy on %s:%d -> stage 0 :%d, stage 1 :%d" % (cfg.listen, cfg.port, cfg.first, cfg.last))
    try:
        srv.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
        log("pipe proxy stopped")


if __name__ == "__main__":
    main()
