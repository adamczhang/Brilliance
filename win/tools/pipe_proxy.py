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

Usage (win\\tools\\serve-pipe.ps1 starts it hidden):
  python pipe_proxy.py --port 8000 --first 8001 --last 8002 [--listen 127.0.0.1] [--log FILE]

Loopback only unless --listen says otherwise (the manager's word, 2026-12-07). Standard library only.
"""

import argparse
import http.client
import http.server
import socket
import socketserver
import sys
import threading
import time

HOP = {"connection", "keep-alive", "proxy-connection", "transfer-encoding", "te", "trailer",
       "upgrade", "content-length", "host"}


def log(msg):
    sys.stderr.write(time.strftime("%I:%M:%S %p ") + msg + "\n")
    sys.stderr.flush()


class Upstream:
    """One request to one stage, started on a thread so both stages get it at once."""

    def __init__(self, port, method, path, headers, body, timeout):
        self.port, self.method, self.path = port, method, path
        self.headers, self.body, self.timeout = headers, body, timeout
        self.conn = None
        self.sock = None
        self.resp = None
        self.error = None
        self.ready = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self.thread.start()
        return self

    def _run(self):
        try:
            self.conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=self.timeout)
            self.conn.request(self.method, self.path, body=self.body, headers=self.headers)
            self.sock = self.conn.sock
            self.resp = self.conn.getresponse()
        except Exception as e:  # noqa: BLE001 -- any failure is the stage's answer
            self.error = e
        finally:
            self.ready.set()

    def close(self):
        """Closes the connection for real, so the stage sees it go (a response's file keeps the
        socket open past HTTPConnection.close, and a thread may be blocked reading it)."""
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

    def log_message(self, fmt, *args):  # quiet: one line a request is written by do_*
        pass

    def _forward_headers(self):
        h = {k: v for k, v in self.headers.items() if k.lower() not in HOP}
        h["Connection"] = "close"
        return h

    def _send_error(self, code, text):
        body = ('{"error":{"message":"%s","type":"pipeline"}}' % text.replace('"', "'")).encode()
        try:
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)
        except OSError:
            pass
        self.close_connection = True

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

    def do_POST(self):
        cfg = self.server.cfg
        n = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(n) if n else b""
        h = self._forward_headers()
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


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--port", type=int, required=True, help="the port clients use")
    ap.add_argument("--first", type=int, required=True, help="stage 0's port")
    ap.add_argument("--last", type=int, required=True, help="stage 1's port")
    ap.add_argument("--listen", default="127.0.0.1", help="address to bind (loopback by default)")
    ap.add_argument("--timeout", type=float, default=3600.0, help="seconds an upstream may stay silent")
    ap.add_argument("--log", default="", help="append the proxy's lines to this file")
    cfg = ap.parse_args()
    if cfg.log:
        sys.stderr = open(cfg.log, "a", buffering=1, encoding="utf-8")
    srv = Server((cfg.listen, cfg.port), Handler)
    srv.cfg = cfg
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
