"""Run the support-report test service on 127.0.0.1 with fabricated responses."""

import hashlib
import json
import socket
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from threading import Thread


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        if self.path == "/shutdown":
            self.send_response(204)
            self.end_headers()
            Thread(target=self.server.shutdown, daemon=True).start()
            return

        content = self.rfile.read(int(self.headers["Content-Length"]))
        digest = hashlib.sha256(content).hexdigest()
        arm = self.path.split("/")[1]
        with record.open("a", encoding="ascii") as stream:
            stream.write(f"{arm} {digest}\n")
        if (
            self.headers["Authorization"] != "Bearer fixture.ticket.signature"
            or self.headers["Content-Type"] != "application/json; charset=utf-8"
        ):
            self.send_error(500)
            return

        # Store before disconnecting, so a retry exercises an ambiguous outcome.
        media_type = "application/json"
        if arm in {"missing", "html", "bogus_json"}:
            status = 404 if arm == "missing" else 200
            media_type = "application/json" if arm == "bogus_json" else "text/html"
            body = b"<!doctype html><html><title>Brilliance</title><body>Home</body></html>"
        elif arm == "drop":
            if self.server.saved is None:
                self.server.saved = digest
                self.send_response(201)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", "200")
                self.end_headers()
                self.wfile.write(b'{"receipt":')
                self.connection.shutdown(socket.SHUT_RDWR)
                return
            status = 200 if self.server.saved == digest else 409
        else:
            status = int(arm.removesuffix("_unavailable"))
        if arm not in {"missing", "html", "bogus_json"}:
            reply = responses.get(arm, responses[str(status)])
            body = json.dumps(reply).encode()
        self.send_response(status)
        self.send_header("Content-Type", media_type)
        self.send_header("Content-Length", str(len(body)))
        if status == 429:
            self.send_header("Retry-After", "1")
        self.end_headers()
        self.wfile.write(body)


record, ready, fixture = map(Path, sys.argv[1:])
responses = json.loads(fixture.read_bytes())
with HTTPServer(("127.0.0.1", 0), Handler) as httpd:
    httpd.saved = None
    # The test reads the file as soon as it exists, so it appears whole and closed.
    partial = ready.with_name(ready.name + ".tmp")
    partial.write_text(str(httpd.server_port), encoding="ascii")
    partial.replace(ready)
    httpd.serve_forever()
