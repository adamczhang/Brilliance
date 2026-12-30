import asyncio, os, sys, threading, time, unittest
from http.server import BaseHTTPRequestHandler, HTTPServer, ThreadingHTTPServer
from pathlib import Path
from unittest import mock
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import radiance_client
from radiance_client import (SERVERS_ENV, ListError, ListFetcher, configured_servers, fetch_list,
                             proxy_fetch, proxy_target)


class TestProxyTarget(unittest.TestCase):
    def test_models_path(self):
        self.assertEqual(proxy_target("models", "http://127.0.0.1:8084"),
                         "http://127.0.0.1:8084/v1/models")

    def test_https_accepted(self):
        self.assertEqual(proxy_target("models", "https://radiance.example:8000"),
                         "https://radiance.example:8000/v1/models")

    def test_trailing_slashes_stripped(self):
        self.assertEqual(proxy_target("models", "http://host:8000///"),
                         "http://host:8000/v1/models")

    def test_loras_path_names_the_model(self):
        self.assertEqual(proxy_target("loras", "http://host:8000/", "qwen-image"),
                         "http://host:8000/v1/loras?model=qwen-image")

    def test_loras_model_is_url_encoded(self):
        self.assertEqual(proxy_target("loras", "http://host:8000", "a b/c&d=e?"),
                         "http://host:8000/v1/loras?model=a%20b%2Fc%26d%3De%3F")

    def test_loras_without_model_raises(self):
        for model in (None, "", "   "):
            with self.assertRaises(ValueError):
                proxy_target("loras", "http://host:8000", model)

    def test_bad_scheme_raises(self):
        for url in ("ftp://host:8000", "file:///etc/passwd", "host:8000", "javascript:alert(1)",
                    "//host:8000"):
            with self.assertRaises(ValueError, msg=url):
                proxy_target("models", url)

    def test_query_or_fragment_raises(self):
        # appended after a query or fragment, /v1/models would leave the path
        for url in ("http://host:8000/?x=", "http://host:8000#a", "http://host:8000/?"):
            with self.assertRaises(ValueError, msg=url):
                proxy_target("models", url)

    def test_empty_url_raises(self):
        for url in ("", "   ", None, "http://", "https:///"):
            with self.assertRaises(ValueError, msg=repr(url)):
                proxy_target("models", url)

    def test_unknown_kind_raises(self):
        for kind in ("", "chat", "videos", "../models"):
            with self.assertRaises(ValueError, msg=kind):
                proxy_target(kind, "http://host:8000", "m")

    def test_userinfo_and_metadata_and_bad_port_refused(self):
        for url in (
            "http://user:pass@127.0.0.1:8000",
            "http://169.254.169.254/latest",
            "http://[fe80::1]:8000",
            "http://100.100.100.200:80",
            "http://metadata.google.internal",
            "http://127.0.0.1:notaport",
            "http://127.0.0.1:8000\r\nX-Inject: 1",
        ):
            with self.assertRaises(ValueError, msg=url):
                proxy_target("models", url)

    def test_allowlist_restricts_hosts(self):
        self.assertEqual(
            proxy_target("models", "http://127.0.0.1:8000", allowed_hosts=["127.0.0.1"]),
            "http://127.0.0.1:8000/v1/models",
        )
        with self.assertRaises(ValueError):
            proxy_target("models", "http://10.0.0.5:8000", allowed_hosts=["127.0.0.1"])

    def test_proxy_fetch_enforces_byte_cap(self):
        class BigHandler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass
            def do_GET(self):
                body = b"x" * 2048
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)

        srv = HTTPServer(("127.0.0.1", 0), BigHandler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            url = f"http://127.0.0.1:{srv.server_address[1]}/v1/models"
            st, _ct, data = proxy_fetch(url, timeout=5.0, max_bytes=4096)
            self.assertEqual(st, 200)
            self.assertEqual(len(data), 2048)
            with self.assertRaises(ValueError):
                proxy_fetch(url, timeout=5.0, max_bytes=1024)
        finally:
            srv.shutdown()
            srv.server_close()


class TestConfiguredServers(unittest.TestCase):
    def test_default_is_the_nodes_default_server(self):
        self.assertEqual(sorted(configured_servers("").values()),
                         ["http://127.0.0.1:8000", "http://localhost:8000"])

    def test_the_environment_replaces_the_default(self):
        with mock.patch.dict(os.environ, {SERVERS_ENV: "http://192.0.2.20:8000/, https://gpu.lan"}):
            self.assertEqual(sorted(configured_servers().values()),
                             ["http://192.0.2.20:8000", "https://gpu.lan"])

    def test_a_bad_address_is_named(self):
        for text in ("gpu.lan:8000", "http://a:b", "http://user:pw@host:8000", "http://h:8000/?x=1"):
            with self.assertRaises(ValueError, msg=text):
                configured_servers(text)


class ListStub(BaseHTTPRequestHandler):
    seen: list[str] = []

    def log_message(self, *a):  # keep the test output clean
        pass

    def do_GET(self):
        self.seen.append(self.path)
        mode = self.path.split("/")[1]
        if mode == "redirect":
            self.send_response(302)
            self.send_header("Location", "/plain/v1/models")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        self.send_response(404 if mode == "missing" else 200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        if mode == "gzip":
            self.send_header("Content-Encoding", "gzip")
        self.end_headers()  # no Content-Length: the body ends with the connection
        try:
            if mode == "big":
                for _ in range(64):
                    self.wfile.write(b" " * 1024)
            elif mode == "trickle":
                for _ in range(100):
                    self.wfile.write(b" ")
                    time.sleep(0.1)
            else:
                self.wfile.write(b'{"data": []}')
        except OSError:  # the client stopped reading
            pass


class TestFetchList(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = ThreadingHTTPServer(("127.0.0.1", 0), ListStub)
        cls.srv.daemon_threads = True
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        cls.url = f"http://127.0.0.1:{cls.srv.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()

    def setUp(self):
        ListStub.seen.clear()

    def refused(self, status, server_url, servers, **kw):
        with self.assertRaises(ListError) as cm:
            fetch_list("models", server_url, servers=configured_servers(servers), **kw)
        self.assertEqual(cm.exception.status, status, str(cm.exception))
        return str(cm.exception)

    def test_a_configured_server_answers(self):
        servers = configured_servers(self.url)
        self.assertEqual(fetch_list("models", self.url + "/", servers=servers),
                         (200, b'{"data": []}', True))
        self.assertEqual(fetch_list("loras", self.url, "a b", servers=servers)[0], 200)
        self.assertEqual(ListStub.seen, ["/v1/models", "/v1/loras?model=a%20b"])

    def test_the_servers_own_refusal_is_handed_back(self):
        base = self.url + "/missing"
        self.assertEqual(fetch_list("models", base, servers=configured_servers(base))[0], 404)

    def test_a_lan_server_is_asked_once_configured(self):
        base = "http://192.0.2.20:8000"
        with mock.patch.object(radiance_client.requests, "get",
                               side_effect=radiance_client.requests.ConnectionError("no")) as get:
            self.assertIn("RADIANCE_SERVERS", self.refused(403, base, ""))
            get.assert_not_called()
            self.refused(502, base, base)
            self.assertEqual(get.call_args.args, (base + "/v1/models",))
            self.assertIs(get.call_args.kwargs["allow_redirects"], False)

    def test_an_unconfigured_server_is_never_asked(self):
        port = self.url.rsplit(":", 1)[1]
        for url in (self.url, f"http://localhost:{port}", self.url + "/admin"):
            self.refused(403, url, "http://127.0.0.1:1")
        self.refused(403, self.url + "/admin", self.url)
        self.refused(403, self.url.replace("http:", "https:"), self.url)
        for url in (f"http://127.0.0.1:1@127.0.0.1:{port}", self.url + "/?", self.url + "\\x", "", None):
            self.refused(400, url, self.url)
        self.assertEqual(ListStub.seen, [])

    def test_a_bad_setting_is_named(self):
        with mock.patch.dict(os.environ, {SERVERS_ENV: "nonsense"}):
            with self.assertRaises(ListError) as cm:
                fetch_list("models", self.url)
        self.assertEqual(cm.exception.status, 500)
        self.assertIn(SERVERS_ENV, str(cm.exception))

    def test_host_allowlist_can_only_narrow_the_configured_servers(self):
        with mock.patch.dict(os.environ, {"RADIANCE_PROXY_ALLOWLIST": "127.0.0.1"}):
            self.refused(403, self.url, "http://127.0.0.1:1")
        with mock.patch.dict(os.environ, {"RADIANCE_PROXY_ALLOWLIST": "localhost"}):
            self.assertIn("RADIANCE_PROXY_ALLOWLIST", self.refused(400, self.url, self.url))
        self.assertEqual(ListStub.seen, [])

    def test_a_redirect_is_not_followed(self):
        base = self.url + "/redirect"
        self.assertIn("redirects", self.refused(502, base, base))
        self.assertEqual(ListStub.seen, ["/redirect/v1/models"])

    def test_a_long_answer_is_cut_off(self):
        base = self.url + "/big"
        self.assertIn("more than", self.refused(502, base, base, max_bytes=4096))

    def test_a_compressed_answer_is_refused(self):
        base = self.url + "/gzip"
        self.assertIn("compressed", self.refused(502, base, base))

    def test_an_answer_that_trickles_is_given_up_in_time(self):
        base = self.url + "/trickle"
        with mock.patch.dict(os.environ, {SERVERS_ENV: base}):
            t0 = time.monotonic()
            with self.assertRaises(ListError) as cm:
                asyncio.run(ListFetcher(timeout=0.5).get("models", base))
        self.assertEqual(cm.exception.status, 504)
        self.assertLess(time.monotonic() - t0, 5)


class TestListFetcher(unittest.TestCase):
    def test_results_and_errors_reach_the_caller(self):
        def fetch(kind, server_url, model, timeout):
            if kind == "loras":
                raise ListError(403, "no")
            return 200, b"{}", True

        fetcher = ListFetcher(fetch)
        self.assertEqual(asyncio.run(fetcher.get("models", "u")), (200, b"{}", True))
        with self.assertRaises(ListError) as cm:
            asyncio.run(fetcher.get("loras", "u", "m"))
        self.assertEqual(cm.exception.status, 403)

    def test_stuck_fetches_are_bounded_and_give_their_places_back(self):
        release, calls = threading.Event(), []

        def fetch(kind, server_url, model, timeout):
            calls.append(kind)
            release.wait(20)
            return 200, b"{}", True

        fetcher = ListFetcher(fetch, fetches=2, timeout=0.2)

        async def status():
            try:
                return (await fetcher.get("models", "u"))[0]
            except ListError as e:
                return e.status

        async def three():
            return await asyncio.gather(status(), status(), status())

        self.assertEqual(sorted(asyncio.run(three())), [503, 504, 504])
        self.assertEqual(asyncio.run(status()), 503)  # the two are still stuck
        self.assertEqual(len(calls), 2)
        release.set()
        end = time.monotonic() + 10
        while (got := asyncio.run(status())) != 200 and time.monotonic() < end:
            time.sleep(0.02)
        self.assertEqual(got, 200)


if __name__ == "__main__":
    unittest.main()
