"""1.0: nothing waits without end for the other side - a web page or picture has a total time, and a client has to
send its headers and body at a working pace.  Slow but steady uploads and long streamed answers are not cut.

    python -m unittest serve.test_deadlines -v
"""
import json
import socket
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

from serve import limits
from serve import server as S
from serve import websearch as W
from serve.frontend import ChatTemplate

ROOT = Path(__file__).resolve().parents[1]
CHAT = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 200}


class Dripping(BaseHTTPRequestHandler):
    """A page that never ends, a byte at a time: each read is quick, so no timeout per read stops it."""

    def log_message(self, *a):
        pass

    def do_GET(self):
        try:
            if self.path == "/headers":
                self.wfile.write(b"HTTP/1.0 200 OK\r\nX-Long: ")
            else:
                self.send_response(200)
                self.send_header("Content-Type", "text/plain")
                if self.path == "/ok":
                    self.send_header("Content-Length", "2")
                self.end_headers()
                if self.path == "/ok":
                    self.wfile.write(b"ok")
                    return
            for _ in range(300):
                self.wfile.write(b"a")
                time.sleep(0.05)
        except OSError:
            pass


class Outgoing(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.site = ThreadingHTTPServer(("127.0.0.1", 0), Dripping)
        cls.site.daemon_threads = True
        cls.site.block_on_close = False
        threading.Thread(target=cls.site.serve_forever, daemon=True).start()
        cls.root = f"http://127.0.0.1:{cls.site.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.site.shutdown()
        cls.site.server_close()

    def setUp(self):
        for peer in (None, lambda ip: None):
            W.configure({"search": "searxng", "searxng_url": self.root, "fetch": True, "total_s": 1}, public_peer=peer)
        self.addCleanup(W.configure, None)

    def fetch(self, path, **kw):
        t0 = time.monotonic()
        try:
            return W.fetch(self.root + path, seen=self.root + path, **kw)["text"], time.monotonic() - t0
        except W.WebError as e:
            return e, time.monotonic() - t0

    def test_a_page_has_a_total_time(self):
        for path in ("/body", "/headers"):
            out, took = self.fetch(path)
            self.assertIsInstance(out, W.WebError, path)
            self.assertIn("took longer than", str(out))
            self.assertLess(took, 5, path)
        self.assertEqual(self.fetch("/ok")[0], "ok")

    def test_the_setting(self):
        ask = {"search": "searxng", "searxng_url": self.root}
        self.assertEqual(W.configure(ask)["total_s"], 45)
        self.assertEqual(W.configure({**ask, "timeout_s": 60})["total_s"], 180)     # a longer read asked for: more in all
        for bad in (0, -1, True, "45", float("nan")):
            with self.assertRaises(ValueError):
                W.configure({**ask, "total_s": bad})

    def test_the_search_service_has_it_too(self):
        t0 = time.monotonic()
        with self.assertRaises(W.WebError):
            W.search("a question")
        self.assertLess(time.monotonic() - t0, 5)

    def test_a_cancelled_request_stops_the_download(self):
        W.CONFIG["total_s"] = 60
        cancel = threading.Event()
        threading.Timer(0.5, cancel.set).start()
        out, took = self.fetch("/body", cancel=cancel)
        self.assertIsInstance(out, W.WebError)
        self.assertLess(took, 5)

    def test_a_client_that_left_stops_the_download(self):
        W.CONFIG["total_s"] = 60
        t0 = time.monotonic()
        limits.set_client(lambda: time.monotonic() - t0 > 0.5)
        self.addCleanup(limits.set_client, None)
        self.assertLess(self.fetch("/body")[1], 5)

    def test_a_picture_has_a_total_time(self):
        with mock.patch.object(S, "public_url"), mock.patch.object(S, "public_peer"), \
                mock.patch.object(S, "PICTURE_TOTAL_S", 1):
            t0 = time.monotonic()
            with self.assertRaisesRegex(ValueError, "took longer than"):
                S.Vision.download(self.root + "/body")
            self.assertLess(time.monotonic() - t0, 5)
            self.assertEqual(S.Vision.download(self.root + "/ok"), b"ok")


class Incoming(unittest.TestCase):
    def setUp(self):
        tok = S.ByteTokenizer()
        self.engine = S.MockEngine(tok, "x" * 100)
        self.svc = S.Service(self.engine, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.httpd = S.serve(self.svc, port=0)
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)
        for name, value in (("HEADER_TIMEOUT_S", 1.0), ("BODY_TIMEOUT_S", 1.0)):
            p = mock.patch.object(S, name, value)
            p.start()
            self.addCleanup(p.stop)

    def send(self, pieces, pause=0.0, head=None, path="/v1/chat/completions", length=None):
        """Sends the pieces with a pause before each, then reads to the end -> (the answer, seconds since the first byte)."""
        with socket.create_connection(self.httpd.server_address[:2], timeout=20) as s:
            t0 = time.monotonic()
            s.sendall(head if head is not None else (f"POST {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: "
                      f"application/json\r\nContent-Length: {length}\r\n\r\n").encode())
            out = b""
            try:
                for piece in pieces:
                    time.sleep(pause)
                    s.sendall(piece)
            except OSError:
                pass
            try:
                while chunk := s.recv(65536):
                    out += chunk
            except TimeoutError:
                return None, time.monotonic() - t0
            except OSError:
                pass
            return out, time.monotonic() - t0

    def test_headers_that_never_end(self):
        out, took = self.send([], head=b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n")
        self.assertEqual(out, b"")
        self.assertLess(took, 5)
        out, took = self.send([b"X-%d: 1\r\n" % i for i in range(30)], pause=0.1, head=b"GET /health HTTP/1.1\r\n")
        self.assertEqual(out, b"")                              # steady lines, but headers are small: a total

    def test_a_body_that_stops_or_trickles(self):
        body = json.dumps(CHAT).encode()
        out, took = self.send([body[:20]], length=len(body))
        self.assertIn(b" 408 ", out.split(b"\r\n")[0])
        self.assertIn(b"did not arrive", out)
        self.assertLess(took, 5)
        out, took = self.send([b" "] * 60, pause=0.05, length=100000)       # never idle, but far below any real speed
        self.assertTrue(out == b"" or b" 408 " in out, out)
        out, took = self.send([], length=0, head=b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: "
                              b"application/json\r\nTransfer-Encoding: chunked\r\n\r\n10\r\nabc")
        self.assertIn(b" 408 ", out)

    def test_a_slow_steady_upload_is_read(self):
        body = json.dumps({**CHAT, "messages": [{"role": "user", "content": "word " * 6000}]}).encode()
        step = len(body) // 25 + 1
        out, took = self.send([body[i:i + step] for i in range(0, len(body), step)], pause=0.12, length=len(body))
        self.assertGreater(took, 2.5)                           # well over both limits
        self.assertIn(b" 200 ", out.split(b"\r\n")[0], out[:300])

    def test_a_long_streamed_answer_is_not_cut(self):
        self.engine.delay = 0.03
        body = json.dumps({**CHAT, "stream": True}).encode()
        out, took = self.send([body], length=len(body))
        self.assertGreater(took, 2.5)
        self.assertTrue(out.rstrip().endswith(b"data: [DONE]"), out[-300:])

    def test_the_setting(self):
        self.assertEqual(S.stream_write_timeout("0"), 0)
        with mock.patch.object(S, "BODY_TIMEOUT_S", 0.0), mock.patch.object(S, "HEADER_TIMEOUT_S", 0.0):    # 0: no limit
            body = json.dumps(CHAT).encode()
            out, took = self.send([body[:20], body[20:]], pause=0.8, length=len(body))
            self.assertIn(b" 200 ", out)


if __name__ == "__main__":
    unittest.main()
