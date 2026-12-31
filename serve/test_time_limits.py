"""1.0: a helper server (MCP, embeddings, voice) that stops reading, or answers a byte now and then, ends at a total time
limit: a socket's or a pipe's own limit is for one read, or there is none.

    python -m unittest serve.test_time_limits -v
"""
import socket
import sys
import threading
import time
import unittest
import urllib.request
from unittest import mock

from serve import embeddings, mcp, netguard, voice


class Trickle:
    """An HTTP server that sends `head`, then `drip` ten times a second for ever.  `whole`: one complete answer instead."""

    def __init__(self, head=b"HTTP/1.0 200 OK\r\nContent-Type: application/json\r\n\r\n", drip=b" ", whole=None):
        self.head, self.drip, self.whole = head, drip, whole
        self.sock = socket.create_server(("127.0.0.1", 0))
        self.port, self.over, self.left = self.sock.getsockname()[1], threading.Event(), threading.Event()
        threading.Thread(target=self.run, daemon=True).start()

    def run(self):
        while not self.over.is_set():
            try:
                c, _ = self.sock.accept()
            except OSError:
                return
            threading.Thread(target=self.answer, args=(c,), daemon=True).start()

    def answer(self, c):
        with c:
            try:
                c.recv(65536)
                c.sendall(self.whole or self.head)
                while self.whole is None and not self.over.wait(0.1):
                    c.sendall(self.drip)
            except OSError:
                self.left.set()

    def close(self):
        self.over.set()
        self.sock.close()


class TimeLimits(unittest.TestCase):
    def server(self, **kw):
        s = Trickle(**kw)
        self.addCleanup(s.close)
        return s

    def under(self, seconds, f, *a, **kw):
        t = time.monotonic()
        try:
            return f(*a, **kw)
        finally:
            self.assertLess(time.monotonic() - t, seconds)

    def test_an_answer_that_never_ends(self):
        for head in (Trickle().head, b"HTTP/1.0 500 Oops\r\n\r\n", b"HTTP/1.0 200 OK\r\nX-A: ", b"HTTP/1.0 200 OK\r\nContent-Length: 99999\r\n\r\n"):
            s = self.server(head=head)
            with self.assertRaises(TimeoutError, msg=head):
                self.under(4, netguard.whole_answer, urllib.request.Request(f"http://127.0.0.1:{s.port}/"), 0.6)

    def test_whole_answers_are_as_before(self):
        for code, body in ((200, b"[1]"), (404, b"no")):
            s = self.server(whole=b"HTTP/1.0 %d X\r\nContent-Type: a/b\r\n\r\n%s" % (code, body))
            got = netguard.whole_answer(urllib.request.Request(f"http://127.0.0.1:{s.port}/"), 5)
            self.assertEqual((got[0], got[1], got[2]["Content-Type"]), (code, body, "a/b"))

    def test_embeddings(self):
        side = embeddings.Sidecar("embeddings", {"cmd": "x", "gpu": "cpu", "port": self.server().port})
        with mock.patch.object(side, "ensure"), mock.patch.object(embeddings, "FORWARD_TIMEOUT_S", 0.6):
            status, out = self.under(4, side.post, "/v1/embeddings", {})
        self.assertEqual(status, 504)
        self.assertIn("embeddings server", out["error"]["message"])
        with socket.create_server(("127.0.0.1", 0)) as closed:
            side.port = closed.getsockname()[1]
        with mock.patch.object(side, "ensure"):
            self.assertEqual(side.post("/v1/embeddings", {})[0], 502)

    def test_voice(self):
        v = voice.VoiceServer("tts", {"cmd": "x", "port": self.server().port})
        status, out, ctype = self.under(4, v.forward, "/v1/audio/speech", b"{}", "application/json", timeout=0.6)
        self.assertEqual((status, ctype), (504, "application/json"))
        self.assertIn(b"tts server", out)

    def test_mcp_over_http(self):
        for head, drip in ((Trickle().head, b" "), (b"HTTP/1.0 200 OK\r\nContent-Type: text/event-stream\r\n\r\n", b": x\n\n")):
            s = self.server(head=head, drip=drip)
            t = mcp.HttpTransport("t", {"url": f"http://127.0.0.1:{s.port}/mcp"})
            with mock.patch.object(mcp, "POST_GRACE_S", 0.2):
                with self.assertRaises(mcp.McpTimeout):
                    self.under(3, t.request, "tools/call", {}, 0.5)
                self.assertTrue(s.left.wait(4))                 # ... and its connection does not stay behind
            self.under(3, t.notify, "notifications/initialized")    # (its answer is not read)
            slow = self.server(head=b"HTTP/1.0 200 OK\r\nX-A: ", drip=b"a")
            t.url, t.session = f"http://127.0.0.1:{slow.port}/mcp", "s"
            with mock.patch.object(mcp, "NOTIFY_S", 0.5), self.assertRaises(mcp.McpError):
                self.under(3, t.notify, "notifications/initialized")
            with mock.patch.object(mcp, "CLOSE_S", 0.5):
                self.under(3, t.close)

    def test_mcp_that_stops_reading(self):
        t = mcp.StdioTransport("t", {"command": sys.executable, "args": ["-c", "import time; time.sleep(60)"]})
        t.start()
        self.addCleanup(t.close)
        big = {"text": "x" * 4_000_000}                         # more than a pipe holds
        stop = threading.Event()
        threading.Timer(0.5, stop.set).start()
        with self.assertRaises(mcp.McpCancelled):
            self.under(3, t.request, "tools/call", big, 30, stop)
        with mock.patch.object(mcp, "NOTIFY_S", 0.3):           # a stop or a pong it does not read yet: no reason to end it
            for msg in ({"jsonrpc": "2.0", "method": "notifications/cancelled"}, {"jsonrpc": "2.0", "id": 1, "result": {}}):
                with self.assertRaises(mcp.McpTimeout):
                    self.under(3, t._send, msg, 0.3)
        time.sleep(0.5)
        self.assertTrue(t.alive())
        with self.assertRaises(mcp.McpTimeout):
            self.under(6, t.request, "tools/call", {}, 1)
        end = time.monotonic() + 5
        while t.alive() and time.monotonic() < end:             # it is stuck: ended, so that the next call starts it again
            time.sleep(0.05)
        self.assertFalse(t.alive())

    def test_mcp_that_lists_for_ever(self):
        def request(method, params, timeout, cancel=None):
            time.sleep(0.1)
            asked.append(timeout)
            return {"tools": [], "nextCursor": "again"} if method == "tools/list" else {}
        asked = []
        t = mock.Mock(request=request)
        s = mcp.McpServer("t", {"url": "http://x"}, {**mcp.DEFAULTS, "start_timeout_s": 0.8})
        with mock.patch.object(mcp, "HttpTransport", return_value=t):
            self.assertFalse(self.under(4, s.start))
        self.assertIn("tools/list", s.error)
        self.assertLess(len(asked), 15)


if __name__ == "__main__":
    unittest.main()
