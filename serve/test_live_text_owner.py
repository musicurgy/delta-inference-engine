"""GET /status, /slots?verbose=1 and /metrics show the text of the running answer only to the API key that owns the
request; without a key set (this PC only) they show it as before.

    python -m unittest serve.test_live_text_owner -v
"""
import json
import threading
import time
import unittest
import urllib.request
from pathlib import Path

from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, MockEngine, Service, serve

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = "<think>\nsecret plan " * 3 + "</think>\n\nsecret answer " + "x" * 400
BODY = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 1000}


class LiveText(unittest.TestCase):
    def start(self, keys):
        tok = ByteTokenizer()
        self.svc = Service(MockEngine(tok, SCRIPT, delay_s=0.01), tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.svc.api_key = keys
        httpd = serve(self.svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        self.base = f"http://127.0.0.1:{httpd.server_address[1]}"

    def call(self, path, key=None, body=None):
        head = {"Content-Type": "application/json", **({"Authorization": "Bearer " + key} if key else {})}
        r = urllib.request.Request(self.base + path, None if body is None else json.dumps(body).encode(), head)
        with urllib.request.urlopen(r, timeout=60) as f:
            return f.read().decode()

    def while_running(self, ask_key, path="/v1/chat/completions", body=BODY):
        t = threading.Thread(target=self.call, args=(path, ask_key, body), daemon=True)
        t.start()
        self.addCleanup(t.join, 60)
        until = time.monotonic() + 30
        while "secret answer" not in (self.svc.status.get("output_tail") or "") and time.monotonic() < until:
            time.sleep(0.01)
        self.assertTrue(self.svc.status["busy"])

    def views(self, key):
        return {p: self.call(p, key) for p in ("/status", "/slots?verbose=1", "/metrics")}

    def test_only_the_key_that_asked_sees_the_text(self):
        self.start(["key-a", "key-b"])
        self.while_running("key-a")
        other, own = self.views("key-b"), self.views("key-a")
        for path in own:
            self.assertIn("secret answer", own[path], path)
            self.assertNotIn("secret", other[path], path)
            self.assertNotIn("_owner", own[path] + other[path])
        st = json.loads(other["/status"])
        self.assertTrue(st["busy"] and st["generated"] > 0)         # that it is at work, and how far, stays visible
        self.assertEqual(json.loads(other["/metrics"])["live"]["state"], "generating")

    def test_a_finished_answer_is_not_shown_to_another_key(self):
        self.start(["key-a", "key-b"])
        self.svc.engine.delay = 0
        self.call("/v1/chat/completions", "key-a", BODY)
        for path, text in self.views("key-b").items():
            self.assertNotIn("secret", text, path)

    def test_a_background_response_belongs_to_its_key(self):
        self.start(["key-a", "key-b"])
        self.while_running("key-a", "/v1/responses", {"input": "hi", "background": True, "store": True})
        for path in ("/status", "/metrics"):
            self.assertIn("secret answer", self.views("key-a")[path])
            self.assertNotIn("secret", self.views("key-b")[path])

    def test_without_a_key_nothing_changes(self):
        self.start("")
        self.while_running(None)
        for path, text in self.views(None).items():
            self.assertIn("secret answer", text, path)
            self.assertNotIn("_owner", text)

    def test_the_tool_being_called_is_not_named(self):
        from serve.server import status_for
        st = {"busy": True, "phase": "writing a tool call: read_diary", "tool": "read_diary", "_owner": "a"}
        self.assertEqual(status_for(st, "b"), {"busy": True, "phase": "writing a tool call"})
        self.assertEqual(status_for(st, "a"), {k: v for k, v in st.items() if k != "_owner"})


if __name__ == "__main__":
    unittest.main()
