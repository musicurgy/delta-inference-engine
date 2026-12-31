"""1.0: "inference_key" - a key that may ask the models and nothing else; an allow list, so that a route added later is
closed to it until someone opens it.

    python -m unittest serve.test_inference_key -v
"""
import http.client
import inspect
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from serve import ollama
from serve import server as S
from serve.frontend import ChatTemplate

ROOT = Path(__file__).resolve().parents[1]
MSGS = [{"role": "user", "content": "hi"}]
ASK = {"/v1/chat/completions": {"messages": MSGS}, "/v1/completions": {"prompt": "hi"},
       "/v1/messages": {"messages": MSGS, "max_tokens": 20}, "/v1/messages/count_tokens": {"messages": MSGS},
       "/v1/responses": {"input": "hi"}, "/v1/responses/input_tokens": {"input": "hi"},
       "/api/chat": {"messages": MSGS, "stream": False}, "/api/generate": {"prompt": "hi", "stream": False},
       "/api/show": {"model": "m"}}
READ = ("/v1/models", "/models", "/api/version", "/api/tags", "/api/ps", "/v1/codex/models.json")
NO_KEY = ("", "/", "/health", "/api/health", "/api-monitor", "/web/index.css", "/fonts/x.woff2", "/v1/images/files/x")


class InferenceKey(unittest.TestCase):
    def setUp(self):
        tok = S.ByteTokenizer()
        self.svc = S.Service(S.MockEngine(tok, "ok"), tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.svc.model, self.svc.api_monitor = "m", True
        self.svc.api_key, self.svc.inference_key = "full", S.inference_key_of("ask, schlüssel", "full")
        self.httpd = S.serve(self.svc, port=0)
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)

    def call(self, method, path, body=None, key="ask", **head):
        c = http.client.HTTPConnection("127.0.0.1", self.httpd.server_address[1], timeout=30)
        try:
            data = None if body is None else json.dumps(body).encode()
            c.request(method, path, data, {"Content-Type": "application/json", **(
                {"Authorization": b"Bearer " + key.encode()} if key else {}), **head})
            r = c.getresponse()
            text = r.read().decode("utf-8", "replace")
            return r.status, text
        finally:
            c.close()

    def test_it_asks_the_models_on_every_api(self):
        for path, body in ASK.items():
            for key in ("ask", "schlüssel", "full"):
                self.assertEqual(self.call("POST", path, body, key)[0], 200, (path, key))
            self.assertEqual(self.call("POST", path, body, None)[0], 401, path)
            self.assertEqual(self.call("POST", path, body, "wrong")[0], 401, path)
        for path in (*READ, "/v1/models/m", "/models/m"):
            self.assertEqual(self.call("GET", path)[0], 200, path)
        self.assertEqual(self.call("POST", "/v1/messages?beta=true", ASK["/v1/messages"])[0], 200)
        self.assertEqual(self.call("POST", "/v1/messages", ASK["/v1/messages"], None, **{"x-api-key": "ask"})[0], 200)

    def test_its_own_stored_responses(self):
        rid = json.loads(self.call("POST", "/v1/responses", {"input": "hi", "store": True})[1])["id"]
        self.assertEqual(self.call("GET", f"/v1/responses/{rid}", key="schlüssel")[0], 404)       # another key's
        self.assertEqual(self.call("GET", f"/v1/responses/{rid}")[0], 200)
        self.assertEqual(self.call("GET", f"/v1/responses/{rid}/input_items")[0], 200)
        self.assertEqual(self.call("DELETE", f"/v1/responses/{rid}")[0], 200)

    def routes(self, *handlers):
        """every path the handlers' code names"""
        code = "".join(inspect.getsource(getattr(self.httpd.RequestHandlerClass, h)) for h in handlers)
        return sorted(set(re.findall(r'"(/[A-Za-z0-9_./-]*)"', code)) | {p for p in ollama.PATHS})

    def test_every_other_route_is_a_403(self):
        allowed = {"GET": set(READ), "POST": set(ASK), "DELETE": set()}
        seen = 0
        with mock.patch.multiple(self.svc, unload=mock.DEFAULT, load=mock.DEFAULT) as m, \
                mock.patch.object(S, "SETUP", mock.Mock()):
            for method, handler in (("GET", "do_GET"), ("POST", "_post"), ("DELETE", "do_DELETE")):
                for path in self.routes("do_GET", "_post", "do_DELETE"):
                    for p in {path, path + "x", path.rstrip("/") + "/x"}:
                        if p in allowed[method] or p.rstrip("/") in allowed[method]:
                            continue
                        if re.fullmatch(r"(/v1)?/models/.+|/v1/responses/[^/]+", p) and method != "POST":
                            continue                                    # a model's entry, the key's own stored response
                        code, text = self.call(method, p, {} if method == "POST" else None)
                        if method == "GET" and code in (200, 404):      # needs no key at all: the same without one
                            self.assertEqual(self.call(method, p, key=None), (code, text) if "uptime" not in text else mock.ANY, p)
                            continue
                        seen += 1
                        self.assertEqual(code, 403, (method, p, text))
                        self.assertIn("full API key", text)
            for path in ("/settings", "/config", "/setup", "/metrics", "/metrics/prometheus", "/metrics?requests=all", "/status",
                         "/slots", "/props", "/mcp", "/api/requests", "/v1/status"):
                self.assertEqual(self.call("GET", path)[0], 403, path)
            for path in ("/settings", "/config", "/setup", "/load", "/unload", "/v1/load", "/v1/unload", "/v1/vram", "/mcp",
                         "/slots/0?action=save", "/v1/extract", "/v1/decide", "/v1/images/generations", "/v1/embeddings",
                         "/v1/rerank", "/v1/audio/speech", "/v1/tools/tts", "/a/route/added/later", "/v1/new",
                         "/v1/responses/a/b/cancel", "//unload", "/unload/", "/UNLOAD", "/v1/chat/completions/../../unload"):
                self.assertEqual(self.call("POST", path, {})[0], 403, path)
            m["unload"].assert_not_called()
            m["load"].assert_not_called()
        self.assertGreater(seen, 60)

    def test_a_get_route_added_later_is_closed(self):
        handler = self.httpd.RequestHandlerClass
        old = handler.do_GET

        def do_GET(h):
            if h.path == "/v1/later":
                return h._json(200, {}) if h._authorized() else None
            return old(h)
        with mock.patch.object(handler, "do_GET", do_GET):
            self.assertEqual([self.call("GET", "/v1/later", key=k)[0] for k in ("ask", "full", None)], [403, 200, 401])

    def test_what_a_request_may_not_ask_for(self):
        with mock.patch.object(self.svc, "unload", return_value="unloaded") as unload:
            for path in ("/api/chat", "/api/generate"):
                self.assertEqual(self.call("POST", path, {"model": "m", "keep_alive": 0})[0], 403, path)
            unload.assert_not_called()
            self.assertEqual(self.call("POST", "/api/chat", {"model": "m", "keep_alive": 0}, "full")[0], 200)
        self.assertEqual(self.call("POST", "/v1/chat/completions", {"messages": MSGS, "strata_mcp": True})[0], 403)
        for src in ("C:/Users/x/a.png", "file:///etc/passwd", "\\\\host\\a.png"):
            part = {"type": "image_url", "image_url": {"url": src}}
            for body in ({"messages": [{"role": "user", "content": [part]}]},
                         {"messages": [*MSGS, {"role": "assistant", "content": "", "tool_calls": [
                             {"id": "c", "type": "function", "function": {"name": "f", "arguments": "{}"}}]},
                                       {"role": "tool", "tool_call_id": "c", "content": [part]}]}):
                code, text = self.call("POST", "/v1/chat/completions", body)
                self.assertEqual((code, "file path is not read" in text), (400, True), (src, text))
                self.assertNotIn("file path is not read", self.call("POST", "/v1/chat/completions", body, "full")[1])

    def test_a_background_response_keeps_the_limit(self):
        body = {"input": [{"role": "user", "content": [{"type": "input_image", "image_url": "file:///a.png"}]}],
                "background": True, "store": True}
        rid = json.loads(self.call("POST", "/v1/responses", body)[1])["id"]
        for _ in range(200):
            text = self.call("GET", f"/v1/responses/{rid}")[1]
            if json.loads(text)["status"] not in ("queued", "in_progress"):
                break
        self.assertIn("file path is not read", text)

    def test_another_keys_thinking_is_not_put_back(self):
        tok, engine = self.svc.tok, self.svc.engine
        engine.scripts = [tok.encode("<think>\nprivate plan</think>\n\nok", parse_special=True) + tok.encode(S.IM_END, parse_special=True)]
        engine.script = engine.scripts[0]
        answer = json.loads(self.call("POST", "/v1/chat/completions", {"messages": MSGS})[1])["choices"][0]["message"]
        self.assertIn("private plan", answer["reasoning_content"])
        body = {"messages": [*MSGS, {"role": "assistant", "content": answer["content"]}, {"role": "user", "content": "more"}]}
        for key, back in (("schlüssel", 0), ("full", 0), ("ask", 1)):
            with mock.patch.object(self.svc, "encode_prompt", wraps=self.svc.encode_prompt) as render:
                self.call("POST", "/v1/chat/completions", body, key)
            self.assertEqual(render.call_args[0][0][1].get("reasoning_content") is not None, bool(back), key)

    def test_live_engine_settings_are_dropped(self):
        got = []
        run = self.svc.engine.generate
        with mock.patch.object(S, "LIVE_KNOBS", True), mock.patch.object(
                self.svc.engine, "generate", lambda i, n, s, c, embeddings=None: (got.append(s.get("strata_tune")), run(i, n, s, c))[1]):
            for key in ("ask", "full"):
                self.call("POST", "/v1/chat/completions", {"messages": MSGS, "strata_tune": {"d3_pf": 2, "route_bias": 0.2}}, key)
        self.assertEqual(got, [{"route_bias": 0.2}, {"d3_pf": 2, "route_bias": 0.2}])

    def test_the_answers_shape_on_each_api(self):
        self.assertEqual(json.loads(self.call("POST", "/api/chat", {"keep_alive": 0})[1]).keys(), {"error"})
        e = json.loads(self.call("GET", "/metrics")[1])["error"]
        self.assertEqual(e["type"], "permission_error")
        self.assertIn("GET /metrics needs the server's full API key", e["message"])

    def test_without_one_nothing_changes(self):
        self.svc.inference_key = ""
        self.assertEqual(self.call("GET", "/v1/models")[0], 401)
        self.assertEqual(self.call("GET", "/metrics", key="full")[0], 200)

    def test_the_setting(self):
        self.assertEqual(S.inference_key_of("", "full"), [])
        self.assertEqual(S.inference_key_of(None, ""), [])
        self.assertEqual(S.inference_key_of([" a ", "b"], "full"), ["a", "b"])
        for value, full in (("a", ""), ("a", None), ("full", "full"), ("a,full", "full"), ("b", ["a", "b"]), ("ü", "ü"), (" ,", "full")):
            with self.assertRaises(ValueError, msg=(value, full)):
                S.inference_key_of(value, full)

    def test_a_key_that_limits_nothing_stops_the_start(self):
        with tempfile.TemporaryDirectory() as d:
            env = {k: v for k, v in os.environ.items() if k not in ("STRATA_API_KEY", "STRATA_INFERENCE_KEY")}
            for extra in ({}, {"STRATA_API_KEY": "same"}):
                r = subprocess.run([sys.executable, "-m", "serve.server", "--engine", "mock", "--port", "0", "--tokenizer", d],
                                   cwd=ROOT, env={**env, **extra, "STRATA_INFERENCE_KEY": "same"}, capture_output=True, text=True,
                                   timeout=60)
                self.assertEqual(r.returncode, 2, r.stderr)
                self.assertIn("inference_key", r.stderr)


if __name__ == "__main__":
    unittest.main()
