"""Ollama's API (serve/ollama.py) against a real server on the mock engine.    python -m unittest serve.test_ollama"""
import base64
import http.client
import json
import unittest
from pathlib import Path

from serve import ollama as O
from serve.frontend import ChatTemplate, openai_to_messages
from serve.server import ByteTokenizer, MockEngine, Service, serve
from serve.test_completions import DeepSeekTokenizer

ROOT = Path(__file__).resolve().parents[1]
LEVELS = ["low", "medium", "high"]
PIXEL = base64.b64encode(b"\x89PNG\r\n\x1a\nnot a real picture").decode()
CALL = ("</think>\n\nI look.\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n"
        "</tool_call>")
TOOL = {"type": "function", "function": {"name": "get_weather", "description": "", "parameters": {
    "type": "object", "properties": {"city": {"type": "string"}}}}}


class Requests(unittest.TestCase):
    def chat(self, default=None, **req):
        return O.chat_request({"model": "m", "messages": [{"role": "user", "content": "hi"}], **req}, default, LEVELS)

    def test_options(self):
        out = self.chat(options={"temperature": 0.5, "top_k": 40.0, "top_p": 0.9, "min_p": 0.1, "seed": 7, "num_predict": 9,
                                 "repeat_penalty": 1.1, "repeat_last_n": 64, "stop": ["a", "b", "c", "d", "e"],
                                 "num_ctx": 2048, "num_gpu": 1})
        self.assertEqual({k: v for k, v in out.items() if k not in ("messages", "model", "stream")},
                         {"temperature": 0.5, "top_k": 40, "top_p": 0.9, "min_p": 0.1, "seed": 7, "max_tokens": 9,
                          "repeat_penalty": 1.1, "repeat_last_n": 64, "stop_sequences": ["a", "b", "c", "d", "e"]})
        with self.assertRaises(ValueError):
            self.chat(options=[1])

    def test_think(self):
        off = {"enable_thinking": False}
        kw = lambda default=None, **r: openai_to_messages(self.chat(default, **r))[2]
        self.assertEqual((kw(think=False), kw()), (off, {}))
        self.assertEqual(self.chat(think="low")["reasoning_effort"], "low")
        for value in (None, True, "turbo"):                  # the server's own default
            self.assertNotIn("reasoning_effort", self.chat(think=value))
        self.assertEqual(self.chat("none", think=True)["chat_template_kwargs"], {"enable_thinking": True})
        self.assertNotIn("chat_template_kwargs", self.chat("none"))

    def test_format(self):
        self.assertEqual(self.chat(format="json")["response_format"], {"type": "json_object"})
        self.assertEqual(self.chat(format={"type": "object"})["response_format"]["json_schema"]["schema"], {"type": "object"})
        self.assertNotIn("response_format", self.chat(format=""))
        with self.assertRaises(ValueError):
            self.chat(format="xml")

    def test_messages(self):
        out = self.chat(messages=[
            {"role": "User", "content": "look", "images": [PIXEL]},
            {"role": "assistant", "content": "", "thinking": "hm",
             "tool_calls": [{"id": "c1", "function": {"index": 0, "name": "f", "arguments": {"a": 1}}}]},
            {"role": "tool", "tool_name": "f", "tool_call_id": "c1", "content": "22"}])
        messages, _, _ = openai_to_messages(out)
        self.assertEqual(messages[0]["content"], [{"type": "text", "text": "look"},
                                                  {"type": "image", "source": "data:image/png;base64," + PIXEL}])
        self.assertEqual(messages[1]["reasoning_content"], "hm")
        self.assertEqual(messages[1]["tool_calls"], [{"function": {"name": "f", "arguments": {"a": 1}}}])
        self.assertEqual(messages[2], {"role": "tool", "content": "22"})

    def test_a_picture_is_never_a_path_or_an_address(self):
        for bad in ("C:/secret.png", "http://192.168.1.1/x.png", "file:///etc/passwd", "", 5, None):
            with self.assertRaises(ValueError, msg=repr(bad)):
                self.chat(messages=[{"role": "user", "content": "x", "images": [bad]}])
        self.assertEqual(O._picture("data:image/jpeg;base64," + PIXEL), O._picture(PIXEL))

    def test_load_or_unload(self):
        for keep in (0, "0", "0s", 0.0, "0m"):
            self.assertEqual(O.load_or_unload({"model": "m", "prompt": "", "keep_alive": keep}), "unload", repr(keep))
        for keep in (None, "5m", -1, 300, "10m"):
            self.assertEqual(O.load_or_unload({"model": "m", "messages": [], "keep_alive": keep}), "load", repr(keep))
        self.assertIsNone(O.load_or_unload({"prompt": "hi", "keep_alive": 0}))

    def test_a_call_the_output_ended_inside_is_left_out(self):
        pieces = {0: ["a", "f", ['{"x": 1}']], 1: ["b", "g", ['{"y": ']]}
        self.assertEqual([c["function"]["name"] for c in O._calls(pieces, False)], ["f"])


class ThroughTheServer(unittest.TestCase):
    def start(self, script="</think>\n\nThe answer.", tok=None, **attrs):
        tok = tok or ByteTokenizer()
        self.engine = MockEngine(tok, script, max_context=8192)
        self.svc = Service(self.engine, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"), "deepseek-v4.1-flash-1214")
        for k, v in attrs.items():
            setattr(self.svc, k, v)
        self.httpd = serve(self.svc, port=0)
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)

    def call(self, method, path, body=None, headers=None):
        c = http.client.HTTPConnection("127.0.0.1", self.httpd.server_address[1], timeout=30)
        try:
            c.request(method, path, None if body is None else json.dumps(body).encode(),
                      {"Content-Type": "application/json", **(headers or {})})
            r = c.getresponse()
            self.headers = r.headers
            return r.status, r.read()
        finally:
            c.close()

    def json(self, method, path, body=None, headers=None):
        code, raw = self.call(method, path, body, headers)
        return code, json.loads(raw)

    def lines(self, path, body):
        code, raw = self.call("POST", path, body)
        self.assertEqual((code, self.headers["Content-Type"]), (200, "application/x-ndjson"), raw[:300])
        return [json.loads(x) for x in raw.decode().splitlines()]

    def test_version_tags_ps(self):
        self.start()
        self.svc.set_aliases(["mine"])
        version = [int(x) for x in self.json("GET", "/api/version")[1]["version"].split(".")]
        self.assertGreaterEqual(version, [0, 6, 4])            # VS Code's Copilot Chat asks for it
        models = self.json("GET", "/api/tags")[1]["models"]
        self.assertEqual([m["name"] for m in models], ["deepseek-v4.1-flash-1214:latest", "mine:latest"])
        self.assertTrue({"model", "modified_at", "size", "digest", "details"} <= models[0].keys())
        running = self.json("GET", "/api/ps")[1]["models"]
        self.assertEqual([(m["name"], m["context_length"]) for m in running], [("deepseek-v4.1-flash-1214:latest", 8192)])

    def test_show(self):
        self.start()
        for name in ("deepseek-v4.1-flash-1214", "deepseek-v4.1-flash-1214:latest"):
            code, out = self.json("POST", "/api/show", {"model": name})
            self.assertEqual(code, 200)
        info = out["model_info"]
        self.assertEqual(info[info["general.architecture"] + ".context_length"], 8192)     # as Copilot Chat reads it
        self.assertEqual(out["capabilities"], ["completion", "tools", "thinking"])
        self.assertIn(out["thinking"]["default"], out["thinking"]["values"])
        self.assertEqual(self.json("POST", "/api/show", {"model": "llama3"}), (404, {"error": "model 'llama3' not found"}))
        self.assertEqual(self.json("POST", "/api/show", {})[0], 400)
        self.start(tok=DeepSeekTokenizer(), vision=object())
        self.assertEqual(self.json("POST", "/api/show", {"model": "deepseek-v4.1-flash-1214"})[1]["capabilities"],
                         ["completion", "tools", "thinking", "vision", "insert"])

    def test_chat_stream(self):
        self.start("Let me see.</think>\n\nThe answer.")
        out = self.lines("/api/chat", {"model": "x:latest", "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual("".join(o["message"].get("thinking", "") for o in out), "Let me see.")
        self.assertEqual("".join(o["message"]["content"] for o in out), "The answer.")
        self.assertEqual({o["done"] for o in out[:-1]}, {False})
        last = out[-1]
        self.assertEqual((last["done"], last["done_reason"], last["model"], last["prompt_eval_count"]),
                         (True, "stop", "x:latest", len(self.engine.last_prompt)))
        for k in ("total_duration", "load_duration", "prompt_eval_duration", "eval_count", "eval_duration"):
            self.assertIsInstance(last[k], int, k)
        self.assertGreater(last["eval_duration"], 0)

    def test_chat_whole(self):
        self.start("Let me see.</think>\n\nThe answer.")
        code, out = self.json("POST", "/api/chat", {"model": "x", "stream": False,
                                                    "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual((code, out["message"], out["done"]),
                         (200, {"role": "assistant", "content": "The answer.", "thinking": "Let me see."}, True))
        out = self.json("POST", "/api/chat", {"model": "x", "stream": False, "options": {"num_predict": 3},
                                              "messages": [{"role": "user", "content": "hi"}]})[1]
        self.assertEqual((out["done_reason"], out["eval_count"]), ("length", 3))

    def test_tools(self):
        self.start(CALL)
        body = {"model": "x", "messages": [{"role": "user", "content": "weather?"}], "tools": [TOOL]}
        out = self.lines("/api/chat", body)
        calls = [c for o in out for c in o["message"].get("tool_calls", [])]
        self.assertEqual([c["function"] for c in calls], [{"index": 0, "name": "get_weather", "arguments": {"city": "Paris"}}])
        self.assertEqual((out[-1]["done"], out[-1]["done_reason"]), (True, "stop"))
        whole = self.json("POST", "/api/chat", {**body, "stream": False})[1]["message"]
        self.assertEqual((whole["tool_calls"][0]["function"], whole["content"].strip()), (calls[0]["function"], "I look."))

    def test_generate(self):
        self.start("Hm.</think>\n\nThe answer.")
        out = self.lines("/api/generate", {"model": "x", "prompt": "hi", "system": "Be brief."})
        self.assertEqual(("".join(o["response"] for o in out), "".join(o.get("thinking", "") for o in out)),
                         ("The answer.", "Hm."))
        self.assertIn(b"Be brief.", bytes(t for t in self.engine.last_prompt if t < 256))
        out = self.json("POST", "/api/generate", {"model": "x", "prompt": "hi", "stream": False})[1]
        self.assertEqual((out["response"], out["thinking"], out["done"]), ("The answer.", "Hm.", True))

    def test_generate_raw_and_suffix(self):
        self.start("plain <think> text", tok=DeepSeekTokenizer())
        out = self.json("POST", "/api/generate", {"model": "x", "prompt": "ab", "raw": True, "stream": False})[1]
        self.assertEqual((out["response"], self.engine.last_prompt[1:]), ("plain <think> text", [97, 98]))
        self.json("POST", "/api/generate", {"model": "x", "prompt": "a", "suffix": "b", "stream": False})
        self.assertEqual(self.engine.last_prompt[2::2], [97, 98])        # begin-of-text, begin, a, hole, b, end
        self.start()                                                      # a model without the markers
        code, out = self.json("POST", "/api/generate", {"model": "x", "prompt": "a", "suffix": "b"})
        self.assertEqual((code, type(out["error"])), (400, str))

    def test_load_and_unload(self):
        self.start()
        calls = []
        self.svc.load, self.svc.unload = lambda: calls.append("load"), lambda: calls.append("unload") or "unloaded"
        out = self.json("POST", "/api/chat", {"model": "x", "messages": []})[1]
        self.assertEqual((out["done_reason"], out["message"]["content"], out["done"]), ("load", "", True))
        out = self.json("POST", "/api/generate", {"model": "x", "prompt": "", "keep_alive": 0})[1]
        self.assertEqual((out["done_reason"], out["response"], calls), ("unload", "", ["load", "unload"]))
        self.svc.unload = lambda: "busy"
        self.assertEqual(self.json("POST", "/api/generate", {"model": "x", "keep_alive": 0})[0], 409)

    def test_errors_are_strings(self):
        self.start()
        for body in ({"messages": [{"role": "user", "content": "a" * 20000}]}, {"messages": "x"},
                     {"messages": [{"role": "user", "content": "hi"}], "options": {"temperature": "hot"}},
                     {"messages": [{"role": "user", "content": "hi", "images": [PIXEL]}]}):     # (no image encoder)
            code, out = self.json("POST", "/api/chat", {"model": "x", **body})
            self.assertEqual((code, type(out["error"])), (400, str), out)

    def test_an_error_after_the_start_ends_the_stream(self):
        self.start()

        def broken(*a, **k):
            yield from self.engine.script[:14]
            raise ValueError("engine error")
        self.engine.generate = broken
        out = self.lines("/api/chat", {"model": "x", "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(out[-1], {"error": "engine error"})

    def test_key_host_and_origin(self):
        self.start()
        chat = {"model": "x", "messages": [{"role": "user", "content": "hi"}], "stream": False}
        every = [("GET", p, None) for p in O.GET_PATHS] + [("POST", "/api/show", {"model": "deepseek-v4.1-flash-1214"}),
                                                           ("POST", "/api/chat", chat), ("POST", "/api/generate", {"prompt": "a"})]
        for method, path, body in every:
            self.assertEqual(self.json(method, path, body, {"Origin": "https://evil.example"})[0], 403, path)
            code, out = self.json(method, path, body, {"Host": "evil.example"})
            self.assertEqual((code, type(out["error"])), (403, str), path)
            self.assertIsNone(self.headers["Access-Control-Allow-Origin"])
        self.svc.cors_origins = ["https://app.example"]
        self.assertEqual(self.json("GET", "/api/tags", None, {"Origin": "https://app.example"})[0], 200)
        self.assertEqual(self.headers["Access-Control-Allow-Origin"], "https://app.example")
        self.svc.api_key = "k"
        for method, path, body in every:
            self.assertEqual(self.json(method, path, body), (401, {"error": "missing or wrong API key"}), path)
            self.assertEqual(self.call(method, path, body, {"Authorization": "Bearer k"})[0], 200, path)

    def test_keep_alive_is_an_object_without_text(self):
        chunk = lambda delta, finish=None: {"choices": [{"delta": delta, "finish_reason": finish}], "usage": {
            "prompt_tokens": 1, "completion_tokens": 1, "prompt_tokens_details": {"cached_tokens": 0}}}
        out = list(O.answers("/api/chat", "x", [None, chunk({"content": "a"}), chunk({}, "stop")], 0.0, 10))
        self.assertEqual([(o["message"]["content"], o["done"]) for o in out], [("", False), ("a", False), ("", True)])

    def test_monitor_record(self):
        self.start(api_monitor=True)
        self.lines("/api/chat", {"model": "x", "messages": [{"role": "user", "content": "hi"}]})
        r = self.svc.request_records(self.svc.request_records()[0]["id"])
        self.assertEqual((r["path"], r["stream"], r["output"], r["state"]), ("/api/chat", True, "The answer.", "completed"))


if __name__ == "__main__":
    unittest.main()
