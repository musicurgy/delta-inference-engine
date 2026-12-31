"""The opt-in second attempt for JSON output that fails its check ("structured_output_retry": true): the model reads its
answer and the error and answers once more; the usage counts both attempts.

    python -m unittest serve.test_structured_retry -v
"""
import json
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, MockEngine, Service, serve

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = {"type": "object", "properties": {"age": {"type": "integer"}}, "required": ["age"]}
BAD, GOOD = "First try.</think>\n\n[1, 2]", "Second try.</think>\n\n{\"age\": 7}"
ASK = [{"role": "user", "content": "How old?"}]
FORMAT = {"type": "json_schema", "json_schema": {"name": "a", "schema": SCHEMA}}
APIS = {
    "chat": ("/v1/chat/completions", {"messages": ASK, "response_format": FORMAT}),
    "messages": ("/v1/messages", {"messages": ASK, "max_tokens": 4000, "thinking": {"type": "enabled", "budget_tokens": 1024},
                                  "output_config": {"format": {"type": "json_schema", "schema": SCHEMA}}}),
    "responses": ("/v1/responses", {"input": ASK, "text": {"format": {"type": "json_schema", "name": "a", "schema": SCHEMA}}}),
    "ollama": ("/api/chat", {"messages": ASK, "format": SCHEMA}),
}


def usage(api, text):
    """(prompt tokens, output tokens) of an answer, streamed or not."""
    docs = [json.loads(x.removeprefix("data: ")) for x in text.splitlines() if x.removeprefix("data: ").startswith("{")]
    if api == "ollama":
        return docs[-1]["prompt_eval_count"], docs[-1]["eval_count"]
    found = [d.get("usage") or (d.get("response") or {}).get("usage") for d in docs]
    u = [x for x in found if x and (x.get("completion_tokens") or x.get("output_tokens"))][-1]
    if api == "chat":
        return u["prompt_tokens"], u["completion_tokens"]
    return u["input_tokens"] + u.get("cache_read_input_tokens", 0), u["output_tokens"]


class Retry(unittest.TestCase):
    def start(self, scripts, on=True):
        tok = ByteTokenizer()
        self.engine = MockEngine(tok, scripts, max_context=16384)
        self.svc = Service(self.engine, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.assertFalse(self.svc.structured_retry)                 # off by default
        self.svc.structured_retry = on
        self.prompts, self.lengths = [], []
        generate = self.engine.generate

        def seen(ids, *a, **k):
            self.prompts.append(tok.decode(ids))
            self.lengths.append(len(ids))
            return generate(ids, *a, **k)
        self.engine.generate = seen
        httpd = serve(self.svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        self.base = f"http://127.0.0.1:{httpd.server_address[1]}"

    def post(self, api, stream, **more):
        path, body = APIS[api]
        body = {**body, "stream": stream, **({"stream_options": {"include_usage": True}} if api == "chat" else {}), **more}
        r = urllib.request.Request(self.base + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(r, timeout=30) as f:
                return f.status, f.read().decode()
        except urllib.error.HTTPError as e:
            return e.code, e.read().decode()

    def test_the_second_attempt_is_sent(self):
        for api in APIS:
            for stream in (False, True):
                with self.subTest(api=api, stream=stream):
                    self.start([BAD, GOOD])
                    status, text = self.post(api, stream)
                    self.assertEqual(status, 200)
                    self.assertIn("age", text)
                    self.assertNotIn("[1, 2]", text)
                    self.assertNotIn("structured_output_failed", text)
                    self.assertEqual(len(self.prompts), 2)
                    self.assertTrue(self.prompts[1].count("[1, 2]") == 1 and "not a JSON object" in self.prompts[1]
                                    or "is not of type" in self.prompts[1], self.prompts[1][-600:])
                    # both prompts and both answers (with their end tokens)
                    self.assertEqual(usage(api, text), (sum(self.lengths), sum(len(x) for x in self.engine.scripts)))

    def test_only_one_more_attempt(self):
        for api in APIS:
            self.start([BAD, BAD, GOOD])
            status, text = self.post(api, False)
            self.assertEqual((api, status, len(self.prompts)), (api, 502, 2))
            self.assertIn("JSON", text)

    def test_off(self):
        for api in APIS:
            self.start([BAD, GOOD], on=False)
            self.assertEqual((api, self.post(api, False)[0], len(self.prompts)), (api, 502, 1))

    def test_no_second_attempt(self):
        """Not for a good answer, one cut off by max_tokens, one that calls a tool, or when max_tokens is used up."""
        self.start([GOOD, BAD])
        self.assertEqual((self.post("chat", False)[0], len(self.prompts)), (200, 1))
        self.start([BAD, GOOD])
        self.assertEqual((self.post("chat", False, max_tokens=12)[0], len(self.prompts)), (502, 1))
        self.start([BAD, GOOD])
        whole = len(self.engine.scripts[0])
        self.assertEqual((self.post("chat", False, max_tokens=whole)[0], len(self.prompts)), (502, 1))
        self.start(["x</think>\n\n<tool_call>\n<function=f>\n<parameter=a>\n1\n</parameter>\n</function>\n</tool_call>", GOOD])
        tools = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {"a": {}}}}}]
        status, text = self.post("chat", False, tools=tools)
        self.assertEqual((status, len(self.prompts)), (200, 1))
        self.assertIn("tool_calls", text)

    def test_max_tokens_covers_both(self):
        self.start([BAD, GOOD])
        first = len(self.engine.scripts[0])
        status, _ = self.post("chat", False, max_tokens=first + 5)     # 5 tokens are left for the second: cut off
        self.assertEqual((status, len(self.prompts)), (502, 2))

    def test_no_json_asked_for(self):
        self.start([BAD, GOOD])
        status, text = self.post("chat", False, response_format={"type": "text"})
        self.assertEqual((status, len(self.prompts)), (200, 1))

    def test_keep_alives_while_the_first_answer_is_held(self):
        from serve.frontend import Event
        from serve.server import format_retried
        from serve.structured import prepare_format
        _, validator = prepare_format(FORMAT, ASK)
        import time

        def run():
            for _ in range(4):
                time.sleep(0.4)
                yield "event", Event("content", "x")
            yield "done", {"finish": "cancel", "completion_tokens": 4}
        items = list(format_retried(run(), lambda *a: self.fail("again"), validator, threading.Event(), 5))
        self.assertIn(("ping", "paused"), items)
        self.assertEqual([k for k, _ in items if k != "ping"], ["event"] * 4 + ["done"])


if __name__ == "__main__":
    unittest.main()
