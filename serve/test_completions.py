"""POST /v1/completions (serve/completions.py) against a real server on the mock engine.
    python -m unittest serve.test_completions"""
import http.client
import json
import unittest
from pathlib import Path

from serve import completions as C
from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, MockEngine, Service, serve

ROOT = Path(__file__).resolve().parents[1]


class DeepSeekTokenizer(ByteTokenizer):
    """The byte tokenizer with DeepSeek's begin-of-text and fill-in-the-middle markers."""
    SPECIALS = [*ByteTokenizer.SPECIALS, C.DEEPSEEK_BOS, C.FIM_BEGIN, C.FIM_HOLE, C.FIM_END]
    ALWAYS = (C.FIM_BEGIN, C.FIM_HOLE, C.FIM_END)        # type 4 in the real vocabulary


class Prompt(unittest.TestCase):
    def test_strings_and_tokens(self):
        tok = ByteTokenizer()
        self.assertEqual(C.prompt_ids({"prompt": "hi"}, tok), [104, 105])
        self.assertEqual(C.prompt_ids({"prompt": ["hi"]}, tok), [104, 105])
        self.assertEqual(C.prompt_ids({"prompt": [104, 105]}, tok), [104, 105])
        self.assertEqual(C.prompt_ids({"prompt": [[104, 105]]}, tok), [104, 105])
        self.assertEqual(C.prompt_ids({"prompt": "a<|im_end|>"}, tok), [97, 257])     # a control token's text is the token
        for bad in (None, 5, {"a": 1}, ["a", "b"], [[1], [2]], [1, "a"], [True], [-1], [1.5]):
            with self.assertRaises(ValueError, msg=repr(bad)):
                C.prompt_ids({"prompt": bad}, tok)

    def test_begin_of_text(self):
        tok = DeepSeekTokenizer()
        bos = C.one_token(tok, C.DEEPSEEK_BOS)
        self.assertEqual(C.prompt_ids({"prompt": "hi"}, tok), [bos, 104, 105])
        self.assertEqual(C.prompt_ids({"prompt": C.DEEPSEEK_BOS + "hi"}, tok), [bos, 104, 105])   # not twice
        self.assertEqual(C.prompt_ids({"prompt": [104]}, tok), [104])                             # token ids: as they are

    def test_suffix(self):
        tok = DeepSeekTokenizer()
        bos, (begin, hole, end) = C.one_token(tok, C.DEEPSEEK_BOS), C.fim_tokens(tok)
        self.assertEqual(C.prompt_ids({"prompt": "a", "suffix": "b"}, tok), [bos, begin, 97, hole, 98, end])
        self.assertEqual(C.prompt_ids({"prompt": "", "suffix": "b"}, tok), [bos, begin, hole, 98, end])
        self.assertEqual(C.prompt_ids({"prompt": "a", "suffix": ""}, tok), [bos, 97])
        ids = C.prompt_ids({"prompt": "x" + C.FIM_HOLE, "suffix": C.FIM_END}, tok)     # markers in the code are text
        self.assertEqual([ids.count(t) for t in (begin, hole, end)], [1, 1, 1])
        with self.assertRaisesRegex(ValueError, "fill-in-the-middle"):
            C.prompt_ids({"prompt": "a", "suffix": "b"}, ByteTokenizer())
        with self.assertRaises(ValueError):
            C.prompt_ids({"prompt": [97], "suffix": "b"}, tok)


class ThroughTheServer(unittest.TestCase):
    def start(self, script, **attrs):
        tok = ByteTokenizer()
        self.engine = MockEngine(tok, script, max_context=4096)
        self.svc = Service(self.engine, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        for k, v in attrs.items():
            setattr(self.svc, k, v)
        self.httpd = serve(self.svc, port=0)
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)

    def post(self, body, headers=None):
        c = http.client.HTTPConnection("127.0.0.1", self.httpd.server_address[1], timeout=30)
        try:
            c.request("POST", "/v1/completions", json.dumps(body).encode(),
                      {"Content-Type": "application/json", **(headers or {})})
            r = c.getresponse()
            return r.status, r.read()
        finally:
            c.close()

    def events(self, raw):
        return [json.loads(x[6:]) for x in raw.decode().split("\n\n") if x.startswith("data: {")]

    def test_the_prompt_has_no_template_and_the_text_is_untouched(self):
        text = "\n <think>a</think>\n<tool_call>\n<function=f>\n</function>\n</tool_call> b "
        self.start(text)
        code, raw = self.post({"prompt": "Once", "max_tokens": 500})
        out = json.loads(raw)
        self.assertEqual((code, bytes(self.engine.last_prompt)), (200, b"Once"))
        self.assertEqual((out["object"], out["choices"]),
                         ("text_completion", [{"index": 0, "text": text, "logprobs": None, "finish_reason": "stop"}]))
        n = len(text) + 1                                     # (and the end token)
        self.assertEqual([out["usage"][k] for k in ("prompt_tokens", "completion_tokens", "total_tokens")], [4, n, n + 4])

    def test_stream_and_usage(self):
        self.start("one two")
        raw = self.post({"prompt": "x", "stream": True})[1]
        ev = self.events(raw)
        self.assertEqual("".join(e["choices"][0]["text"] for e in ev), "one two")
        self.assertEqual([e["choices"][0]["finish_reason"] for e in ev][-2:], [None, "stop"])
        self.assertTrue(raw.endswith(b"data: [DONE]\n\n"))
        ev = self.events(self.post({"prompt": "x", "stream": True, "stream_options": {"include_usage": True}})[1])
        self.assertEqual((ev[-1]["choices"], ev[-1]["usage"]["prompt_tokens"]), ([], 1))
        self.assertNotIn("usage", ev[-2])

    def test_stop_and_max_tokens(self):
        self.start("one two three")
        ask = lambda **kw: json.loads(self.post({"prompt": "x", **kw})[1])["choices"][0]
        self.assertEqual((ask(stop=" t")["text"], ask(stop=[" three"])["text"]), ("one", "one two"))
        cut = ask(max_tokens=3)
        self.assertEqual((cut["text"], cut["finish_reason"]), ("one", "length"))

    def test_bad_requests(self):
        self.start("x")
        for body in ({}, {"prompt": ""}, {"prompt": "a", "echo": True}, {"prompt": "a", "n": 2}, {"prompt": "a", "best_of": 3},
                     {"prompt": "a", "logprobs": 1}, {"prompt": "a", "suffix": "b"}, {"prompt": "a", "stop": 5},
                     {"prompt": "a", "temperature": "hot"}, {"prompt": "a", "max_tokens": 1.5},
                     {"prompt": "a" * 5000}):
            code, raw = self.post(body)
            self.assertEqual((code, json.loads(raw)["error"]["type"]), (400, "invalid_request_error"), str(body)[:60])

    def test_key_and_origin(self):
        self.start("x")
        self.assertEqual(self.post({"prompt": "a"}, {"Origin": "https://evil.example"})[0], 403)
        self.svc.api_key = "k"
        self.assertEqual(self.post({"prompt": "a"})[0], 401)
        self.assertEqual(self.post({"prompt": "a"}, {"Authorization": "Bearer k"})[0], 200)

    def test_monitor_record(self):
        self.start("hello", api_monitor=True)
        self.post({"prompt": "a", "stream": True})
        r = self.svc.request_records(self.svc.request_records()[0]["id"])
        self.assertEqual((r["path"], r["output"]), ("/v1/completions", "hello"))


if __name__ == "__main__":
    unittest.main()
