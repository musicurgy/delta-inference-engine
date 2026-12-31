"""serve/test_tool_choice_none.py - tool_choice "none" with "tool_choice_none": "keep": the prompt starts as the turns
before it did (the conversation cache stays good), and a call the model writes anyway is text.  Mock engine, no GPU.

    python -m unittest serve.test_tool_choice_none -v
"""
from __future__ import annotations

import contextlib
import io
import json
import sys
import unittest
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import server_tools as ST  # noqa: E402
from serve import websearch as W  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service, serve  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PARAMS = {"type": "object", "properties": {"q": {"type": "string"}}}
CHAT_TOOLS = [{"type": "function", "function": {"name": "lookup", "description": "look a word up", "parameters": PARAMS}}]
ANTHROPIC_TOOLS = [{"name": "lookup", "description": "look a word up", "input_schema": PARAMS}]
RESPONSES_TOOLS = [{"type": "function", "name": "lookup", "description": "look a word up", "parameters": PARAMS}]
CALL = "<tool_call>\n<function=lookup>\n<parameter=q>\nx\n</parameter>\n</function>\n</tool_call>"
ASK = "Sum it up."


class Recorder(MockEngine):
    def __init__(self, tok, script):
        super().__init__(tok, script)
        self.prompts = []

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.prompts.append(list(ids))
        yield from super().generate(ids, max_new, sampling, cancel, embeddings)


class Base(unittest.TestCase):
    MODE, SCRIPT = "keep", "ok</think>\n\n" + CALL

    def setUp(self):
        self.tok = ByteTokenizer()
        self.engine = Recorder(self.tok, self.SCRIPT)
        self.svc = Service(self.engine, self.tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.svc.tool_choice_none = self.MODE
        self.httpd = serve(self.svc, port=0)
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def post(self, path, body):
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode(), headers={
            "Content-Type": "application/json", "anthropic-version": "2023-06-01"})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                raw = r.read().decode()
                return r.status, raw if body.get("stream") else json.loads(raw)
        except urllib.error.HTTPError as e:
            with e:
                return e.code, json.loads(e.read())

    def body(self, api, none, **kw):
        """An agent's conversation that ends with a question, with the tools it always sends."""
        turns = [{"role": "user", "content": "What is x?"}, {"role": "assistant", "content": "A letter."},
                 {"role": "user", "content": ASK}]
        if api == "chat":
            return "/v1/chat/completions", {"messages": turns, "tools": CHAT_TOOLS, "max_tokens": 300, **kw,
                                            **({"tool_choice": "none"} if none else {})}
        if api == "messages":
            return "/v1/messages", {"messages": turns, "tools": ANTHROPIC_TOOLS, "max_tokens": 300, **kw,
                                    **({"tool_choice": {"type": "none"}} if none else {})}
        return "/v1/responses", {"input": turns, "tools": RESPONSES_TOOLS, "max_output_tokens": 300, **kw,
                                 **({"tool_choice": "none"} if none else {})}

    def prompt(self, api, none, **kw):
        path, body = self.body(api, none, **kw)
        code, out = self.post(path, body)
        self.assertEqual(code, 200, out)
        return self.tok.decode(self.engine.prompts[-1]), out


class Keep(Base):
    def test_the_prompt_is_the_same_up_to_the_end_of_the_history(self):
        for api in ("chat", "messages", "responses"):
            with self.subTest(api=api):
                auto, _ = self.prompt(api, False)
                none, _ = self.prompt(api, True)
                end = auto.index(ASK) + len(ASK)
                self.assertIn("look a word up", auto[:end])
                self.assertEqual(none[:end], auto[:end])
                self.assertIn(ST.NO_CALL_NOTE, none[end:])
                self.assertNotIn(ST.NO_CALL_NOTE, auto)

    def test_a_call_written_anyway_is_text(self):
        for stream in (False, True):
            with self.subTest(stream=stream):
                _, out = self.prompt("chat", True, stream=stream)
                if stream:
                    self.assertNotIn('"tool_calls"', out)
                    self.assertIn('"finish_reason": "stop"', out.replace('":"', '": "'))
                else:
                    choice = out["choices"][0]
                    self.assertEqual((choice["finish_reason"], choice["message"].get("tool_calls")), ("stop", None))
                    self.assertIn("lookup", choice["message"]["content"])
                _, out = self.prompt("messages", True, stream=stream)
                if stream:
                    self.assertNotIn('"tool_use"', out)
                else:
                    self.assertEqual({b["type"] for b in out["content"]} - {"thinking"}, {"text"})
                    self.assertEqual(out["stop_reason"], "end_turn")
                _, out = self.prompt("responses", True, stream=stream)
                if stream:
                    self.assertNotIn('"function_call"', out)
                else:
                    self.assertNotIn("function_call", {o["type"] for o in out["output"]})

    def test_auto_still_calls(self):
        _, out = self.prompt("chat", False)
        self.assertEqual(out["choices"][0]["finish_reason"], "tool_calls")

    def test_the_counts_and_the_template_view_match_the_request(self):
        _, body = self.body("messages", True)
        self.prompt("messages", True)
        code, out = self.post("/v1/messages/count_tokens", body)
        self.assertEqual((code, out["input_tokens"]), (200, len(self.engine.prompts[-1])))
        _, body = self.body("responses", True)
        self.prompt("responses", True)
        code, out = self.post("/v1/responses/input_tokens", body)
        self.assertEqual((code, out["input_tokens"]), (200, len(self.engine.prompts[-1])))
        _, body = self.body("chat", True)
        text, _ = self.prompt("chat", True)
        code, out = self.post("/apply-template", body)
        self.assertEqual((code, out["prompt"]), (200, text))

    def test_after_tool_results_and_before_a_prefill(self):
        call = {"role": "assistant", "content": "", "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "lookup", "arguments": "{\"q\": \"x\"}"}}]}
        history = [{"role": "user", "content": "x?"}, call, {"role": "tool", "tool_call_id": "c1", "content": "RESULT"}]
        auto, _ = self.prompt("chat", False, messages=history)
        none, _ = self.prompt("chat", True, messages=history)
        end = auto.index("RESULT") + len("RESULT")
        self.assertEqual(none[:end], auto[:end])
        self.assertIn(ST.NO_CALL_NOTE, none[end:])
        msgs = ST.with_no_call_note([{"role": "user", "content": [{"type": "text", "text": "hi"}]},
                                     {"role": "assistant", "content": "It is"}])
        self.assertEqual(msgs[-1], {"role": "assistant", "content": "It is"})
        self.assertIn(ST.NO_CALL_NOTE, msgs[0]["content"][-1]["text"])

    def test_a_format_at_either_place(self):
        fmt = {"response_format": {"type": "json_object"}}
        for place in ("end", "start"):
            with self.subTest(place=place):
                self.svc.format_instruction = place
                prompts = []
                for none in (False, True):
                    path, body = self.body("chat", none, **fmt)
                    code, out = self.post("/apply-template", body)
                    self.assertEqual(code, 200, out)
                    prompts.append(out["prompt"])
                end = prompts[0].index(ASK) + len(ASK)
                self.assertEqual(prompts[1][:end], prompts[0][:end])
                self.assertIn("OUTPUT FORMAT REQUIREMENT", prompts[1])

    def test_the_hosted_web_search_is_listed_and_not_run(self):
        W.configure({"search": "searxng", "searxng_url": "http://127.0.0.1:9"})
        self.addCleanup(W.configure, None)
        tools = [{"type": "web_search"}]
        auto, _ = self.prompt("responses", False, tools=tools)
        none, _ = self.prompt("responses", True, tools=tools)
        self.assertIn("Search the web", none)
        end = none.index(ASK) + len(ASK)
        self.assertEqual(auto[:end], none[:end])

    def test_it_says_so_in_the_log(self):
        log = io.StringIO()
        with contextlib.redirect_stdout(log):
            self.prompt("chat", True)
        self.assertEqual(log.getvalue().count("tool_choice none: 1 tool(s) stay in the prompt"), 1)


class Drop(Base):
    MODE, SCRIPT = "drop", "ok</think>\n\nDone."

    def test_the_default_is_as_before(self):
        self.assertEqual(Service(self.engine, self.tok, self.svc.template).tool_choice_none, "drop")
        for api in ("chat", "messages", "responses"):
            with self.subTest(api=api):
                text, _ = self.prompt(api, True)
                self.assertNotIn("look a word up", text)
                self.assertNotIn(ST.NO_CALL_NOTE, text)


class Refused(Base):
    SCRIPT = "ok</think>\n\nDone."

    def test_n(self):
        path, body = self.body("chat", False)
        for n in (2, "2", 1.5):
            with self.subTest(n=n):
                code, out = self.post(path, {**body, "n": n})
                self.assertEqual(code, 400)
                self.assertIn("one answer per request", out["error"]["message"])
        for n in (None, 0, 1, False):
            with self.subTest(n=n):
                self.assertEqual(self.post(path, {**body, "n": n})[0], 200)

    def test_logprobs_are_answered_and_logged_once(self):
        path, body = self.body("chat", False)
        log = io.StringIO()
        with contextlib.redirect_stdout(log):
            for extra in ({"logprobs": False, "top_logprobs": 0}, {"logprobs": True}, {"top_logprobs": 3}):
                self.assertEqual(self.post(path, {**body, **extra})[0], 200)
        self.assertEqual(log.getvalue().count("logprobs"), 1)


if __name__ == "__main__":
    unittest.main()
