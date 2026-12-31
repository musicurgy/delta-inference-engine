"""serve/test_quietlog.py - the debug zip's promise "no prompts or answers": requests of many kinds, good and broken ones,
with marked words as prompt, answer, file name, tool name and search word.  The client gets its full error text; the console gets
none of the marks.  Mock engine, no GPU, no network.

    python -m unittest serve.test_quietlog -v
"""
from __future__ import annotations

import base64
import contextlib
import io
import json
import sys
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import documents, frontend, quietlog, toolsearch, websearch  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service, serve  # noqa: E402
from serve.test_toolsearch import BASH, BM25, REGEX, call_script, tool  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PROMPT, ANSWER, FILE, TOOL, SEARCH = MARKS = ("promptmark", "answermark", "filemark", "toolmark", "searchmark")


def b64(data: bytes) -> str:
    return base64.b64encode(data).decode()


class Console(unittest.TestCase):
    def setUp(self):
        tok = ByteTokenizer()
        self.svc = Service(MockEngine(tok, "ok", max_context=16384), tok,
                           ChatTemplate(ROOT / "serve" / "chat_template.jinja"), model_name="m")
        self.tok = tok
        self.httpd = None                       # started with the first request
        self.log = io.StringIO()
        frontend._SERVER_TOOLS_NOTED.clear()

    def ask(self, path, body, script="ok"):
        """(status, the whole answer) of one request; what it printed is added to self.log"""
        if self.httpd is None:
            self.httpd = serve(self.svc, port=0)
            self.addCleanup(self.httpd.server_close)
            self.addCleanup(self.httpd.shutdown)
        self.svc.engine = MockEngine(self.tok, script, max_context=16384)
        raw = body if isinstance(body, bytes) else json.dumps(body).encode()
        req = urllib.request.Request(f"http://127.0.0.1:{self.httpd.server_address[1]}{path}", data=raw,
                                     headers={"Content-Type": "application/json"})
        with contextlib.redirect_stdout(self.log), contextlib.redirect_stderr(self.log):
            try:
                r = urllib.request.urlopen(req, timeout=30)
            except urllib.error.HTTPError as e:
                r = e
            with r:
                return r.status, r.read().decode("utf-8", "replace")

    def quiet(self, *said):
        log = self.log.getvalue()
        for m in MARKS:
            self.assertNotIn(m, log.lower())
        for s in said:
            self.assertIn(s, log)

    @staticmethod
    def chat(content=PROMPT, **k):
        return {"model": "m", "max_tokens": 600, "messages": [{"role": "user", "content": content}], **k}

    def test_answers(self):
        self.assertIn(ANSWER, self.ask("/v1/chat/completions", self.chat(), f"</think>{ANSWER}")[1])
        self.assertIn(ANSWER, self.ask("/v1/messages", self.chat(), f"</think>{ANSWER}")[1])
        self.ask("/v1/responses", {"model": "m", "input": PROMPT, "tools": [{"type": TOOL}, {"type": "web_search"}]})
        self.quiet("the hosted tools web_search, 1 of another kind")

    def test_broken_requests_tell_the_client_only(self):
        fn = lambda **k: [{"type": "function", "function": {"name": TOOL, "parameters": {"type": "object"}, **k}}]   # noqa: E731
        bad = [
            ("/v1/chat/completions", self.chat([{"type": "image_url", "image_url": {"url": f"C:/{FILE}/a.png"}}])),
            ("/v1/chat/completions", self.chat(messages=PROMPT)),
            ("/v1/chat/completions", self.chat(messages=[PROMPT])),
            ("/v1/chat/completions", self.chat(messages=[{"role": PROMPT, "content": PROMPT}])),
            ("/v1/chat/completions", self.chat({PROMPT: 1})),
            ("/v1/chat/completions", self.chat(tools=fn(), tool_choice={"type": "function", "function": {"name": TOOL + "2"}})),
            ("/v1/chat/completions", self.chat(tools=fn(), tool_choice={"type": PROMPT})),
            ("/v1/chat/completions", self.chat(tools=fn(parameters=PROMPT))),
            ("/v1/chat/completions", self.chat(temperature=PROMPT)),
            ("/v1/chat/completions", self.chat(reasoning_effort=PROMPT)),
            ("/v1/chat/completions", self.chat(stop=[{PROMPT: 1}])),
            ("/v1/chat/completions", self.chat(response_format={"type": PROMPT})),
            ("/v1/chat/completions", self.chat(response_format={"type": "json_schema", "json_schema": {
                "name": "a", "strict": True, "schema": {"type": PROMPT}}})),
            ("/v1/chat/completions", self.chat(response_format={"type": "json_schema", "json_schema": {
                "name": "a", "strict": True, "schema": {"$ref": PROMPT}}})),
            ("/v1/chat/completions", b'{"messages": ' + PROMPT.encode()),
            ("/v1/messages", self.chat([{"type": PROMPT, "text": PROMPT}])),
            ("/v1/messages", self.chat(tools=[{"type": "web_search_" + TOOL, "name": TOOL}, 5])),
            ("/v1/messages", self.chat(tools=[tool(TOOL, "x")], tool_choice={"type": "tool", "name": TOOL + "2"})),
            ("/v1/responses", {"model": "m", "input": [{"type": PROMPT, "role": PROMPT}]}),
            ("/v1/responses", {"model": "m", "input": PROMPT, "tools": [{"type": "function", "name": {TOOL: 1}}]}),
            ("/v1/completions", {"model": "m", "prompt": {PROMPT: 1}}),
        ]
        refused = quoted = 0
        for path, body in bad:
            with self.subTest(path=path, body=str(body)[:120]):
                code, text = self.ask(path, body)
                self.assertNotEqual(code // 100, 5, text)
                refused += code == 400
                quoted += code == 400 and any(m in text for m in MARKS)
                self.quiet()
        self.assertGreater(refused, 10)
        self.assertGreater(quoted, 3)                           # the client still reads what was wrong
        self.quiet("[strata] 400 invalid request: ValueError at ")

    def test_a_malformed_request_shows_the_way_not_the_words(self):
        with mock.patch.object(self.svc, "with_shared", side_effect=KeyError(PROMPT)):
            code, text = self.ask("/v1/chat/completions", self.chat())
        self.assertEqual(code, 400)
        self.assertIn(PROMPT, text)
        self.quiet("[strata] 400 malformed request:\n", "server.py:", " in _openai", "  KeyError")

    def test_documents(self):
        def doc(name, kind, data):
            return self.chat([{"type": "document", "title": name, "source": {
                "type": "base64", "media_type": kind, "data": b64(data)}}, {"type": "text", "text": PROMPT}])
        documents._cache.clear()
        self.ask("/v1/messages", doc(FILE + ".html", "text/html", f"<p>{PROMPT}</p>".encode()))
        self.ask("/v1/messages", doc(FILE + ".docx", "application/vnd.openxmlformats-officedocument."
                                     "wordprocessingml.document", b"PK\x03\x04" + PROMPT.encode()))
        with contextlib.redirect_stdout(self.log):
            self.assertIn(PROMPT, documents.extract(f"<p>{PROMPT}</p>".encode(), FILE + ".html", "text/html").text)
            with mock.patch.object(documents, "_extract", return_value=documents.Doc(FILE, "", error=f"{FILE}: {PROMPT}")):
                self.assertIn(FILE, documents.extract(b"x" * 1234, FILE + ".pdf", "application/pdf").error)
        self.quiet("[strata] document (", "1,234 bytes): not read (the client was told why)", " characters in ")

    def test_tool_search(self):
        later = dict(tool(TOOL, f"does {SEARCH}"), defer_loading=True)
        for kind in (REGEX, BM25):
            body = self.chat(tools=[BASH, later, kind])
            _, text = self.ask("/v1/messages", body, [call_script(kind["name"], query=SEARCH), "</think>ok"])
            self.assertIn(TOOL, text)
        with contextlib.redirect_stdout(self.log), mock.patch.object(toolsearch, "SEARCH_S", -1), \
                self.assertRaises(ValueError):
            toolsearch.regex_search(SEARCH, [{"name": TOOL, "description": "x"}])
        self.quiet(f"tool search (regex, {len(SEARCH)} characters): 1 tool(s) found",
                   f"tool search (bm25, {len(SEARCH)} characters): 1 tool(s) found")

    def test_web_search(self):
        def refuse(*a, **k):
            raise websearch.WebError("url_not_accessible", f"https://{SEARCH}.example/{FILE}: HTTP 404")
        with contextlib.redirect_stdout(self.log), mock.patch.object(websearch, "search", refuse), \
                mock.patch.object(websearch, "fetch", refuse):
            websearch._run_search({"query": SEARCH}, None)
            websearch._run_fetch({"url": SEARCH}, None)
        self.quiet("web search failed: url_not_accessible, HTTP 404 (WebError at", "web fetch refused or failed: ")

    def test_repeated_tool_calls(self):
        turn = [{"role": "assistant", "content": "", "tool_calls": [{"id": "1", "type": "function", "function": {
            "name": TOOL, "arguments": json.dumps({"q": PROMPT})}}]}, {"role": "tool", "tool_call_id": "1", "content": PROMPT}]
        self.ask("/v1/chat/completions", self.chat(messages=[{"role": "user", "content": PROMPT}] + turn * 5, tools=[
            {"type": "function", "function": {"name": TOOL, "parameters": {"type": "object"}}}]))
        self.quiet("loop guard: a tool call repeated 5 times")

    def test_errors_nobody_caught(self):
        self.ask("/v1/chat/completions", self.chat())

        def fail():
            raise RuntimeError(PROMPT)
        with contextlib.redirect_stderr(self.log):
            with mock.patch.object(threading, "excepthook", quietlog._thread_error):
                t = threading.Thread(target=fail, name="worker")
                t.start()
                t.join()
            try:
                fail()
            except RuntimeError:
                self.httpd.handle_error(None, None)
        self.quiet("an error ended the thread worker:", "an error ended a request:", "test_quietlog.py:", " in fail\n  RuntimeError")


if __name__ == "__main__":
    unittest.main()
