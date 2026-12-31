"""serve/test_websearch.py - web search and web fetch as server tools (serve/websearch.py) against a mock SearXNG and a
mock web site on 127.0.0.1 and the mock engine: no real search is sent, no GPU.

    python -m unittest serve.test_websearch -v
"""
from __future__ import annotations

import importlib.util
import json
import sys
import threading
import time
import unittest
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import server_tools as ST  # noqa: E402
from serve import websearch as W  # noqa: E402
from serve.frontend import ChatTemplate, anthropic_request, anthropic_to_messages  # noqa: E402
from serve.responses import input_messages  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service, public_url, serve  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = [{"url": "https://example.org/a", "title": "Result A", "content": "<b>Alpha</b> text " + "x" * 900,
            "publishedDate": "2026-10-01"},
           {"url": "https://blocked.example.com/b", "title": "Result B", "content": "Beta"},
           {"url": "https://docs.example.net/c", "title": "Result C", "content": "Gamma"}]
PAGE = ("<html><head><title>The page</title><style>.x{}</style><script>var secret=1</script></head>"
        "<body><h1>Hello</h1><p>First   paragraph.</p><div>Second</div></body></html>")


class Site(BaseHTTPRequestHandler):
    queries: list = []

    def log_message(self, *a):
        pass

    def do_GET(self):
        u = urllib.parse.urlsplit(self.path)
        if u.path == "/search":
            q = urllib.parse.parse_qs(u.query)
            Site.queries.append(q)
            body, ctype = json.dumps({"results": RESULTS}).encode(), "application/json"
        elif u.path == "/page":
            body, ctype = PAGE.encode(), "text/html; charset=utf-8"
        elif u.path == "/plain":
            body, ctype = ("line\n" * 10000).encode(), "text/plain"
        elif u.path == "/bounce":
            self.send_response(302)
            self.send_header("Location", "/private")
            self.end_headers()
            return
        elif u.path == "/private":
            body, ctype = b"secret", "text/plain"
        elif u.path == "/doc.pdf":
            from serve.test_documents import make_pdf
            body, ctype = make_pdf(["Hello PDF world"]), "application/pdf"
        else:
            self.send_response(404)
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def no_private(url):
    """A stand-in for public_url that lets the test site through but not its /private page."""
    if "/private" in url:
        raise ValueError("points into this PC")


def call_script(name, **params):
    body = "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in params.items())
    return f"</think>\n\nSearching.\n\n<tool_call>\n<function={name}>\n{body}</function>\n</tool_call>"


class ScriptedEngine(MockEngine):
    def __init__(self, tok, scripts, **k):
        super().__init__(tok, list(scripts), **k)
        self.prompts = []

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.prompts.append(list(ids))
        yield from super().generate(ids, max_new, sampling, cancel, embeddings)

    def prompt_text(self, i):
        return bytes(t for t in self.prompts[i] if t < 256).decode("utf-8", "replace")


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.site = ThreadingHTTPServer(("127.0.0.1", 0), Site)
        threading.Thread(target=cls.site.serve_forever, daemon=True).start()
        cls.root = f"http://127.0.0.1:{cls.site.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.site.shutdown()
        cls.site.server_close()

    def setUp(self):
        W.configure({"search": "searxng", "searxng_url": self.root, "fetch": True, "snippet_chars": 100},
                    public_url=no_private)
        self.addCleanup(W.configure, None)


class Config(unittest.TestCase):
    def test_bad_blocks(self):
        for block, word in (({"search": "google"}, "one of"), ({"search": "brave"}, "brave_api_key"),
                            ({"search": "searxng", "searxng_url": "ftp://x"}, "http"),
                            ({"search": "tavily", "tavily_api_key": "k", "max_uses": 0}, "max_uses"), ([], None)):
            with self.subTest(block=block):
                if word is None:
                    self.assertEqual(W.configure(block), {})
                    continue
                with self.assertRaises(ValueError) as e:
                    W.configure(block)
                self.assertIn(word, str(e.exception))
        W.configure(None)
        self.assertFalse(W.searching() or W.fetching())

    def test_configured_is_kept_unconfigured_is_dropped(self):
        req = {"tools": [{"type": "web_search_20250305", "name": "web_search"}], "messages": [
            {"role": "user", "content": "hi"}]}
        W.configure(None)                                  # off: P2's drop rule leaves it out of the prompt
        _, tools, _, ctx = anthropic_request(req)
        self.assertEqual((ctx.server, tools), ({}, None))
        W.configure({"search": "searxng", "searxng_url": "http://127.0.0.1:9"})
        _, tools, _, ctx = anthropic_request(req)
        self.assertEqual(list(ctx.server), ["web_search"])
        self.assertEqual([t["name"] for t in tools], ["web_search"])
        W.configure(None)

    def test_brave_and_tavily_requests(self):
        seen = []

        def fake(url, headers=None, data=None):
            seen.append((url, headers, data))
            return {"web": {"results": [{"url": "https://a.b/", "title": "T", "description": "D", "age": "1d"}]}} \
                if "brave" in url else {"results": [{"url": "https://c.d/", "title": "U", "content": "E"}]}
        with mock.patch.object(W, "_json", fake):
            W.configure({"search": "brave", "brave_api_key": "BK"})
            self.assertEqual(W.search("cats")[0], {"url": "https://a.b/", "title": "T", "snippet": "D",
                                                   "page_age": "1d"})
            self.assertEqual(seen[-1][1]["X-Subscription-Token"], "BK")
            self.assertIn("q=cats", seen[-1][0])
            W.configure({"search": "tavily", "tavily_api_key": "TK"})
            self.assertEqual(W.search("dogs")[0]["title"], "U")
            self.assertEqual(seen[-1][1]["Authorization"], "Bearer TK")
            self.assertEqual(json.loads(seen[-1][2])["query"], "dogs")
        W.configure(None)

    def test_keenable_requests(self):
        seen = []

        def fake(url, headers=None, data=None):
            seen.append((url, headers, json.loads(data)))
            return {"results": [{"url": "https://k.e/", "title": "K", "snippet": "S",
                                 "published_at": "2026-10-30T00:00:00Z"}, {"url": "https://k.f/", "title": "L"}]}
        with mock.patch.object(W, "_json", fake):
            W.configure({"search": "keenable"})          # keyless: /public, the app title, no key header
            self.assertEqual(W.search("owls")[0], {"url": "https://k.e/", "title": "K", "snippet": "S",
                                                   "page_age": "2026-10-30T00:00:00Z"})
            url, headers, body = seen[-1]
            self.assertEqual(url, "https://api.keenable.ai/v1/search/public")
            self.assertEqual(headers["X-Keenable-Title"], "Delta")
            self.assertNotIn("X-API-Key", headers)
            self.assertEqual(body, {"query": "owls", "max_results": 5, "snippet_max_length": 500})
            self.assertEqual(W.search("owls")[1]["snippet"], "")
            W.configure({"search": "keenable", "keenable_api_key": "KK", "max_results": 40, "snippet_chars": 50})
            W.search("bats", blocked=["x.y"])
            url, headers, body = seen[-1]
            self.assertEqual(url, "https://api.keenable.ai/v1/search")
            self.assertEqual(headers["X-API-Key"], "KK")
            self.assertNotIn("X-Keenable-Title", headers)
            self.assertEqual((body["max_results"], body["snippet_max_length"]), (50, 180))

        def limited(url, headers=None, data=None):
            raise W.urllib.error.HTTPError(url, 429, "Too Many Requests", {}, None)
        with mock.patch.object(W, "_json", limited):
            with self.assertRaises(W.WebError) as e:
                W.search("bats")
            self.assertEqual(e.exception.code, "too_many_requests")
        W.configure(None)


class Functions(Base):
    def test_search_trims_filters_and_replays(self):
        r = W.search("alpha", blocked=["example.com"])
        self.assertEqual([x["title"] for x in r], ["Result A", "Result C"])
        self.assertTrue(r[0]["snippet"].startswith("Alpha text"))           # tags gone
        self.assertLessEqual(len(r[0]["snippet"]), 105)
        self.assertEqual([x["title"] for x in W.search("alpha", allowed=["example.net"])], ["Result C"])
        blocks = W.search_blocks(r)
        self.assertTrue(blocks[0]["encrypted_content"].startswith(W.ENC_PREFIX))
        self.assertEqual(W.results_text(W.results_of_blocks(blocks)), W.results_text(r))
        self.assertEqual(Site.queries[-1]["format"], ["json"])
        with self.assertRaises(W.WebError) as e:
            W.search("q" * 401)
        self.assertEqual(e.exception.code, "query_too_long")

    def test_fetch(self):
        url = self.root + "/page"
        page = W.fetch(url, seen=f"read {url} please")
        self.assertEqual(page["title"], "The page")
        self.assertEqual(page["text"], "Hello\n\nFirst paragraph.\n\nSecond")
        self.assertNotIn("secret", page["text"])
        W.CONFIG["fetch_max_chars"] = 50
        plain = W.fetch(self.root + "/plain", seen=self.root + "/plain")
        self.assertTrue(plain["text"].endswith("[cut at 50 characters]"))
        for target, seen, code in ((url, "nothing", "url_not_allowed"),                 # not in the conversation
                                   (self.root + "/bounce", self.root + "/bounce", "url_not_allowed"),   # redirect
                                   ("file:///etc/passwd", "file:///etc/passwd", "invalid_input"),
                                   (self.root + "/missing", self.root + "/missing", "url_not_accessible")):
            with self.subTest(target=target):
                with self.assertRaises(W.WebError) as e:
                    W.fetch(target, seen=seen)
                self.assertEqual(e.exception.code, code)

    def read(self, body, ctype):
        with mock.patch.object(W, "_get", lambda url, *a, **k: (body, ctype, url)):
            page = W.fetch("https://a.example/x", seen="https://a.example/x")
        return page["title"], page["text"]

    def test_the_page_s_charset(self):
        def html(text, meta=""):
            return f"<html><head>{meta}<title>{text}</title></head><body><p>{text}</p></body></html>"
        fr, jp, quotes, ru = "D\xe9j\xe0 vu", "\u65e5\u672c\u8a9e\u306e\u30da\u30fc\u30b8", "\u201cso\u201d \u2013 10 \u20ac", "\u041f\u0440\u0438\u0432\u0435\u0442"
        for name, body, ctype, want in (
                ("header", html(fr).encode("latin-1"), "text/html; charset=ISO-8859-1", fr),
                ("header, quoted", html(fr).encode("latin-1"), 'text/html; Charset="iso-8859-1"', fr),
                ("latin-1 is windows-1252 in browsers", html(quotes).encode("cp1252"), "text/html; charset=iso-8859-1", quotes),
                ("Shift_JIS", html(jp).encode("shift_jis"), "text/html;charset=Shift_JIS", jp),
                ("x-sjis", html(jp, '<meta charset=x-sjis>').encode("shift_jis"), "text/html", jp),
                ("meta", html(quotes, '<meta charset="windows-1252">').encode("cp1252"), "text/html", quotes),
                ("meta http-equiv", html(ru, "<META http-equiv='Content-Type' content='text/html; charset=windows-1251'>")
                    .encode("cp1251"), "text/html", ru),
                ("the header wins", html(ru, "<meta charset=windows-1252>").encode("utf-8"), "text/html; charset=utf-8", ru),
                ("no charset", html(jp).encode("utf-8"), "text/html", jp),
                ("an unknown name", html(jp).encode("utf-8"), "text/html; charset=x-nonsense", jp),
                ("a codec that is not text", html(jp).encode("utf-8"), "text/html; charset=hex", jp),
                ("not a page's charset", html(jp).encode("utf-8"), "text/html; charset=punycode", jp),
                ("a meta that says UTF-16", html(jp, "<meta charset=utf-16>").encode("utf-8"), "text/html", jp)):
            with self.subTest(name):
                self.assertEqual(self.read(body, ctype), (want, want))
        for codec in ("utf-8-sig", "utf-16"):           # a byte-order mark wins over the header, as in browsers
            self.assertEqual(self.read(html(jp).encode(codec), "text/html; charset=iso-8859-1"), (jp, jp))
        self.assertEqual(self.read(fr.encode("latin-1"), "text/plain; charset=latin1"), ("", fr))
        self.assertEqual(self.read(b"see <meta charset=latin1> \xc3\xa9", "text/plain"), ("", "see <meta charset=latin1> \xe9"))

    def test_a_page_without_a_closing_head_tag(self):
        for name, page, want in (
                ("body", "<html><head><title>T</title><meta charset=utf-8><body><p>Hello world</p>", ("T", "Hello world")),
                ("no body tag", "<!doctype html><title>T</title><p>Hello world", ("T", "Hello world")),
                ("script and style in it", "<head><title>T</title><style>.x{}</style><script>var secret=1</script>"
                    "<noscript>n</noscript><body>Hello", ("T", "Hello")),
                ("closed", "<html>\n<head>\n<title>T</title>\n</head>\n<body>\n<p>Hello</p></body></html>", ("T", "Hello")),
                ("<header> is no <head>", "<head><title>T</title></head><body><header>Top</header><p>Hello</p>",
                    ("T", "Top\n\nHello")),
                ("a title left open", "<head><title>T</head><body><p>Hello</p>", ("T", "Hello")),
                ("a title and a head left open", "<head><title>T<body class=x><p>Hello</p>", ("T", "Hello")),
                ("a title left open, no head or body tag", "<title>T\n<p>hi there</p>", ("T", "hi there")),
                ("a title left open before other head tags", "<title>T<meta name=x><link rel=y></head><p>Hello", ("T", "Hello")),
                ("a title left open, a picture's title", "<title>T <head-x><p>Hello</p><svg><title>icon</title></svg>",
                    ("T", "Hello")),
                ("the same with a body", "<head><title>T</head><body><svg><g><title>icon</title></g></svg>Hello", ("T", "Hello")),
                ("a title left open and no other tag", "<title>Hello world", ("", "Hello world")),
                ("a title about tags", "<title>The &lt;svg> tag</title><p>Hello", ("The <svg> tag", "Hello")),
                ("only a picture's title", "<body><svg><title>icon</title></svg>Hello", ("", "Hello")),
                ("a picture's title", "<head><title>T</title><body><svg><title>icon</title></svg>Hello", ("T", "Hello"))):
            with self.subTest(name):
                self.assertEqual(self.read(page.encode(), "text/html; charset=utf-8"), want)

    @unittest.skipUnless(importlib.util.find_spec("pypdfium2"), "pypdfium2 is not installed")
    def test_a_pdf_is_read_in_the_reader_process(self):
        # 0.94: not pypdf in the server (it is blocked here), but documents.extract's time-limited child
        url = self.root + "/doc.pdf"
        with mock.patch.dict(sys.modules, {"pypdf": None}), mock.patch("builtins.print"), \
                mock.patch.object(W.documents, "extract", wraps=W.documents.extract) as extract:
            page = W.fetch(url, seen=url)
        extract.assert_called_once()
        self.assertEqual(extract.call_args.args[1:], ("doc.pdf", "application/pdf"))
        self.assertIn("Hello PDF world", page["text"])

    def test_a_page_is_read_in_the_reader_process(self):
        # 1.0: a page is parsed under the time and memory limits a PDF has, and a cancelled request ends it
        url = self.root + "/page"
        with mock.patch.object(W.documents, "_run_child", wraps=W.documents._run_child) as child:
            self.assertEqual(W.fetch(url, seen=url)["title"], "The page")
        self.assertEqual(child.call_args.args[0], "page")
        cancel = threading.Event()
        cancel.set()
        for kw in ({"cancel": cancel}, {}):
            with mock.patch.object(W.documents, "CHILD_TIMEOUT_S", 120.0 if kw else 0.0):
                with self.assertRaises(W.WebError):
                    W.fetch(url, seen=url, **kw)

    def test_a_long_snippet_is_cut_before_its_tags_are_dropped(self):
        with mock.patch.dict(W.SEARCH, {"searxng": lambda q, n: [{"url": "https://a.example/", "snippet": "<" * 1000000}]}):
            t0 = time.perf_counter()
            W.search("alpha")
        self.assertLess(time.perf_counter() - t0, 5)

    def test_fetch_refuses_this_pc_with_the_real_check(self):
        W.configure({"fetch": True}, public_url=public_url)
        url = self.root + "/page"
        with mock.patch.dict("os.environ", {"STRATA_IMAGE_FETCH_PRIVATE": ""}):
            with self.assertRaises(W.WebError) as e:
                W.fetch(url, seen=url)
        self.assertEqual(e.exception.code, "url_not_allowed")


class RedirectedDomain(Base):
    def test_a_redirect_is_checked_against_the_requests_domains(self):
        """1.0: allowed_domains and blocked_domains hold for every hop, not for the first address only."""
        port, site = self.site.server_address[1], self
        asked = []

        class Elsewhere(Site):
            def do_GET(self):
                asked.append(self.path)
                self.send_response(302)
                self.send_header("Location", f"http://127.0.0.1:{port}/plain")
                self.end_headers()
        first = ThreadingHTTPServer(("127.0.0.1", 0), Elsewhere)
        threading.Thread(target=first.serve_forever, daemon=True).start()
        site.addCleanup(first.server_close)
        site.addCleanup(first.shutdown)
        url = f"http://localhost:{first.server_address[1]}/go"
        self.assertTrue(W.fetch(url, seen=url)["text"].startswith("line"))
        for lists in ({"allowed": ["localhost"]}, {"blocked": ["127.0.0.1"]}):
            with self.subTest(lists), self.assertRaises(W.WebError) as e:
                W.fetch(url, seen=url, **lists)
            self.assertEqual(e.exception.code, "url_not_allowed")
        self.assertTrue(W.fetch(url, allowed=["localhost", "127.0.0.1"], seen=url)["text"].startswith("line"))
        self.assertEqual(len(asked), 4)


class Http(Base):
    def start(self, scripts):
        tok = ByteTokenizer()
        self.engine = ScriptedEngine(tok, scripts, max_context=32768)
        self.svc = Service(self.engine, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.httpd = serve(self.svc, port=0)
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def post(self, path, body):
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            with e:
                return e.code, json.loads(e.read())

    def test_claude_code_websearch(self):
        # Claude Code's WebSearch: a request with only the server tool, the model searches and answers
        self.start([call_script("web_search", query="alpha news"), "</think>\n\nAlpha happened [1]."])
        req = {"model": "m", "max_tokens": 400, "tools": [{"type": "web_search_20250305", "name": "web_search",
                                                             "max_uses": 3, "blocked_domains": ["example.com"]}],
               "messages": [{"role": "user", "content": "Perform a web search for the query: alpha news"}]}
        s, b = self.post("/v1/messages", req)
        self.assertEqual(s, 200, b)
        self.assertEqual([c["type"] for c in b["content"]],
                         ["text", "server_tool_use", "web_search_tool_result", "text"])
        res = b["content"][2]["content"]
        self.assertEqual([r["url"] for r in res], ["https://example.org/a", "https://docs.example.net/c"])
        self.assertEqual(b["usage"]["server_tool_use"], {"web_search_requests": 1})
        self.assertEqual(b["stop_reason"], "end_turn")
        second = self.engine.prompt_text(1)
        self.assertIn("[1] Result A", second)
        replay = dict(req, messages=req["messages"] + [{"role": "assistant", "content": b["content"]}])
        messages, tools, kw = anthropic_to_messages(replay)
        text = bytes(t for t in self.svc.encode_prompt(messages, tools, kw) if t < 256).decode()
        self.assertTrue(text.startswith(second.rsplit("<|im_start|>assistant", 1)[0]))

    def test_max_uses_and_fetch_in_one_answer(self):
        self.start([call_script("web_search", query="one"), call_script("web_search", query="two"),
                    call_script("web_fetch", url=self.root + "/page"), "</think>\n\nDone."])
        req = {"model": "m", "max_tokens": 400, "tools": [
            {"type": "web_search_20250305", "name": "web_search", "max_uses": 1},
            {"type": "web_fetch_20250910", "name": "web_fetch"}],
            "messages": [{"role": "user", "content": f"look at {self.root}/page and search"}]}
        s, b = self.post("/v1/messages", req)
        self.assertEqual(s, 200, b)
        results = [c for c in b["content"] if c["type"].endswith("_tool_result")]
        self.assertIsInstance(results[0]["content"], list)
        self.assertEqual(results[1]["content"], {"type": "web_search_tool_result_error",
                                                 "error_code": "max_uses_exceeded"})
        self.assertEqual(results[2]["type"], "web_fetch_tool_result")
        self.assertEqual(results[2]["content"]["content"]["source"]["data"], "Hello\n\nFirst paragraph.\n\nSecond")
        self.assertEqual(b["usage"]["server_tool_use"], {"web_search_requests": 1, "web_fetch_requests": 1})
        self.assertIn("Page " + self.root + "/page (The page):", self.engine.prompt_text(3))
        # the replay renders the fetched page and the error exactly as read
        replay = dict(req, messages=req["messages"] + [{"role": "assistant", "content": b["content"]}])
        messages, tools, kw = anthropic_to_messages(replay)
        text = bytes(t for t in self.svc.encode_prompt(messages, tools, kw) if t < 256).decode()
        last = self.engine.prompt_text(3)
        self.assertTrue(text.startswith(last.rsplit("<|im_start|>assistant", 1)[0]))

    def test_codex_web_search(self):
        self.start([call_script("web_search", query="alpha"), "</think>\n\nIt is alpha."])
        req = {"model": "m", "input": "what is alpha?", "tools": [{"type": "web_search"}]}
        s, b = self.post("/v1/responses", req)
        self.assertEqual(s, 200, b)
        kinds = [o["type"] for o in b["output"]]
        self.assertIn("web_search_call", kinds)
        call = next(o for o in b["output"] if o["type"] == "web_search_call")
        self.assertEqual((call["status"], call["action"]), ("completed", {"type": "search", "query": "alpha"}))
        self.assertEqual(b["output"][-1]["content"][0]["text"], "It is alpha.")
        # Codex sends the items back: the search renders as the model read it
        items = [{"type": "message", "role": "user", "content": "what is alpha?"}] + b["output"]
        messages = input_messages({"input": items})
        tool = next(m for m in messages if m["role"] == "tool")
        self.assertIn("[1] Result A", tool["content"])
        self.assertEqual(next(m for m in messages if m.get("tool_calls"))["tool_calls"][0]["function"],
                         {"name": "web_search", "arguments": {"query": "alpha"}})


class ChatPage(Base):
    """The chat page's web search: "strata_web" on Chat Completions, from this server's own page only."""
    start = Http.start

    def chat(self, origin="own", stream=True, **kw):
        body = {"model": "m", "max_tokens": 400, "stream": stream, "strata_web": True,
                "messages": [{"role": "user", "content": "what is new about alpha?"}], **kw}
        headers = {"Content-Type": "application/json"}
        if origin:
            headers["Origin"] = self.base if origin == "own" else origin
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode(), headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                raw = r.read().decode()
        except urllib.error.HTTPError as e:
            with e:
                return e.code, json.loads(e.read())
        return 200, [json.loads(line[6:]) for line in raw.splitlines() if line.startswith("data: {")]

    @staticmethod
    def read(chunks):
        """-> (answer text, tool events, finish reason)"""
        text = "".join((c["choices"][0]["delta"].get("content") or "") for c in chunks if c.get("choices"))
        return (text, [c["strata_mcp"] for c in chunks if "strata_mcp" in c],
                [c["choices"][0]["finish_reason"] for c in chunks if c.get("choices")][-1])

    def test_a_search_round(self):
        self.start([call_script("web_search", query="alpha news"), "</think>\n\nAlpha: https://example.org/a"])
        Site.queries.clear()
        code, chunks = self.chat()
        self.assertEqual(code, 200, chunks)
        text, events, finish = self.read(chunks)
        self.assertEqual((text, finish), ("Searching.Alpha: https://example.org/a", "stop"))
        self.assertEqual([e["event"] for e in events], ["start", "call", "result"])
        self.assertEqual(events[1]["arguments"], {"query": "alpha news"})
        self.assertNotIn("unknown", events[1])
        self.assertIn("URL: https://example.org/a", events[2]["text"])
        self.assertNotIn("block", events[2])                       # the Messages API's block stays out of the page
        self.assertEqual([q["q"] for q in Site.queries], [["alpha news"]])
        self.assertIn("[1] Result A", self.engine.prompt_text(1))

    def test_page_fetch_is_not_offered(self):
        self.start(["</think>\n\nNo search."])                     # the config has "fetch": true
        self.assertEqual(self.chat()[0], 200)
        self.assertIn("Search the web", self.engine.prompt_text(0))
        self.assertNotIn("web_fetch", self.engine.prompt_text(0))

    def test_without_the_field_nothing_is_offered(self):
        self.start(["</think>\n\nHi."])
        Site.queries.clear()
        for value in (False, "true", 1, None):
            self.assertEqual(self.chat(strata_web=value)[0], 200)
            self.assertNotIn("Search the web", self.engine.prompt_text(-1))
        self.assertEqual(Site.queries, [])

    def test_only_this_server_s_own_page(self):
        self.start([call_script("web_search", query="x")])
        self.svc.api_key = None
        Site.queries.clear()
        for origin in (None, "https://example.org", "null", "http://127.0.0.1:1"):
            with self.subTest(origin=origin):
                self.assertEqual(self.chat(origin=origin)[0], 403)
        self.svc.cors_origins = ["https://example.org"]              # may use the API, not the PC's searches
        code, b = self.chat(origin="https://example.org")
        self.assertEqual(code, 403, b)
        self.assertEqual((Site.queries, self.engine.prompts), ([], []))

    def test_what_it_cannot_be_combined_with(self):
        self.start(["</think>\n\nHi."])
        tool = {"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {}}}}
        for extra in ({"strata_mcp": True}, {"tools": [tool]}, {"response_format": {"type": "json_object"}}):
            with self.subTest(extra=extra):
                self.assertEqual(self.chat(**extra)[0], 400)
        W.configure(None)
        code, b = self.chat()
        self.assertEqual(code, 400)
        self.assertIn("not set up", b["error"]["message"])
        self.assertEqual(self.engine.prompts, [])

    def test_the_searches_end(self):
        """5 searches an answer (max_uses), then an error the model reads; server_tool_rounds ends the answer."""
        self.start([call_script("web_search", query="again")] * 12)
        self.svc.server_tool_rounds = 6
        Site.queries.clear()
        code, chunks = self.chat()
        self.assertEqual(code, 200, chunks)
        _, events, finish = self.read(chunks)
        self.assertEqual(len(Site.queries), 5)
        self.assertEqual([e["ok"] for e in events if e["event"] == "result"], [True] * 5 + [False, False])
        self.assertIn({"event": "limit", "max_rounds": 6}, events)
        self.assertEqual(finish, "stop")

    def test_a_tool_the_page_does_not_have(self):
        """The model calls a tool nobody offered (a page fetch, say): the page has no tools of its own to run it, so
        the model is told and answers, instead of an answer that ends on the call with nothing in it."""
        self.start([call_script("web_fetch", url="https://example.org/a"), "</think>\n\nFrom the results: alpha."])
        code, chunks = self.chat()
        self.assertEqual(code, 200, chunks)
        text, events, finish = self.read(chunks)
        self.assertEqual((text, finish), ("Searching.From the results: alpha.", "stop"))
        self.assertFalse([c for c in chunks if c.get("choices") and c["choices"][0]["delta"].get("tool_calls")])
        self.assertEqual([(e["event"], e.get("ok")) for e in events], [("start", None), ("call", None), ("result", False)])
        self.assertIn("no tool named 'web_fetch'", self.engine.prompt_text(1))

    def test_a_search_when_the_web_is_off_again(self):
        """A chat that searched before, now with the switch off (a saved chat starts that way): the model sees its old
        search and may write another.  It is told there are no tools, nothing is searched and the answer has text.  An API
        client (no strata_web) still gets the call."""
        history = [{"role": "user", "content": "what is new about alpha?"},
                   {"role": "assistant", "content": "Searching.", "tool_calls": [
                       {"id": "c1", "type": "function", "function": {"name": "web_search", "arguments": '{"query": "alpha"}'}}]},
                   {"role": "tool", "tool_call_id": "c1", "content": "[1] Result A"},
                   {"role": "assistant", "content": "Alpha."}, {"role": "user", "content": "and beta?"}]
        Site.queries.clear()
        self.start([call_script("web_search", query="beta"), "</think>\n\nBeta, without a search."])
        code, chunks = self.chat(strata_web=False, messages=history)
        self.assertEqual(code, 200, chunks)
        text, events, finish = self.read(chunks)
        self.assertEqual((text, finish), ("Searching.Beta, without a search.", "stop"))
        self.assertEqual([(e["event"], e.get("ok")) for e in events], [("start", None), ("call", None), ("result", False)])
        self.assertTrue(events[1]["unknown"])                      # the page: not a search, MCP tools stay possible
        self.assertIn("no tools are available", self.engine.prompt_text(1))
        self.assertEqual(Site.queries, [])

        self.start([call_script("web_search", query="beta")])
        text, events, finish = self.read(self.chat(strata_web=None, messages=history)[1])
        self.assertEqual((events, finish), ([], "tool_calls"))

    def test_a_failed_search_is_the_model_s_to_read(self):
        W.configure({"search": "searxng", "searxng_url": "http://127.0.0.1:9", "timeout_s": 2}, public_url=no_private)
        self.start([call_script("web_search", query="x"), "</think>\n\nThe search did not work."])
        code, chunks = self.chat()
        text, events, _ = self.read(chunks)
        self.assertEqual((code, events[-1]["ok"], events[-1]["text"]), (200, False, "error: unavailable"))
        self.assertTrue(text.endswith("The search did not work."))

    def test_stop_during_a_search(self):
        self.start([call_script("web_search", query="slow"), "</think>\n\nNever."])
        began, go = threading.Event(), threading.Event()
        self.addCleanup(go.set)

        def slow(query, n):
            began.set()
            go.wait(20)
            return []
        with mock.patch.dict(W.SEARCH, {"searxng": slow}):
            import http.client
            conn = http.client.HTTPConnection("127.0.0.1", self.httpd.server_address[1], timeout=20)
            conn.request("POST", "/v1/chat/completions", json.dumps({
                "model": "m", "stream": True, "strata_web": True, "messages": [{"role": "user", "content": "x"}]}),
                {"Content-Type": "application/json", "Origin": self.base})
            r = conn.getresponse()
            self.assertTrue(began.wait(20))
            r.close()                                                 # the page's Stop
            conn.close()
            import time
            time.sleep(4)
            go.set()
            time.sleep(1)
        self.assertEqual(len(self.engine.prompts), 1)                 # the answer did not go on

    def test_the_page_is_told_who_gets_the_search(self):
        self.start(["x"])

        def told():
            with urllib.request.urlopen(self.base + "/mcp", timeout=10) as r:
                return json.loads(r.read())["web_search"]
        for block, want in (({"search": "searxng", "searxng_url": "http://me:pw@127.0.0.1:8888"}, "your SearXNG (127.0.0.1)"),
                            ({"search": "keenable"}, "Keenable"), ({"search": "tavily", "tavily_api_key": "k"}, "Tavily"),
                            ({"search": "brave", "brave_api_key": "k"}, "Brave Search"), ({"fetch": True}, None), (None, None)):
            with self.subTest(block=block):
                W.configure(block)
                self.assertEqual(told(), want)


if __name__ == "__main__":
    unittest.main()
