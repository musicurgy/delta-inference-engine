"""An engine that keeps dying is not started again without limit (2026-12-22: five "out of memory" deaths in a row, then
the PC reset itself).  A fake engine process behind the real StrataEngine, Service and HTTP server; no GPU.

    python -m unittest serve.test_restart_guard -v
"""
import contextlib
import io
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

import serve.server as server
from serve import loadstate
from serve.server import ByteTokenizer, ChatTemplate, Service, StrataEngine, serve

REAL_POPEN = subprocess.Popen

# MODE (a file, read at every start and request): "ok" answers, "oom" / "crash" die as the engine does, "after" dies right
# after a whole answer, "slow" writes until STOP, "read" reads its prompt until STOP, "nostart" ends before READY.  Every
# start is noted with the pin it was given.
ENGINE = r'''
import os, queue, sys, threading, time
from pathlib import Path
d = Path(sys.argv[1])
pin = os.environ.get("STRATA_ARENA_PIN_GIB", "")
with open(d / "starts", "a") as f:
    f.write(pin + "\n")
n = 90 if pin == "auto" else int(pin or 0)
if n:
    print(f"arena: pinned (pinned in slices (one call for the whole arena was refused: out of memory, usual for a large "
          f"arena); {n} slices pinned ({n} GiB); large pages)", file=sys.stderr, flush=True)
if (d / "mode").read_text() == "nostart":
    print("ds4_moe: c_stage: out of memory", file=sys.stderr, flush=True)
    sys.exit(3)
if "--batch" in sys.argv:
    print("INFO batch_slots=2", flush=True)
print("READY 4096 stop", flush=True)
lines = queue.Queue()
def read():
    for x in sys.stdin:
        lines.put(x)
    lines.put("QUIT")
threading.Thread(target=read, daemon=True).start()
while True:
    line = lines.get()
    if line.startswith("QUIT"):
        break
    if line.startswith(("GEN", "BGEN")):
        mode = (d / "mode").read_text()
        if mode in ("slow", "read"):
            while lines.empty():
                print("T 90" if mode == "slow" else "PP 1 9", flush=True)
                time.sleep(0.02)
            lines.get()
            print("DONE 1 1 0 1 cancel", flush=True)
            continue
        if mode == "after":
            print("T 90\nDONE 1 1 0 1 stop", flush=True)
            sys.exit(3)
        if mode != "ok":
            print("ds4_moe: ev: out of memory" if mode == "oom" else "ds4_moe: ev: unknown error", file=sys.stderr, flush=True)
            sys.exit(3)
        print("T 90\nDONE 1 1 0 1 stop", flush=True)
'''


class RestartGuard(unittest.TestCase):
    def start(self, pin="auto", mode="oom", args=()):
        tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        (self.dir / "engine.py").write_text(ENGINE, encoding="utf-8")
        self.mode(mode)
        patch = mock.patch.object(server.subprocess, "Popen", lambda cmd, **kw: REAL_POPEN(
            [sys.executable, str(self.dir / "engine.py"), str(self.dir), *cmd[1:]], **kw))
        patch.start()
        self.addCleanup(patch.stop)
        env = {k: v for k, v in os.environ.items() if k != "STRATA_ARENA_PIN_GIB"}
        if pin:
            env["STRATA_ARENA_PIN_GIB"] = pin
        self.engine = StrataEngine("fake", list(args), log=str(self.dir / "engine.log"), env=env, lazy=True)
        self.addCleanup(self.engine.close)
        self.svc = Service(self.engine, ByteTokenizer(), ChatTemplate(Path(__file__).parent / "chat_template.jinja"))
        httpd = self.httpd = serve(self.svc, port=0)
        self.addCleanup(loadstate.clear_error)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        self.base = f"http://127.0.0.1:{httpd.server_address[1]}"

    def drop(self, wait=0.3):
        """A streamed request whose client goes away after `wait` seconds."""
        body = json.dumps({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 3000, "stream": True}).encode()
        s = socket.create_connection(self.httpd.server_address, timeout=10)
        s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
                  b"Content-Length: %d\r\n\r\n" % len(body) + body)
        time.sleep(wait)
        s.close()
        for _ in range(200):                                    # the server has settled it
            if not self.svc.status["busy"] and not self.svc.status["queued"] and not self.svc.fifo.locked():
                return
            time.sleep(0.05)
        self.fail("the dropped request still runs")

    def mode(self, m):
        (self.dir / "mode").write_text(m)

    def starts(self):
        return (self.dir / "starts").read_text().split("\n")[:-1]

    def post(self, path="/v1/chat/completions", **more):
        body = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, **more} if "/v1" in path else {}
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        self.out = io.StringIO()
        with contextlib.redirect_stdout(self.out):
            try:
                with urllib.request.urlopen(req, timeout=60) as r:
                    return r.status, r.read().decode()
            except urllib.error.HTTPError as e:
                with e:
                    return e.code, e.read().decode()

    def health(self):
        with urllib.request.urlopen(self.base + "/health", timeout=10) as r:
            return json.loads(r.read())

    def test_three_deaths_in_a_row_stop_the_restarts(self):
        self.start()
        for i in range(2):
            code, text = self.post()
            self.assertEqual(code, 503)
            self.assertIn("the next request restarts it", text)
            self.assertIn("The next request starts the engine again.", self.out.getvalue())
        code, text = self.post()                                # the third death says that it was the last
        self.assertEqual(code, 503)
        self.assertNotIn("next request", text)
        for said in (text, self.out.getvalue()):
            self.assertIn("3 times in a row", said)
            self.assertIn("ev: out of memory", said)
            self.assertIn("Close other programs", said)
            self.assertIn("/load", said)
        for path in ("/v1/chat/completions", "/v1/messages"):   # later requests: the reason at once, no start
            code, text = self.post(path)
            self.assertEqual(code, 503)
            self.assertIn("3 times in a row", text)
            self.assertNotIn("next request", text)
        self.assertEqual(self.starts(), ["auto", "81", "73"])   # each start after an "out of memory" pins less
        h = self.health()
        self.assertEqual(h["model_state"], "failed")
        self.assertTrue(h["load"]["retry"] and h["load"]["stopped"])
        self.assertIn("3 times in a row", h["load"]["error"])

    def test_a_streamed_request_is_told_the_same(self):
        self.start()
        for _ in range(3):
            code, text = self.post(stream=True)
        self.assertIn("3 times in a row", text)
        self.assertNotIn("next request", text)

    def test_load_tries_again(self):
        self.start()
        for _ in range(4):
            self.post()
        self.assertEqual(len(self.starts()), 3)
        self.mode("ok")
        self.assertEqual(self.post("/load")[0], 200)
        self.assertEqual(self.post()[0], 200)
        self.assertEqual(len(self.starts()), 4)
        self.assertEqual(self.health()["model_state"], "loaded")

    def test_load_gives_the_full_number_of_tries_back(self):
        self.start(mode="crash")
        for _ in range(3):
            self.post()
        self.assertEqual(self.post("/v1/load")[0], 200)
        for _ in range(4):
            self.post()
        self.assertEqual(len(self.starts()), 6)

    def test_a_crash_after_good_work_recovers_every_time(self):
        self.start()
        for _ in range(5):
            self.mode("ok")
            self.assertEqual(self.post()[0], 200)
            self.mode("crash")
            self.assertIn("the next request restarts it", self.post()[1])
        self.mode("ok")
        self.assertEqual(self.post()[0], 200)
        self.assertEqual(len(self.starts()), 6)

    def test_a_death_between_requests_counts_once_and_a_finished_request_resets(self):
        self.start(mode="ok")
        for _ in range(2):                                      # started, then killed before it finished anything
            self.svc.load()
            self.engine.proc.kill()
            self.engine.proc.wait(10)
            self.engine.pump.join(10)
        self.assertEqual(self.post()[0], 200)
        self.assertEqual(self.svc._deaths, 0)

    def test_pause_and_resume_is_no_death(self):
        self.start(mode="ok")
        for _ in range(5):
            self.svc.load()
            self.assertEqual(self.svc.unload(), "unloaded")
        self.assertEqual(self.post()[0], 200)

    def test_the_pin_only_shrinks_after_out_of_memory(self):
        self.start(mode="crash")
        for _ in range(3):
            self.post()
        self.assertEqual(self.starts(), ["auto"] * 3)

    def test_the_users_pin_stays(self):
        self.start(pin="60")
        for _ in range(3):
            self.post()
        self.assertEqual(self.starts(), ["60"] * 3)

    def test_the_pin_is_never_under_half_of_the_first(self):
        self.start()
        for _ in range(12):
            self.mode("ok")
            self.post()
            self.mode("oom")
            self.post()
        pins = [int(x) for x in self.starts()[1:]]
        self.assertEqual((pins[0], pins[-1]), (81, 45))
        self.assertEqual(pins, sorted(pins, reverse=True))

    def test_every_api_says_why(self):
        self.start(mode="crash")
        self.svc.slot_save_path = str(self.dir)
        for _ in range(3):
            self.post()
        for path, more in (("/v1/chat/completions", {}), ("/v1/messages", {}), ("/v1/responses", {"input": "hi"}),
                           ("/v1/decide", {"options": ["A", "B"]})):
            for stream in (False, True):
                code, text = self.post(path, stream=stream, **more)
                self.assertEqual(code, 503, path)
                self.assertIn("3 times in a row", text, path)
                self.assertNotIn("next request", text, path)
        self.assertEqual(len(self.starts()), 3)

    def test_the_third_death_on_every_streaming_api(self):
        for path, more in (("/v1/messages", {}), ("/v1/responses", {"input": "hi"})):
            with self.subTest(path):
                self.start(mode="crash")
                for _ in range(3):
                    code, text = self.post(path, stream=True, **more)
                self.assertIn("3 times in a row", text)
                self.assertNotIn("next request", text)

    def test_a_background_response_says_why(self):
        self.start(mode="crash")
        for _ in range(3):
            r = json.loads(self.post("/v1/responses", input="hi", background=True, store=True)[1])
            for _ in range(200):
                with urllib.request.urlopen(f"{self.base}/v1/responses/{r['id']}", timeout=10) as f:
                    r = json.loads(f.read())
                if r["status"] not in ("queued", "in_progress"):
                    break
                time.sleep(0.05)
        self.assertEqual(r["status"], "failed")
        self.assertIn("3 times in a row", json.dumps(r["error"]))

    def test_an_engine_that_cannot_start_is_not_started_without_limit(self):
        self.start(mode="nostart")
        said = ""
        with mock.patch.object(StrataEngine, "RESTART_RETRY_S", 0):
            for i in range(5):
                code, text = self.post()
                said += self.out.getvalue()
                self.assertEqual(code, 503)
                if i == 0:                                      # one failed start: the page offers another try
                    self.assertTrue(self.health()["load"]["retry"])
                    self.assertNotIn("stopped", self.health()["load"])
        self.assertEqual(len(self.starts()), 9)                 # three loads of three tries, then none
        self.assertEqual(self.starts()[:4], ["auto", "81", "73", "66"])   # no try repeats the pin that did not fit
        self.assertIn("3 times in a row", text)
        self.assertIn("The last start failed: the engine exited before it was ready", text)
        self.assertEqual(said.count("3 times in a row"), 1)     # the server window has it once
        self.assertTrue(self.health()["load"]["stopped"])
        self.mode("ok")
        self.assertEqual(self.post("/load")[0], 200)
        self.assertEqual(self.post()[0], 200)
        self.assertEqual(self.svc._deaths, 0)

    def test_an_engine_that_ends_right_after_each_answer_is_started_again(self):
        self.start(mode="after")
        for _ in range(6):
            self.assertEqual(self.post()[0], 200)
            self.engine.pump.join(10)
        self.assertEqual(len(self.starts()), 6)

    def test_answers_the_user_stopped_count_as_work(self):
        self.start()
        for _ in range(4):
            self.mode("slow")
            self.drop()
            self.assertEqual(self.svc._deaths, 0)
            self.mode("crash")
            self.assertIn("the next request restarts it", self.post()[1])

    def test_a_stop_while_the_prompt_is_read_is_neither_a_death_nor_work(self):
        self.start(mode="crash")
        self.post()
        self.mode("read")
        for _ in range(3):
            self.drop()
        self.assertEqual(self.svc._deaths, 1)
        self.mode("ok")
        self.assertEqual(self.post()[0], 200)
        self.assertEqual((self.svc._deaths, len(self.starts())), (0, 2))

    def test_deaths_between_requests_reach_the_server_window(self):
        self.start(mode="ok")
        for _ in range(3):
            self.svc.load()
            self.engine.proc.kill()
            self.engine.proc.wait(10)
            self.engine.pump.join(10)
        for i in range(2):
            self.assertEqual(self.post()[0], 503)
            self.assertEqual("3 times in a row" in self.out.getvalue(), i == 0)

    def test_an_image_job_that_unloads_the_engine_is_no_death(self):
        self.start(mode="ok")
        for _ in range(4):
            self.svc.load()
            self.engine.unload()                                # images._make_room, not Service.unload
        self.assertEqual(self.post("/load")[0], 200)
        self.assertEqual(self.svc._deaths, 0)

    def test_two_clients_at_once(self):
        for args in ((), ("--batch", "2")):
            with self.subTest(args):
                self.start(mode="crash", args=args)
                out = []

                def ask():
                    try:
                        req = urllib.request.Request(self.base + "/v1/chat/completions", headers={
                            "Content-Type": "application/json"}, data=json.dumps(
                                {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 8}).encode())
                        urllib.request.urlopen(req, timeout=60).close()
                        out.append(200)
                    except urllib.error.HTTPError as e:
                        with e:
                            out.append(e.read().decode())
                with contextlib.redirect_stdout(io.StringIO()):
                    for _ in range(3):                          # (batch slots: one death ends several requests)
                        ts = [threading.Thread(target=ask) for _ in range(4)]
                        for t in ts:
                            t.start()
                        for t in ts:
                            t.join(60)
                self.assertEqual((len(out), out.count(200)), (12, 0))
                self.assertEqual(len(self.starts()), 3)
                self.assertTrue(any("3 times in a row" in x for x in out))
                self.mode("ok")
                self.assertEqual(self.post("/load")[0], 200)
                if not args:                                    # (the fake has no batch slots' answers)
                    self.assertEqual(self.post()[0], 200)

    def test_a_session_save_that_kills_the_engine_says_what_is_next(self):
        self.start(mode="ok")
        self.svc.slot_save_path = str(self.dir)
        with mock.patch.object(StrataEngine, "session_file", side_effect=lambda *a: (
                self.engine.proc.kill(), self.engine.pump.join(10), self.engine._send("x"))):
            for i in range(3):
                self.svc.load()
                code, text = self.post_json("/slots/0?action=save", {"filename": "a.bin"})
                self.assertEqual(code, 500)
                self.assertEqual("3 times in a row" in text, i == 2)
                self.assertEqual("the next request starts" in text, i < 2)

    def test_try_again_needs_the_key_and_the_own_page(self):
        self.start(mode="crash")
        for _ in range(3):
            self.post()
        for path in ("/load", "/v1/load"):
            for headers in ({"Origin": "http://evil.example"}, {"Content-Type": "text/plain", "Origin": self.base}):
                self.assertIn(self.post_json(path, {}, headers)[0], (403, 415))
        self.svc.api_key = "k"
        for path in ("/load", "/v1/load"):
            self.assertEqual(self.post_json(path, {})[0], 401)
        self.assertEqual((self.svc._deaths, len(self.starts())), (3, 3))
        self.assertEqual(self.post_json("/load", {}, {"Authorization": "Bearer k"})[0], 200)

    def test_text_completions_and_the_ollama_api(self):
        chat = {"messages": [{"role": "user", "content": "hi"}]}
        for path, body in (("/v1/completions", {"prompt": "hi", "max_tokens": 4}), ("/api/chat", chat),
                           ("/api/generate", {"prompt": "hi"}), ("/api/generate", {"prompt": "hi", "raw": True})):
            for stream in (False, True):
                with self.subTest(path, stream=stream, raw=body.get("raw")):
                    self.start(mode="crash")
                    for i in range(3):
                        text = self.post_json(path, {**body, "stream": stream})[1]
                        self.assertEqual("next request restarts it" in text, i < 2)
                    self.assertIn("3 times in a row", text)
                    code, text = self.post_json(path, {**body, "stream": stream})
                    self.assertEqual((code, "3 times in a row" in text), (503, True))
                    self.assertEqual(len(self.starts()), 3)
                    self.mode("ok")
                    self.assertEqual(self.post_json("/load", {})[0], 200)
                    self.svc._deaths = 2
                    self.assertEqual(self.post_json(path, {**body, "stream": stream})[0], 200)
                    self.assertEqual(self.svc._deaths, 0)       # a finished request on every API starts it over

    def test_ollamas_load_and_unload(self):
        self.start(mode="ok")
        for _ in range(4):                                      # asked for: no deaths
            self.assertEqual(self.post_json("/api/generate", {})[0], 200)
            self.assertEqual(self.post_json("/api/generate", {"keep_alive": 0})[0], 200)
        self.assertEqual(self.svc._deaths, 0)
        self.mode("crash")
        for _ in range(3):
            self.post()
        n = len(self.starts())
        self.assertEqual(self.post_json("/api/generate", {})[0], 503)   # apps send it by themselves: not "Try again"
        self.assertEqual(len(self.starts()), n)

    def test_an_engine_that_cannot_be_ended_answers_load(self):
        self.start()
        with mock.patch.object(StrataEngine, "restart", side_effect=server.EngineStuck("could not be ended")):
            for _ in range(4):                                  # not a death: nothing was started
                code, text = self.post_json("/load", {})
                self.assertEqual((code, "could not be ended" in text), (503, True))
        self.assertEqual(self.svc._deaths, 0)

    def test_a_card_in_use_at_the_start_offers_try_again(self):
        self.start(mode="ok")
        self.svc.min_free_vram_mib, self.svc.vram_free_wait_s = 100, 0
        with mock.patch.object(self.svc, "free_vram_mib", return_value=1), contextlib.redirect_stdout(io.StringIO()):
            server.start_in_background(self.svc, lambda: None).join(10)
        self.assertTrue(self.health()["load"]["retry"])
        self.svc.min_free_vram_mib = 0
        self.assertEqual(self.post_json("/load", {})[0], 200)

    def test_the_page_has_try_again_beside_a_long_chat(self):
        js = (Path(__file__).parent / "web" / "everyday.js").read_text(encoding="utf-8")
        self.assertIn('btn.hidden = !st || st === "gone" || (st === "failed" && !again);', js)
        self.assertIn('if (modelState === "paused" || modelState === "failed") resumeModel()', js)

    def post_json(self, path, body, headers=None):
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json", **(headers or {})})
        with contextlib.redirect_stdout(io.StringIO()):
            try:
                with urllib.request.urlopen(req, timeout=60) as r:
                    return r.status, r.read().decode()
            except urllib.error.HTTPError as e:
                with e:
                    return e.code, e.read().decode()


if __name__ == "__main__":
    unittest.main()
